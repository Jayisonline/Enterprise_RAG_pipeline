"""
Full data ingestion pipeline with LangChain.

Stages:
    1. Discover  - walk a directory and/or collect URLs
    2. Load      - pick a loader per file type (PDF, DOCX, TXT/MD, CSV, HTML, web)
    3. Clean     - normalize text, drop empty documents
    4. Enrich    - attach stable metadata (source, file type, ingest time, hash)
    5. Split     - recursive chunking with overlap
    6. Filter    - drop tiny / duplicate chunks
    7. Index     - embed + upsert into Chroma via LangChain's indexing API,
                   which tracks content hashes in a SQL record manager so
                   re-runs only embed new/changed content and can remove
                   stale chunks of files that changed or were deleted.

Usage:
    export OPENAI_API_KEY=sk-...
    python ingest_pipeline.py ingest --path ./data --url https://example.com/docs
    python ingest_pipeline.py query "What is our refund policy?" -k 4

Swap embeddings with --embeddings hf (local sentence-transformers, no API key).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator

from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    BSHTMLLoader,
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.indexing import index
from langchain_text_splitters import RecursiveCharacterTextSplitter

# SQLRecordManager lives in `langchain` (<1.0) or `langchain_classic` (>=1.0).
try:
    from langchain.indexes import SQLRecordManager
except ImportError:  # pragma: no cover
    from langchain_classic.indexes import SQLRecordManager

logger = logging.getLogger("ingest")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class IngestConfig:
    paths: list[Path] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    recursive: bool = True

    collection: str = "documents"
    persist_dir: str = "./chroma_db"
    record_db: str = "sqlite:///./record_manager.sqlite"

    embeddings: str = "openai"  # "openai" | "hf"
    openai_model: str = "text-embedding-3-small"
    hf_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    chunk_size: int = 1000
    chunk_overlap: int = 150
    min_chunk_chars: int = 40

    # "incremental": delete old chunks of changed sources as new ones are written
    # "full":        also delete anything in the store not seen in this run
    # None:          upsert only, never delete
    cleanup: str | None = "incremental"
    batch_size: int = 100

    fail_fast: bool = False


# --------------------------------------------------------------------------- #
# 1. Discover + 2. Load
# --------------------------------------------------------------------------- #
LOADERS: dict[str, Callable[[str], object]] = {
    ".pdf": lambda p: PyPDFLoader(p),
    ".docx": lambda p: Docx2txtLoader(p),
    ".txt": lambda p: TextLoader(p, autodetect_encoding=True),
    ".md": lambda p: TextLoader(p, autodetect_encoding=True),
    ".rst": lambda p: TextLoader(p, autodetect_encoding=True),
    ".csv": lambda p: CSVLoader(p, autodetect_encoding=True),
    ".html": lambda p: BSHTMLLoader(p, open_encoding="utf-8"),
    ".htm": lambda p: BSHTMLLoader(p, open_encoding="utf-8"),
}


def discover_files(paths: Iterable[Path], recursive: bool = True) -> Iterator[Path]:
    for root in paths:
        if root.is_file():
            if root.suffix.lower() in LOADERS:
                yield root
            else:
                logger.warning("Unsupported file type, skipping: %s", root)
        elif root.is_dir():
            pattern = "**/*" if recursive else "*"
            for f in sorted(root.glob(pattern)):
                if f.is_file() and f.suffix.lower() in LOADERS:
                    yield f
        else:
            logger.warning("Path not found: %s", root)


def load_file(path: Path) -> list[Document]:
    loader = LOADERS[path.suffix.lower()](str(path))
    docs = loader.load()
    for d in docs:
        d.metadata["source"] = str(path.resolve())
        d.metadata["file_type"] = path.suffix.lower().lstrip(".")
        d.metadata["file_name"] = path.name
    return docs


def load_urls(urls: list[str]) -> list[Document]:
    if not urls:
        return []
    docs = WebBaseLoader(web_paths=urls, continue_on_failure=True).load()
    for d in docs:
        d.metadata["file_type"] = "web"
        d.metadata.setdefault("file_name", d.metadata.get("title", d.metadata["source"]))
    return docs


def load_all(cfg: IngestConfig) -> list[Document]:
    documents: list[Document] = []
    files = list(discover_files(cfg.paths, cfg.recursive))
    logger.info("Discovered %d file(s)", len(files))

    for f in files:
        try:
            docs = load_file(f)
            logger.info("Loaded %-50s -> %d doc(s)", f.name, len(docs))
            documents.extend(docs)
        except Exception as exc:  # one bad file shouldn't kill the run
            logger.error("Failed to load %s: %s", f, exc)
            if cfg.fail_fast:
                raise

    try:
        web_docs = load_urls(cfg.urls)
        if web_docs:
            logger.info("Loaded %d web page(s)", len(web_docs))
        documents.extend(web_docs)
    except Exception as exc:
        logger.error("Failed to load URLs: %s", exc)
        if cfg.fail_fast:
            raise

    return documents


# --------------------------------------------------------------------------- #
# 3. Clean
# --------------------------------------------------------------------------- #
_CTRL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _CTRL_CHARS.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join hyphenated line breaks (PDFs)
    text = _MULTI_SPACE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def clean_documents(docs: list[Document]) -> list[Document]:
    cleaned = []
    for d in docs:
        text = clean_text(d.page_content)
        if text:
            cleaned.append(Document(page_content=text, metadata=dict(d.metadata)))
    logger.info("Cleaned: %d -> %d non-empty doc(s)", len(docs), len(cleaned))
    return cleaned


# --------------------------------------------------------------------------- #
# 4. Enrich
# --------------------------------------------------------------------------- #
def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def enrich_documents(docs: list[Document]) -> list[Document]:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for d in docs:
        d.metadata["ingested_at"] = now
        d.metadata["doc_hash"] = sha256(d.page_content)
        # Chroma only accepts str/int/float/bool metadata values
        d.metadata = {
            k: v if isinstance(v, (str, int, float, bool)) else str(v)
            for k, v in d.metadata.items()
            if v is not None
        }
    return docs


# --------------------------------------------------------------------------- #
# 5. Split + 6. Filter
# --------------------------------------------------------------------------- #
def split_documents(docs: list[Document], cfg: IngestConfig) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)

    # Number chunks per source for easier debugging / citations
    counters: dict[str, int] = {}
    for c in chunks:
        src = c.metadata.get("source", "")
        counters[src] = counters.get(src, -1) + 1
        c.metadata["chunk_index"] = counters[src]

    logger.info("Split %d doc(s) into %d chunk(s)", len(docs), len(chunks))
    return chunks


def filter_chunks(chunks: list[Document], cfg: IngestConfig) -> list[Document]:
    seen: set[str] = set()
    kept: list[Document] = []
    for c in chunks:
        if len(c.page_content) < cfg.min_chunk_chars:
            continue
        h = sha256(c.page_content)
        if h in seen:  # exact duplicate chunk across sources
            continue
        seen.add(h)
        kept.append(c)
    logger.info(
        "Filtered: %d -> %d chunk(s) (dropped tiny/duplicate)", len(chunks), len(kept)
    )
    return kept


# --------------------------------------------------------------------------- #
# 7. Embed + index
# --------------------------------------------------------------------------- #
def build_embeddings(cfg: IngestConfig) -> Embeddings:
    if cfg.embeddings == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=cfg.openai_model, chunk_size=256, max_retries=6)
    if cfg.embeddings == "hf":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=cfg.hf_model, encode_kwargs={"normalize_embeddings": True}
        )
    raise ValueError(f"Unknown embeddings backend: {cfg.embeddings}")


def build_vector_store(cfg: IngestConfig, embeddings: Embeddings) -> Chroma:
    return Chroma(
        collection_name=cfg.collection,
        embedding_function=embeddings,
        persist_directory=cfg.persist_dir,
    )


def build_record_manager(cfg: IngestConfig) -> SQLRecordManager:
    rm = SQLRecordManager(
        namespace=f"chroma/{cfg.collection}", db_url=cfg.record_db
    )
    rm.create_schema()
    return rm


def index_chunks(chunks: list[Document], cfg: IngestConfig) -> dict:
    embeddings = build_embeddings(cfg)
    store = build_vector_store(cfg, embeddings)
    record_manager = build_record_manager(cfg)

    # With cleanup set, index() needs to know which metadata key identifies
    # the originating source so it can replace that source's old chunks.
    result = index(
        chunks,
        record_manager,
        store,
        cleanup=cfg.cleanup,
        source_id_key="source" if cfg.cleanup else None,
        batch_size=cfg.batch_size,
    )
    return result


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_pipeline(cfg: IngestConfig) -> dict:
    t0 = time.perf_counter()

    docs = load_all(cfg)
    if not docs:
        logger.warning("Nothing to ingest.")
        return {"num_added": 0, "num_updated": 0, "num_skipped": 0, "num_deleted": 0}

    docs = clean_documents(docs)
    docs = enrich_documents(docs)
    chunks = split_documents(docs, cfg)
    chunks = filter_chunks(chunks, cfg)

    if not chunks:
        logger.warning("No chunks left after filtering.")
        return {"num_added": 0, "num_updated": 0, "num_skipped": 0, "num_deleted": 0}

    result = index_chunks(chunks, cfg)
    logger.info("Index result: %s", result)
    logger.info("Pipeline finished in %.1fs", time.perf_counter() - t0)
    return result


def query(cfg: IngestConfig, text: str, k: int = 4) -> list[tuple[Document, float]]:
    store = build_vector_store(cfg, build_embeddings(cfg))
    return store.similarity_search_with_score(text, k=k)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str]) -> tuple[argparse.Namespace, IngestConfig]:
    p = argparse.ArgumentParser(description="LangChain data ingestion pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--collection", default="documents")
        sp.add_argument("--persist-dir", default="./chroma_db")
        sp.add_argument("--record-db", default="sqlite:///./record_manager.sqlite")
        sp.add_argument("--embeddings", choices=["openai", "hf"], default="openai")
        sp.add_argument("-v", "--verbose", action="store_true")

    ing = sub.add_parser("ingest", help="Run the ingestion pipeline")
    common(ing)
    ing.add_argument("--path", action="append", default=[], help="File or directory (repeatable)")
    ing.add_argument("--url", action="append", default=[], help="Web page URL (repeatable)")
    ing.add_argument("--no-recursive", action="store_true")
    ing.add_argument("--chunk-size", type=int, default=1000)
    ing.add_argument("--chunk-overlap", type=int, default=150)
    ing.add_argument("--cleanup", choices=["incremental", "full", "none"], default="incremental")
    ing.add_argument("--fail-fast", action="store_true")

    q = sub.add_parser("query", help="Similarity search against the store")
    common(q)
    q.add_argument("text")
    q.add_argument("-k", type=int, default=4)

    args = p.parse_args(argv)

    cfg = IngestConfig(
        collection=args.collection,
        persist_dir=args.persist_dir,
        record_db=args.record_db,
        embeddings=args.embeddings,
    )
    if args.command == "ingest":
        cfg.paths = [Path(x) for x in args.path]
        cfg.urls = args.url
        cfg.recursive = not args.no_recursive
        cfg.chunk_size = args.chunk_size
        cfg.chunk_overlap = args.chunk_overlap
        cfg.cleanup = None if args.cleanup == "none" else args.cleanup
        cfg.fail_fast = args.fail_fast
    return args, cfg


def main(argv: list[str] | None = None) -> int:
    args, cfg = parse_args(argv if argv is not None else sys.argv[1:])
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.command == "ingest":
        if not cfg.paths and not cfg.urls:
            logger.error("Provide at least one --path or --url")
            return 2
        run_pipeline(cfg)
    elif args.command == "query":
        for doc, score in query(cfg, args.text, args.k):
            print(f"\n[{score:.4f}] {doc.metadata.get('source')} "
                  f"(chunk {doc.metadata.get('chunk_index')})")
            print(doc.page_content[:400].replace("\n", " "), "...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
