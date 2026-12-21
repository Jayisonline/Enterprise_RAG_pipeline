
import os
import secrets
from pathlib import Path
from threading import Lock

from fastapi import (
    FastAPI, UploadFile, File, HTTPException, Depends
)
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from ingest_pipeline import IngestConfig, run_pipeline
from retrieval_pipeline import RetrievalConfig, RAGPipeline

load_dotenv()

# Persistent directories
DATA_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", "/var/data/chroma_db"))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/var/data/uploads"))

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# API configuration
API_SECRET = os.environ["API_SECRET"]

security = HTTPBearer()

app = FastAPI(
    title="Enterprise RAG API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        os.getenv("FRONTEND_URL", "")
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

# Prevent simultaneous ingestion jobs
ingestion_lock = Lock()

pipeline = None


def verify_token(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    if not secrets.compare_digest(
        credentials.credentials, API_SECRET
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API token"
        )


def get_pipeline():
    global pipeline

    if pipeline is None:
        store = IngestConfig(
            collection="documents",
            persist_dir=str(DATA_DIR),
            record_db=os.getenv(
                "RECORD_DB",
                "sqlite:////var/data/record_manager.sqlite"
            ),
            embeddings=os.getenv(
                "EMBEDDING_PROVIDER", "openai"
            ),
            openai_model=os.getenv(
                "OPENAI_EMBEDDING_MODEL",
                "text-embedding-3-small"
            )
        )

        config = RetrievalConfig(
            store=store,
            provider=os.getenv("LLM_PROVIDER", "gemini"),
            llm_model=os.getenv(
                "LLM_MODEL", "gemini-2.5-flash"
            ),
            use_hybrid=True,
            multi_query=False,
            rerank=False
        )

        pipeline = RAGPipeline(config)

    return pipeline


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "Enterprise RAG API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/ask", dependencies=[Depends(verify_token)])
def ask(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(400, "Question cannot be empty")

    try:
        rag = get_pipeline()
        result = rag.ask(request.question)

        return {
            "answer": result.answer,
            "standalone_query": result.standalone_query,
            "sources": result.sources
        }

    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/upload", dependencies=[Depends(verify_token)])
async def upload(files: list[UploadFile] = File(...)):

    allowed = {
        ".pdf", ".docx", ".txt",
        ".md", ".rst", ".csv", ".html", ".htm"
    }

    saved_files = []

    for file in files:
        suffix = Path(file.filename or "").suffix.lower()

        if suffix not in allowed:
            raise HTTPException(
                400, f"Unsupported file type: {suffix}"
            )

        filename = Path(file.filename).name

        if not filename:
            raise HTTPException(400, "Invalid filename")

        content = await file.read()

        # Basic upload size limit: 20 MB per file
        if len(content) > 20 * 1024 * 1024:
            raise HTTPException(413, "File exceeds 20 MB")

        destination = UPLOAD_DIR / filename
        destination.write_bytes(content)

        saved_files.append(filename)

    return {
        "message": "Files uploaded successfully",
        "files": saved_files
    }


@app.post("/ingest", dependencies=[Depends(verify_token)])
def ingest():

    if not ingestion_lock.acquire(blocking=False):
        raise HTTPException(409, "Ingestion already running")

    try:
        config = IngestConfig(
            paths=[UPLOAD_DIR],
            collection="documents",
            persist_dir=str(DATA_DIR),
            record_db=os.getenv(
                "RECORD_DB",
                "sqlite:////var/data/record_manager.sqlite"
            ),
            embeddings=os.getenv(
                "EMBEDDING_PROVIDER", "openai"
            ),
            openai_model=os.getenv(
                "OPENAI_EMBEDDING_MODEL",
                "text-embedding-3-small"
            ),
            cleanup="incremental"
        )

        result = run_pipeline(config)

        # Reinitialize pipeline after indexing
        global pipeline
        pipeline = None

        return {
            "message": "Ingestion completed",
            "result": result
        }

    except Exception as e:
        raise HTTPException(500, str(e))

    finally:
        ingestion_lock.release()
