import heapq


def dijkstra(graph, start):
    # Initialize distances to all nodes as infinity, and start node as 0
    distances = {node: float('inf') for node in graph}
    distances[start] = 0

    # Priority queue to store (current_distance, current_node)
    priority_queue = [(0, start)]

    while priority_queue:
        current_distance, current_node = heapq.heappop(priority_queue)

        # Skip if we have already found a shorter path to this node
        if current_distance > distances[current_node]:
            continue

        # Explore neighbors
        for neighbor, weight in graph[current_node].items():
            distance = current_distance + weight

            # If a shorter path is found, update distance and push to queue
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                heapq.heappush(priority_queue, (distance, neighbor))

    return distances


# Example Usage
if __name__ == '__main__':
    # Graph represented as an adjacency list: {node: {neighbor: weight}}
    sample_graph = {
        'A': {'B': 4, 'C': 2},
        'B': {'A': 4, 'C': 1, 'D': 5},
        'C': {'A': 2, 'B': 1, 'D': 8, 'E': 10},
        'D': {'B': 5, 'C': 8, 'E': 2, 'Z': 6},
        'E': {'C': 10, 'D': 2, 'Z': 3},
        'Z': {'D': 6, 'E': 3},
    }

    start_node = 'A'
    shortest_paths = dijkstra(sample_graph, start_node)

    print(f'Shortest distances from {start_node}:')
    for node, dist in shortest_paths.items():
        print(f'  To {node}: {dist}')
