import numpy as np
import networkx as nx
from scipy.spatial.distance import pdist, squareform
    
def approximate_hamiltonian_path_w_MST(points):
    
    distances = squareform(pdist(points, metric='euclidean'))
    G = nx.Graph()
    n = len(points)
    for i in range(n):
        for j in range(i+1, n):
            G.add_edge(i, j, weight=distances[i, j])
    mst= nx.minimum_spanning_tree(G, weight='weight')

    best_path = None
    best_length = float('inf')
    best_segments = None
    n = mst.number_of_nodes()
    for start in range(n):
        path = list(nx.dfs_preorder_nodes(mst, source=start))
        # Convert to segments
        segments = []
        total_length = 0.0
        for i in range(len(path) - 1):
            a, b = path[i], path[i+1]
            x0, y0 = points[a]
            x1, y1 = points[b]
            segments.append((x0, y0, x1, y1))
            total_length += np.linalg.norm([x1 - x0, y1 - y0])
        
        if total_length < best_length:
            best_length = total_length
            best_path = path
            best_segments = segments

    return best_segments, best_length


def nx_hamiltonian_path_edges(points):

    distances = squareform(pdist(points))

    G = nx.Graph()
    n = len(points)
    for i in range(n):
        for j in range(i+1, n):
            G.add_edge(i, j, weight=distances[i, j])

    # Approximate Hamiltonian path (not a cycle)
    path = nx.approximation.traveling_salesman_problem(G, cycle=False, weight='weight')

    edges = []
    total_length = 0.
    for i in range(len(path) - 1):
        x0, y0 = points[path[i]]
        x1, y1 = points[path[i + 1]]
        edges.append((x0, y0, x1, y1))
        total_length += np.linalg.norm([x1 - x0, y1 - y0])
    return edges, total_length
