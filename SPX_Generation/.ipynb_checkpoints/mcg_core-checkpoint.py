import cv2
import numpy as np
import higra as hg
from skimage.transform import resize

def compute_edge_weights(graph, edge_map):
    flat = edge_map.flatten()
    sources, targets = graph.edge_list()
    return (flat[sources] + flat[targets]) / 2.0

def get_mcg_higra_superpixels(graph, edge_weights_list, H, W, threshold=None, cut_value = None):
    if (threshold is None) == (cut_value is None):
        raise ValueError("Exactly one of 'threshold' or 'cut_value' must be set.")

    # Build multiscale hierarchy on watershed superpixels
    tree, altitudes = hg.multiscale_mean_pb_hierarchy(
        graph, edge_weights_list[0], edge_weights_list[1:], (H, W)
    )
    # Cut the hierarchy at the given threshold to obtain superpixel regions
    if cut_value is None:
    
        cut_value = np.percentile(altitudes, threshold)
    region_labels = hg.labelisation_horizontal_cut_from_threshold(tree, altitudes, cut_value)
    
    # Project region_labels (on RAG) to pixel labels
    rag = hg.CptHierarchy.get_leaf_graph(tree)              # get the region adjacency graph (superpixels)
    pixel2region = hg.CptRegionAdjacencyGraph.get_vertex_map(rag)  # map each pixel to its superpixel region
    pixel_labels = region_labels[pixel2region]              # assign each pixel the label of its region
    label_map = pixel_labels.reshape(H, W)
    return label_map
    
def get_graph_from_edgeMapList(edgemap_list):

    H, W = edgemap_list[0].shape
    # Step 2: Create pixel adjacency graph
    graph = hg.get_4_adjacency_graph((H, W))
    # Step 3: Compute edge weights for fine and coarse maps
    edge_weights_list = []
    for edgemap in edgemap_list:
        edge_weights_list.append(compute_edge_weights(graph, edgemap))
    
    return graph, edge_weights_list
