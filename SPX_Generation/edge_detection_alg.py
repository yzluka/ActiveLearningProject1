import cv2
import numpy as np
import higra as hg
from skimage.transform import resize
from utils import min_max_norm
def soft_canny(image, low_thresh=100, high_thresh=200, sobel_ksize=3):
    """
    Combines Canny edges per channel and multichannel gradient magnitude into a soft edge map.
    
    Args:
        image: RGB or multi-channel image (uint8 or float32)
        low_thresh, high_thresh: thresholds for Canny
        sobel_ksize: kernel size for Sobel

    Returns:
        soft_edge_map: float32 edge map normalized to [0, 1]
    """
    image = image.astype(np.float32)
    if image.max() > 1.1:
        image /= 255.0

    H, W, C = image.shape
    edges_per_channel = np.zeros((H, W), dtype=np.float32)
    grad_mag = np.zeros((H, W), dtype=np.float32)

    for c in range(C):
        channel = (image[:, :, c] * 255).astype(np.uint8)
        # Apply Canny per channel
        edges_c = cv2.Canny(channel, low_thresh, high_thresh).astype(np.float32) / 255.0
        edges_per_channel += edges_c

        # Gradient magnitude for this channel
        gx = cv2.Sobel(image[:, :, c], cv2.CV_32F, 1, 0, ksize=sobel_ksize)
        gy = cv2.Sobel(image[:, :, c], cv2.CV_32F, 0, 1, ksize=sobel_ksize)
        grad_mag += gx**2 + gy**2

    edges_per_channel /= C
    grad_mag = np.sqrt(grad_mag)
    grad_mag /= grad_mag.max() + 1e-8  # Normalize

    # Combine both (you can adjust weights if needed)
    soft_edge_map = 0.5 * edges_per_channel + 0.5 * grad_mag
    return soft_edge_map


def SED_detect(_img_input, _edge_detector):
    if isinstance(_edge_detector, str):
        edge_detector = cv2.ximgproc.createStructuredEdgeDetection(_edge_detector)
    else:
        edge_detector = _edge_detector
        
    if _img_input.ndim==2 or _img_input.shape[-1] ==0:
        img_input = cv2.cvtColor((_img_input * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        img_input = _img_input
    SED_edge = edge_detector.detectEdges(img_input.astype(np.float32) / 255.0)
    return SED_edge
    
def get_SED_edgemap_list(gray_img, scales = [.75,.25],  detect_alg_list = [SED_detect], model_path="model.yml.gz"):
    # Normalize image to [0,1]
    assert len(detect_alg_list) in [1,2]

    gray_img = min_max_norm(gray_img)
    H, W = gray_img.shape
    edge_detector = cv2.ximgproc.createStructuredEdgeDetection(model_path)
    
    pb_fine = detect_alg_list[0](gray_img, edge_detector)
    if len(detect_alg_list)==2:
        pb_fine = detect_alg_list[1](pb_fine, edge_detector)
    
    edgemap_list = [pb_fine]
    
    for scale in scales:
        img_small = resize(gray_img, output_shape=(int(H*scale), int(W*scale)), anti_aliasing=True)
        pb_coarse = detect_alg_list[0](img_small, edge_detector)
        if len(detect_alg_list)==2:
            pb_coarse = detect_alg_list[1](pb_coarse, edge_detector)
            
        edgemap_list.append(resize(pb_coarse, (H, W), preserve_range=True))
        
    return  edgemap_list
