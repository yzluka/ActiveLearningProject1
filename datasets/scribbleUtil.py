import os
import numpy as np
from skimage.draw import line
from skimage.morphology import label
from skimage.segmentation import find_boundaries
from scipy.ndimage import distance_transform_edt
from pathUtil import approximate_hamiltonian_path_w_MST, nx_hamiltonian_path_edges


def compute_scribble_mask(msk_pth, spx_root, spx_draw_root = None, is_upperbound : bool = True):
    # is_upperbound == True: a convervative estimation
    # is_upperbound == False: an optimisitic estimation
    
    pat_id, slice_id = msk_pth.split('/')[-2:]
    appx_msk = np.load(f'{spx_root}/{pat_id}/appx_{slice_id}')
    spx_msk  = np.load(f'{spx_root}/{pat_id}/spx_{slice_id}')
    spx_boundary = find_boundaries(spx_msk)
    
    appx_label_map = label(appx_msk,connectivity=1)
    
    all_markup = np.zeros_like(appx_label_map).astype('bool')

    cumulative_grid = np.zeros_like(appx_msk)

    total_cost = 0
    for rid in np.unique(appx_label_map)[1:]:

        # get the binary object mask
        region_msk = appx_label_map == rid
        region_contour = find_boundaries(region_msk, mode = 'inner')
        
        region_spx_ids = np.unique(spx_msk[region_msk])
        contour_spx_ids = np.unique(spx_msk[region_contour])
    
        diff_spx_ids = np.setdiff1d(region_spx_ids, contour_spx_ids)
        is_center_regions =np.isin(spx_msk, diff_spx_ids) 
        is_contour_regions=np.isin(spx_msk, contour_spx_ids)
        center_regions = is_center_regions*spx_msk
        contour_regions = is_contour_regions*spx_msk

        inner_edt = distance_transform_edt(region_msk>0) 
        outer_edt = distance_transform_edt(region_msk==0) 

        if is_upperbound:
            edt = distance_transform_edt(np.where(find_boundaries(contour_regions, mode='inner'),0, contour_regions))
        else:
            edt = inner_edt*is_contour_regions
        
        num_left = len(contour_spx_ids)
        coords = []
        while num_left>0:
            coords.append(np.unravel_index(edt.argmax(), edt.shape))
            
            y,x = coords[-1]
            edt[contour_regions==[spx_msk[y,x]]]=0
            num_left -=1
            
        points = np.array(coords)
        grid = np.zeros_like(edt)
        grid[points[:,0], points[:,1]] = 1
            
        if len(points) > 1:
            edges1, cost1 = approximate_hamiltonian_path_w_MST(points)
            edges2, cost2 = nx_hamiltonian_path_edges(points)
            edges = edges1 if cost1 < cost2 else edges2
        
            
            for y0, x0, y1, x1 in edges:
                rr, cc = line(y0, x0, y1, x1)  # note: (row,col) = (y,x)
                grid[rr, cc] = 1
    
        edt  = inner_edt + np.where(outer_edt<=inner_edt.max(), outer_edt,0)
    
        total_cost += (1/(1+2*edt[grid>0])).sum()

        cumulative_grid[grid>0] = 1
        
    if spx_draw_root is not None:
        os.makedirs(f'{spx_draw_root}/{pat_id}', exist_ok=True)
        np.save(f'{spx_draw_root}/{pat_id}/scrib_{slice_id}',cumulative_grid)
        
    return total_cost



    