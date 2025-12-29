import torch
import numpy as np
import torch.nn.functional as F


# what to do: add 3m PE and RC, then find m most diverse ones from 3m 
#HAL-IA: A Hybrid Active Learning framework using Interactive Annotation for medical image segmentation
@torch.no_grad()
def region_consistency_uncertainty(logits, region_maps):
    rslt_dim = [0,2,3,1] if logits.ndim == 4 else [0,2,3,4,1]
    prob = F.softmax(logits.permute(rslt_dim), dim=-1) #B, H, W, [D], C
    RC_scores = []
    for b in range(len(prob)):
        RC_score = torch.zeros_like(region_map[b],dtype=torch.float)
        for i in region_map[b].unique():
            p_in_region = prob[region_map[b]==i] #(P,C)
            p_dominant = torch.round(p_in_region.mean(dim=0,keepdim=True)+1e-8)
            p_gap = (p_in_region-p_dominant).abs().sum(dim=-1)
            RC_score[region_map[b]==i]=p_gap
        RC_scores.append(RC_score.to('cpu', non_blocking=True))
    
    torch.cuda.synchronize()
    return torch.stack(RC_scores, dim=0)

@torch.no_grad()
def get_regionmap_centroid(region_maps):
    assert region_maps.ndim = 4
    centroid_loc_lists = []
    for region_map in region_maps:
        _centroid_loc_list = [torch.argwhere(region_map==i).float().mean(dim=0).to('cpu', non_blocking=True)\
                             for i in region_map.unique()]
        centroid_loc_lists.append(_centroid_loc_list)
    torch.cuda.synchronize()
    return centroid_loc_lists

@torch.no_grad()
def get_supervoxel_prob(logits, region_maps):
    assert region_maps.ndim = 4
    prob_lists = []
    for logit, region_map in zip(logits, region_maps):
        prob = F.softmax(logit, dim=1)
        prob_list = [prob[region_map==i].float().mean(dim=0).to('cpu', non_blocking=True) for i in region_map.unique()]
        prob_lists.append(prob_list)
        
    torch.cuda.synchronize()
    return prob_lists


#Geometry in active learning for binary and multi-class image segmentation
@torch.no_grad()
def superpixel_geometric_uncertainty(logits, region_maps, k_nerest, max_t=4):
    '''
    after computing the geometric_uncertainty, simply add it with feature uncertainty ,
    then do the greedy selection for max total ucertainty
    '''
    centroid_loc_lists = get_regionmap_centroid(region_maps)
    prob_lists = get_supervoxel_prob(logits,region_maps)

    geometric_uncertainty_score_list = []
    
    for i in range(len(region_maps)):
        centroid_loc_list = torch.stack(centroid_loc_lists[i], dim=0).squeeze()
        
        # assert prob_list.ndim==2
        # same_cls_prob_mat = prob_list@prob_list.T 
        
        assert centroid_loc_list.ndim == 2
        euclidian_dist_mat = torch.cdist(centroid_loc_list, centroid_loc_listt) +\
            torch.diag(torch.ones(len(a))*torch.inf)
        proximity_matrix= 1/euclidian_dist_mat
        top_weights, top_args = proximity_mat.topk(k_nerest,dim=1) #(S, k_nearest)
        
        #This top_wieghts are used as P_T(y_i=y\hat|y_j=y\hat) term
        P_T = top_weights/top_weights.sum(dim=1,keepdim=True) #(S, k_nearest)

        # for each individual superpixel in the current region mask
        prob_G = torch.stack(prob_lists[i],dim=0).squeeze() #(S, num_cls)

        for t in range(max_t):
            _GUn = torch.zeros_like(prob_G, dtype=torch.float)
            for s in range(len(prob_G)):
                            #(k, num_cls)                     (k,1)     
                _GUn[s]= (prob_G[top_args[s]]* P_T[s].unsqueeze(-1)).sum(dim=0)
            prob_G = _GUn
            
        top2val, _ = torch.topk(prob_G, dim=-1)
        
        normalized_prob_G= prob_G/top2val.sum(dim=-1,keepdim=True)
        geometric_uncertainty = -(normalized_prob_G*torch.log(normalized_prob_G)).sum(dim=-1)
        geometric_uncertainty_score_list.append(geometric_uncertainty)
    return geometric_uncertainty_score_list    
        
    