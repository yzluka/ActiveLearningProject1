import torch
import torch.nn as nn
import torch.nn.functional as F

dist_fns ={
    'cosine': lambda input1, input2: 1- F.cosine_similarity(input1.unsqueeze(1), input2.unsqueeze(0), dim=-1).squeeze(),
    'l1': lambda input1, input2:(input1.unsqueeze(1)-input2.unsqueeze(0)).abs().mean(-1).squeeze()
    'l2': lambda input1, input2:(input1.unsqueeze(1)-input2.unsqueeze(0)).square().mean(-1).squeeze()
}

#HAL-IA: A Hybrid Active Learning framework using Interactive Annotation
def select_by_diversity_score(labeled_rep, unlabeled_rep, sampel_size, dist_fn = dist_fn['cosine']):
    # labeled_rep dim: (B1, C),  unlabeled dim: (B2, C)
    l_u_distance_mat_reduced = dist_fn(labeled_rep, unlabeled_rep).amin(dim=0) # (,B2)
    u_u_distance_mat = dist_fn(unlabeled_rep, unlabeled_rep) #(B2,B2)
    
    selected_ids = []
    for i in range(sampel_size):
        selected_id = l_u_distance_mat_reduced.argmax().item()
        selected_ids.append(selected_id)
        l_u_distance_mat = torch.minimum(l_u_distance_mat_reduced, u_u_distance_mat[selected_id])
    return torch.tensor(selected_ids)
    
    

    