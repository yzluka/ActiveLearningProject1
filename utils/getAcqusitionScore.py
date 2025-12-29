import torch
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering
from .uncertainty_functions import *
from collections import Counter
import numpy as np

# From paper "Boosting Active Learning via Improving Test Performance"
def get_gradNormUncertainty(model, dataloader, _gradnormUncertainty_fn):
    model.eval()
    grad_norms = []
    for img in dataloader:
        batched_grad_norm = _gradnormUncertainty_fn(model, img)
        grad_norms.append(batched_grad_norm.to('cpu',non_blocking=True))
    torch.cuda.synchronize()
    return torch.cat(grad_norms)

    
# From paper "Boosting Active Learning via Improving Test Performance"
def get_fisherUncertainty(model, dataloader, last_layer_key, reduction_fn = lambda x: x):
    model.eval()
    grad_norms = []
    for img in dataloader:
        batched_information = _fisherUncertainty(model, img, last_layer_key)
        fisher_information.append(reduction_fn(batched_information.to('cpu',non_blocking=True)))
    torch.cuda.synchronize()
    return torch.cat(fisher_information)

def _get_latent_rep(model, dataloader, latent_feature_getter_fn):
    
    latent_features = []
    for img in dataloader:
        latent_features.append(latent_feature_getter(model, img).to('cpu',non_blocking=True))
    torch.cuda.synchronize()
    return torch.cat(latent_features)


def _cls_feat_and_cov_list(model, dataloader, latent_feature_getter_fn, num_classes):
    latent_features = []
    msks = []
    for img, msk in dataloader:
        latent_features.append(latent_feature_getter(model, img).to('cpu',non_blocking=True))
        msks.append(msk)
    torch.cuda.synchronize()
    latent_features = torch.cat(latent_features).permute([0,2,3,1])
    masks = torch.cat(msk).squeeze()
    covar_list = []

    for i in range(num_classes):
        _latent_list = latent_features[masks==i]
        mu = _latent_list.mean(dim=0,keepdim=True)
        X_minus_mu = (_latent_list-mu)/torch.sqrt(torch.tensor(len(_latent_list)-1))
        covar_list.append(X_minus_mu.T@X_minus_mu)
        
    return latent_features, msks, covar_list


def get_ISDA_score(last_layer, latent_features,logits, pred_msk, covar_list, num_classes):
    # The larger the ISDA score, the higher priority of selection

    #The full_logits should be transposed to have the shape of B, H,W , C
    
    ISDA_score = torch.zeros_like(pred_msk,dtype=torch.float)
    
    for cls in range(num_classes):
        for j in range(num_classes):
            if j == cls:
                continue
            weight = last_layer.weight
            bias = last_layer.bias
            w_dist = (last_layer.weight[j] - last_layer.weight[cls]).view(-1,1)
            b_dist = (last_layer.bias[j] -last_layer.bias[cls])
            covariance = covar_list[cls]
            quadratic_term = 0.5*w_dist.T@(covariance@w_dist)
            _logits_by_cls = logits[pred_msk==cls] 
            unary_term = _logits_by_cls[...,j] - _logits_by_cls[...,cls]
            ISDA_score[msks==cls] += torch.exp(unary_term+b_dist+quadratic_term).squeeze()
    
    return ISDA_score
    

def get_margin_scores(model, dataloader):

    margin_scores = []
    for img in dataloader:
        model_output = model(img.to('cuda:0', non_blocking=True))
        margin_scores.append(marginUncertainty(model_output))
        
    return torch.cat(margin_scores)
    
# In the paper, average_linkage is used (the clusterer)
# Paper "Batch Active Learning at Scale", compared with BADGE, CORESET, RANDOM, MARGIN
def sample_ClusterMargin(margin_scores, latent_reps, clusterer, kt, km):
    assert km > kt
    selected_ids = np.arange(len(margin_scores))
    clustering = clusterer.fit(latent_reps)
    cluster_labels = clustering.labels_
    _, margin_score_arg = torch.topk(margin_scores.flatten(), k=km, largest = False,sorted=False)
    selected_labels = cluster_labels[margin_score_arg.numpy().flatten()]
    counter = Counter(selected_labels.tolist())
    a_source = sorted([[key, val] for key, val in counter.items()],key=lambda x: x[1])
    a_target = {key:0 for key, val in a_source}

    budget = kt
    # determine how many slices should be taken from each cluster
    while kt>0:
        for i in range(len(a_source)):
            if a_source[i][1]>0:
                a_target[a_source[i][0]]+=1
                a_source[i][1] -=1
                budget-=1
                if budget==0:
                    break
    
    permutation_tensor = torch.randperm(len(clustering)).numpy()
    shuffled_cluster_label = cluster_labels[permutation_tensor]

    picked_slice_id = []
    for original_id, cluster_id in zip(permutation_tensor, shuffled_cluster_label):
        if a_target[cluster_id]>0:
            picked_slice_id.append(cluster_id)
            a_target[cluster_id]-=1
            budget -=1
        if budget == 0:
            break
    assert len(picked_slice_id)==budget

    return picked_slice_id
        
        
    
    
            
    
    





    
    
    
    
    