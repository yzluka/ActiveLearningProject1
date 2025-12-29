import torch
import torch.nn.functional as F
from torch.distributions import Categorical


@torch.no_grad()
def conditionalEntropy(model_output):
    assert model_output.ndim = 4
    summed_output = model_output.sum(dim=1)
    if summed_output.max() != or summed_output.min() != 1:
        prob = F.softmax(model_output,dim=1)
    else:
        prob = model_output

    conditional_prob = prob/torch.topk(a,k=2,dim=1).values.sum(dim=1,keepdim=True)
    
    return -torch.sum(conditional_prob*torch.log(conditional_prob)) 
    


@torch.no_grad()
def entropyUncertainty(model_output):

    # The unit here is nats
    assert model_output.ndim = 4
    summed_output = model_output.sum(dim=1)
    if summed_output.max() != or summed_output.min() != 1:
        log_prob = F.log_softmax(model_output,dim=1)
        prob = torch.exp(log_prob)
    else:
        prob = model_output
        log_prob = torch.log(prob)
        
    return -torch.sum(prob*log_prob, dim=1)


@torch.no_grad()
def marginUncertainty(model_output):
    # we have p1-p2 (first-place-conf - second-place-conf
    assert model_output.ndim = 4
    summed_output = model_output.sum(dim=1)
    if summed_output.max() != or summed_output.min() != 1:
        prob = F.softmax(model_output,dim=1)
    else:
        prob = model_output
    top2_prob = torch.topk(prob, k=2, dim=1).values
    
    return -(top2_prob[:,0] - top2_prob[:,1])




def _gradnormUncertainty_slice(model, img_batch):
    logit = model(img_batch)
    log_prob = F.log_softmax(logit,dim=1)
    prob = F.softmax(logit,dim=1)
    #compute the loss for each individual pixel, dimenison is Bxhxw
    loss = (-log_prob*prob).sum(dim=1)

    _temp = []
    for _loss in loss:
        model.zero_grad()
        _loss.mean().backward(retain_graph=True)
        total_norm = 0
        
        for param in model.parameters():
            if param.grad is not None:
                total_norm += torch.norm(param.grad).item() 

        _temp.append(total_norm)
        
    return torch.tensor(_temp).view(-1,1)

def _gradnormUncertainty_px(model, img_batch):
    logit = model(img_batch)
    log_prob = F.log_softmax(logit,dim=1)
    prob = F.softmax(logit,dim=1)
    #compute the loss for each individual pixel, dimenison is Bxhxw
    loss = (-log_prob*prob).sum(dim=1)

    B, C, H, W = logit.shape
    grad_norms = torch.zeros(B,H,W)

    for b in range(B):
        for h in range(H):
            for w in range(W):
                
                model.zero_grad()
                loss[b,h,w].backward(retain_graph=True)
                
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norms[b,h,w] += torch.norm(param.grad).item() 
        
    return grad_norms


#???
def _fisherUncertainty(model, img_batch, last_layer_key):
    logit = model(img_batch)
    log_prob = F.log_softmax(logit,dim=1)
    prob = F.softmax(logit,dim=1)
    
    B,C,H,W = log_prob.shape
    information = torch.zeros(B,H,W)
    for b in range(b):
        for cls in range(c):
            for h in range(h):
                for w in range(w):
                    model.zero_grad()
                    log_prob[b,c,h,w].backward(retain_graph=True)
                    
                    grads = []
                    last_layer = model.get_submodule(last_layer_key)
                    
                    information[b,cls,h,w] = torch.sum(last_layer.weight.grad**2).item() +\
                                            torch.sum(last_layer.bais.grad**2).item()
    information *= prob

    return information

