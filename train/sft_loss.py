"""FP32 cross entropy with bounded saved vocabulary intermediates."""
import torch
from torch.utils.checkpoint import checkpoint

def _cross_entropy(logits,labels):
    return torch.nn.functional.cross_entropy(logits.float(),labels,ignore_index=-100,reduction='none')

def chunked_cross_entropy(logits,labels,chunk):
    chunk=chunk or logits.size(0)
    parts=[]
    for i in range(0,logits.size(0),chunk):
        x,y=logits[i:i+chunk],labels[i:i+chunk]
        if torch.is_grad_enabled() and x.requires_grad:
            # Recompute this small FP32 softmax in backward rather than retain
            # every chunk's vocabulary-sized buffers until backward starts.
            parts.append(checkpoint(_cross_entropy,x,y,use_reentrant=False))
        else:
            parts.append(_cross_entropy(x,y))
    return torch.cat(parts)

def activation_storage(enabled):
    """Optional hardware-only memory fallback; autograd restores original devices."""
    from contextlib import nullcontext
    if not enabled:return nullcontext()
    return torch.autograd.graph.save_on_cpu(pin_memory=torch.cuda.is_available())
