"""Bounded CPU activation sampling for explicitly selected DA3 backbone linears."""
from collections import Counter
from collections.abc import Callable, Iterable

import torch
from torch import nn

MAX_ACTIVATION_ELEMENTS = 16_777_216


def eligible(model: nn.Module) -> dict[str, nn.Linear]:
    """Exclude non-backbone, aliased modules and shared parameter storage."""
    if not isinstance(getattr(model, 'backbone', None), nn.Module):
        raise ValueError('missing backbone')
    modules = list(model.named_modules(remove_duplicate=False))
    counts = Counter(id(m) for _, m in modules)
    storage = Counter((p.device, p.untyped_storage().data_ptr()) for _, p in
                      (*model.named_parameters(remove_duplicate=False), *model.named_buffers(remove_duplicate=False)))
    protected = ('cam','pose','head','ray','depth','intrinsic','extrinsic','geometry','gs_')
    return {name: m for name,m in modules if name.startswith('backbone.') and type(m) is nn.Linear
            and not any(part.lower().startswith(protected) for part in name.split('.')[1:])
            and counts[id(m)] == 1 and m.weight.device.type == 'cpu' and m.weight.dtype == torch.float32
            and storage[(m.weight.device,m.weight.untyped_storage().data_ptr())] == 1}


@torch.no_grad()
def collect(model: nn.Module, batches: Iterable, *, max_rows: int = 128, max_batches: int = 16,
            max_bytes: int = 64*1024**2, forward: Callable | None = None) -> dict[str, torch.Tensor]:
    """Sample evenly within calls and retain a bounded rolling sample across calls.

    Call with exclusive access to the eval model, and trusted preprocessed inputs.
    Sampling is deterministic, not statistically uniform across a dataset.
    """
    if any(m.training for m in model.modules()) or any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('calibration requires eval CPU FP32')
    if any(type(x) is not int for x in (max_rows,max_batches,max_bytes)) or not 1<=max_rows<=4096 or not 1<=max_batches<=256 or not 1<=max_bytes<=256*1024**2:
        raise ValueError('invalid calibration limits')
    layers=eligible(model)
    if not layers or 4*max_rows*sum(m.in_features for m in layers.values())*3>max_bytes:
        raise ValueError('empty calibration or memory budget exceeded')
    samples={}; handles=[]
    def hook(name, layer):
        def capture(_module,args,kwargs):
            x=args[0] if args else kwargs.get('input')
            if not isinstance(x,torch.Tensor) or x.ndim<1 or x.shape[-1]!=layer.in_features or not 0<x.numel()<=MAX_ACTIVATION_ELEMENTS or x.device.type!='cpu' or x.dtype!=torch.float32:
                raise ValueError('invalid activation')
            x=x.detach().reshape(-1,layer.in_features)
            count=min(len(x),max_rows)
            ix=torch.arange(count,dtype=torch.long)*len(x)//count
            chosen=x[ix]
            if not bool(torch.isfinite(chosen).all()):
                raise ValueError('nonfinite activation')
            merged=torch.cat((samples[name],chosen)) if name in samples else chosen
            count=min(len(merged),max_rows)
            samples[name]=merged[torch.arange(count,dtype=torch.long)*len(merged)//count].clone()
        return capture
    seen=0
    try:
        for name,layer in layers.items(): handles.append(layer.register_forward_pre_hook(hook(name,layer),with_kwargs=True))
        for batch in batches:
            if seen>=max_batches: raise ValueError('calibration batch limit')
            (model(batch) if forward is None else forward(model,batch))
            seen+=1
        if not seen or set(samples)!=set(layers): raise ValueError('missing calibration observations')
        return {name:samples[name] for name in layers}
    finally:
        for h in handles: h.remove()
