"""Experimental multi-level DA3 patch fusion; no pretrained head is implied."""
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

LAYERS = (5, 8, 11)
CHANNELS = {'DA3-SMALL': 384, 'DA3-BASE': 768}
PATCH = 14
MAX_SIDE = 504


@torch.no_grad()
def collect_layers(net, x: torch.Tensor, ext, intr, model_id: str, ray: bool):
    """Request three native auxiliary layers in a single network forward."""
    if model_id not in CHANNELS or x.ndim != 5:
        raise ValueError('invalid feature model or input rank')
    b, n, c, h, w = x.shape
    if b != 1 or not 1 <= n <= 8 or c != 3 or not all(PATCH <= d <= MAX_SIDE and d % PATCH == 0 for d in (h,w)):
        raise ValueError('invalid feature input shape or resource limit')
    raw = net(x, ext, intr, list(LAYERS), False, ray, 'middle')
    aux = raw.get('aux') if isinstance(raw, Mapping) else None
    if not isinstance(aux, Mapping):
        raise ValueError('missing native auxiliary features')
    grids = {}
    for i in LAYERS:
        t = aux.get(f'feat_layer_{i}')
        if not isinstance(t, torch.Tensor) or not t.is_floating_point() or t.shape != (b,n,h//PATCH,w//PATCH,CHANNELS[model_id]):
            raise ValueError('invalid native feature shape')
        grid = t[0].detach().to(device='cpu',dtype=torch.float32).contiguous().clone()
        if not bool(torch.isfinite(grid).all()):
            raise ValueError('nonfinite native features')
        grids[i] = grid
    return raw, grids


def sample_layers(grids, index: int, y: torch.Tensor, x: torch.Tensor, image_shape: tuple[int,int]):
    """Select matching descriptors for observed pixel coordinates, without upsampling."""
    h,w = image_shape
    if not all(type(d) is int and PATCH <= d <= MAX_SIDE and d % PATCH == 0 for d in (h,w)) or set(grids) != set(LAYERS):
        raise ValueError('invalid patch layout')
    if y.dtype != torch.long or x.dtype != torch.long or y.device.type != 'cpu' or x.device.type != 'cpu' or y.ndim != 1 or x.shape != y.shape or not 1 <= y.numel() <= 512:
        raise ValueError('invalid pixel coordinates')
    if bool(((y<0)|(y>=h)|(x<0)|(x>=w)).any()):
        raise ValueError('pixel outside image')
    shape = grids[LAYERS[0]].shape
    if len(shape)!=4 or not 1<=shape[0]<=8 or shape[1:3]!=(h//PATCH,w//PATCH) or shape[3] not in CHANNELS.values() or type(index) is not int or not 0<=index<shape[0]:
        raise ValueError('invalid feature grid')
    out=[]
    for i in LAYERS:
        g=grids[i]
        if g.shape!=shape or g.dtype!=torch.float32 or g.device.type!='cpu':
            raise ValueError('feature grid mismatch')
        s=g[index,y//PATCH,x//PATCH]
        if not bool(torch.isfinite(s).all()):
            raise ValueError('nonfinite sampled features')
        out.append(s)
    return tuple(out)


class LayerFusion(nn.Module):
    """Per-observation learned softmax gates across normalized transformer depths."""
    def __init__(self, channels: int):
        super().__init__()
        if channels not in CHANNELS.values():
            raise ValueError('unsupported feature width')
        self.channels = channels
        self.gate = nn.Linear(channels, 1, bias=False)
        nn.init.zeros_(self.gate.weight)

    def forward(self, base: torch.Tensor, descriptors: tuple[torch.Tensor,...]):
        if base.ndim!=2 or base.shape[1]!=5 or not 1<=base.shape[0]<=512 or len(descriptors)!=len(LAYERS):
            raise ValueError('invalid fusion input')
        if base.dtype!=torch.float32 or base.device!=self.gate.weight.device or not bool(torch.isfinite(base).all()):
            raise ValueError('invalid base features')
        if any(t.shape!=(len(base),self.channels) or t.dtype!=base.dtype or t.device!=base.device or not bool(torch.isfinite(t).all()) for t in descriptors):
            raise ValueError('invalid layer features')
        stack=F.layer_norm(torch.stack(descriptors,dim=1),(self.channels,))
        weights=torch.softmax(self.gate(stack).squeeze(-1),dim=-1)
        fused=(weights.unsqueeze(-1)*stack).sum(dim=1)
        if not bool(torch.isfinite(fused).all()):
            raise ValueError('nonfinite fused features')
        return torch.cat((base,fused),dim=-1),weights
