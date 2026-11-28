"""Joint experimental DINOv2 fusion and Gaussian head, with pinned state format.

This trains the two heads, not the frozen DA3 backbone. Parent SHA is a caller
supplied identity pin, not proof of where the calibration data originated.
"""
import hashlib
import hmac
import re

import torch
from torch import nn
from safetensors.torch import load, save

from .gsdpt import GaussianHead
from .layer_fusion import LayerFusion, CHANNELS

MAX_BYTES = 128 * 1024
SCHEMA = 1


class JointHead(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        if type(channels) is not int or channels not in CHANNELS.values():
            raise ValueError('invalid backbone width')
        self.channels = channels
        self.fusion = LayerFusion(channels)
        self.head = GaussianHead(5 + channels)

    def forward(self, features, rays, depth, pose):
        # Match the existing fit() contract, allowing both modules to train.
        if features.ndim != 2 or features.shape[1] != 5 + 3*self.channels or not 1 <= features.shape[0] <= 512:
            raise ValueError('invalid joint feature shape')
        fused, _ = self.fusion(features[:, :5], features[:, 5:].split(self.channels, dim=1))
        return self.head(fused, rays, depth, pose)


def _pin(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('invalid parent or archive digest')
    return bytes.fromhex(value)


def _validate_state(state, channels):
    shapes = {'fusion.gate.weight': (1, channels), 'head.proj.weight': (6, 5+channels), 'head.proj.bias': (6,)}
    if set(state) != set(shapes):
        raise ValueError('invalid state keys')
    for key, shape in shapes.items():
        t = state[key]
        if t.shape != shape or t.dtype != torch.float32 or not bool(torch.isfinite(t).all()):
            raise ValueError('invalid state tensor')


def encode_head(head: JointHead, parent_sha256: str) -> tuple[bytes, str]:
    pin = _pin(parent_sha256)
    state = {k: v.detach().cpu().contiguous().clone() for k,v in head.state_dict().items()}
    _validate_state(state, head.channels)
    state['schema'] = torch.tensor([SCHEMA, head.channels], dtype=torch.int64)
    state['parent'] = torch.tensor(list(pin), dtype=torch.uint8)
    data = save(state)
    if len(data) > MAX_BYTES:
        raise ValueError('archive size limit')
    return data, hashlib.sha256(data).hexdigest()


def decode_head(data: bytes, expected_sha256: str, parent_sha256: str) -> JointHead:
    pin = _pin(parent_sha256)
    expected = _pin(expected_sha256)
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_BYTES:
        raise ValueError('archive size limit')
    if not hmac.compare_digest(hashlib.sha256(data).digest(), expected):
        raise ValueError('archive digest mismatch')
    state = load(data)
    schema = state.pop('schema', None)
    parent = state.pop('parent', None)
    if schema is None or schema.dtype != torch.int64 or schema.shape != (2,):
        raise ValueError('invalid schema')
    version, channels = schema.tolist()
    if version != SCHEMA or channels not in CHANNELS.values():
        raise ValueError('unsupported schema')
    if parent is None or parent.dtype != torch.uint8 or parent.shape != (32,) or not hmac.compare_digest(bytes(parent.tolist()), pin):
        raise ValueError('parent digest mismatch')
    _validate_state(state, channels)
    with torch.random.fork_rng(devices=[]):
        head = JointHead(channels)
    head.load_state_dict(state, strict=True)
    return head.eval()
