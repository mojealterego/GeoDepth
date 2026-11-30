"""Standalone AQ v4 weights for a trusted, freshly constructed architecture.

No original weight values are needed on restore. This is a transport format;
restoration materializes floating-point weights, not native low-bit inference.
"""
import hashlib
import hmac
import re

import torch
from safetensors.torch import load, save

from .calibration_v4 import eligible
from .packed_v4 import decode, restore_linear
from .pipeline_v4 import restore_state

MAX_BYTES = 1024**3
MAX_TENSORS = 10000


def _checked_state(model):
    state = model.state_dict()
    if not 0 < len(state) <= MAX_TENSORS or any(not isinstance(t,torch.Tensor) or t.device.type != 'cpu' or t.layout != torch.strided for t in state.values()):
        raise ValueError('unsupported architecture state')
    if sum(t.numel()*t.element_size() for t in state.values()) > MAX_BYTES:
        raise ValueError('state budget exceeded')
    return state


def _read(data, digest):
    if not isinstance(data,bytes) or not 0 < len(data) <= MAX_BYTES:
        raise ValueError('archive size limit')
    if not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest) or not hmac.compare_digest(hashlib.sha256(data).hexdigest(),digest):
        raise ValueError('archive digest mismatch')
    return load(data)


def _check_aliases(expected,result):
    # Strict loading shared state must not silently overwrite inconsistent aliases.
    # Reject shared storage layouts rather than guessing view/alias semantics.
    aliases = {}
    for name,t in expected.items():
        if t.numel():
            key = t.untyped_storage().data_ptr()
            if key in aliases:
                other = aliases[key]
                if (t.shape,t.stride(),t.storage_offset(),t.dtype) != (expected[other].shape,expected[other].stride(),expected[other].storage_offset(),expected[other].dtype) or not torch.equal(result[name],result[other]):
                    raise ValueError('inconsistent shared state')
            else:
                aliases[key] = name


@torch.no_grad()
def build_archive(model, delta: bytes, digest: str):
    """Validate delta against its exact parent, preserve packed bytes and all raw state."""
    state = _checked_state(model)
    restored = restore_state(model,delta,digest)
    _check_aliases(state,restored)
    blobs = _read(delta,digest)
    blobs.pop('__schema__'); parent = blobs.pop('__parent__')
    result = {'schema':torch.tensor([4,1],dtype=torch.int64),'parent':parent}
    for name,t in state.items():
        if name in blobs:
            result['packed:'+name] = blobs[name]
        else:
            if (t.is_floating_point() or t.is_complex()) and not bool(torch.isfinite(t).all()):
                raise ValueError('nonfinite raw state')
            result['raw:'+name] = t.detach().contiguous().clone()
    del restored
    if sum(t.numel()*t.element_size() for t in result.values()) > MAX_BYTES:
        raise ValueError('archive budget exceeded')
    data = save(result)
    if len(data) > MAX_BYTES:
        raise ValueError('archive budget exceeded')
    return data,hashlib.sha256(data).hexdigest()


@torch.no_grad()
def restore_archive(architecture, data: bytes, digest: str):
    """Validate exact keys/shapes/dtypes and return a strict-load state dictionary."""
    expected = _checked_state(architecture)
    archive = _read(data,digest)
    schema = archive.pop('schema',None); parent = archive.pop('parent',None)
    if schema is None or schema.dtype != torch.int64 or schema.shape != (2,) or schema.tolist() != [4,1]:
        raise ValueError('invalid schema')
    if parent is None or parent.dtype != torch.uint8 or parent.shape != (32,):
        raise ValueError('invalid parent metadata')
    allowed = {name+'.weight' for name in eligible(architecture)}
    if len(archive) != len(expected):
        raise ValueError('state key count mismatch')
    result = {}
    for key,t in archive.items():
        kind,sep,name = key.partition(':')
        if not sep or name not in expected or name in result:
            raise ValueError('unknown or duplicate state key')
        if kind == 'packed':
            if name not in allowed or t.dtype != torch.uint8 or t.ndim != 1:
                raise ValueError('protected or invalid packed weight')
            raw = t.numpy().tobytes()
            t = restore_linear(decode(raw,hashlib.sha256(raw).hexdigest()))
        elif kind != 'raw':
            raise ValueError('invalid state encoding')
        if t.shape != expected[name].shape or t.dtype != expected[name].dtype:
            raise ValueError('state shape or dtype mismatch')
        if (t.is_floating_point() or t.is_complex()) and not bool(torch.isfinite(t).all()):
            raise ValueError('nonfinite state tensor')
        result[name] = t
    if set(result) != set(expected):
        raise ValueError('missing state keys')
    _check_aliases(expected,result)
    return result
