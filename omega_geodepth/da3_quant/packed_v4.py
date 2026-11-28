"""Activation-weighted packed linear weights, not a native low-bit runtime."""
from dataclasses import dataclass
import hashlib
import hmac
import re

import torch
from safetensors.torch import load, save

from .activation_v4 import QuantizedLinear
from .bitpacking import pack_unsigned, unpack_unsigned

MAX_ELEMENTS = 16_777_216
MAX_BYTES = 96 * 1024 * 1024


@dataclass(frozen=True)
class PackedLinear:
    payload: torch.Tensor
    scales: torch.Tensor
    rows: int
    cols: int
    group_size: int
    bits: int


def _layout(rows, cols, group_size, bits):
    if any(type(v) is not int for v in (rows,cols,group_size,bits)) or bits not in (4,6,8) or not 1<=group_size<=256 or min(rows,cols)<1:
        raise ValueError('invalid packed layout')
    groups=(cols+group_size-1)//group_size
    if rows*groups*group_size>MAX_ELEMENTS:
        raise ValueError('packed resource limit')
    return groups


def pack_linear(q: QuantizedLinear, bits: int) -> PackedLinear:
    c=q.codes
    if c.ndim!=3 or c.dtype!=torch.int8:
        raise ValueError('invalid codes')
    rows,groups,gs=c.shape
    if groups!=_layout(rows,q.in_features,gs,bits):
        raise ValueError('invalid group count')
    vmax=(1<<(bits-1))-1
    if bool((c < -vmax).any()) or bool((c > vmax).any()):
        raise ValueError('code range')
    codes=c.reshape(rows,-1)[:,:q.in_features].contiguous()
    payload=pack_unsigned((codes.to(torch.int16)+vmax).to(torch.uint8).flatten(),bits)
    p=PackedLinear(payload,q.scales.detach().cpu().contiguous().clone(),rows,q.in_features,gs,bits)
    _validate(p)
    return p


def _validate(p):
    groups=_layout(p.rows,p.cols,p.group_size,p.bits)
    s=p.scales
    if s.shape!=(p.rows,groups,1) or s.dtype!=torch.float32 or s.device.type!='cpu' or not bool(torch.isfinite(s).all()) or not bool((s>0).all()):
        raise ValueError('invalid scales')
    if p.payload.device.type!='cpu':
        raise ValueError('payload must reside on CPU')
    return groups


def restore_linear(p: PackedLinear) -> torch.Tensor:
    groups=_validate(p)
    u=unpack_unsigned(p.payload,p.rows*p.cols,p.bits)
    vmax=(1<<(p.bits-1))-1
    if bool((u>2*vmax).any()):
        raise ValueError('reserved quantization code')
    codes=(u.float()-vmax).reshape(p.rows,p.cols)
    codes=torch.nn.functional.pad(codes,(0,groups*p.group_size-p.cols)).reshape(p.rows,groups,p.group_size)
    result=(codes*p.scales).reshape(p.rows,-1)[:,:p.cols].contiguous()
    if not bool(torch.isfinite(result).all()):
        raise ValueError('nonfinite restored weights')
    return result


def encode(p: PackedLinear) -> tuple[bytes,str]:
    restore_linear(p)
    data=save({'payload':p.payload.contiguous(),'scales':p.scales.contiguous(),
        'layout':torch.tensor([4,p.rows,p.cols,p.group_size,p.bits],dtype=torch.int64)})
    if len(data)>MAX_BYTES:
        raise ValueError('archive size limit')
    return data,hashlib.sha256(data).hexdigest()


def decode(data: bytes, expected_sha256: str) -> PackedLinear:
    if not isinstance(data,bytes) or not 0<len(data)<=MAX_BYTES:
        raise ValueError('archive size limit')
    if not re.fullmatch('[0-9a-f]{64}',expected_sha256) or not hmac.compare_digest(hashlib.sha256(data).hexdigest(),expected_sha256):
        raise ValueError('archive digest mismatch')
    state=load(data)
    if set(state)!={'payload','scales','layout'} or state['layout'].dtype!=torch.int64 or state['layout'].shape!=(5,):
        raise ValueError('invalid archive contract')
    version,rows,cols,group_size,bits=state['layout'].tolist()
    if version!=4:
        raise ValueError('unsupported archive version')
    p=PackedLinear(state['payload'],state['scales'],rows,cols,group_size,bits)
    restore_linear(p)
    return p
