"""Reference AQ v4 delta archive, applied only to an exact CPU FP32 parent.

Not a standalone checkpoint or native low-bit runtime. Layer-local error gates
are not a substitute for end-to-end depth metrics. Use disjoint calibration and
validation scenes and exclusive access to an eval model throughout.
"""
import hashlib
import hmac
import json
import math
import re

import torch
from safetensors.torch import load, save

from .activation_v4 import quantize_linear
from .calibration_v4 import collect, eligible
from .packed_v4 import decode, encode, pack_linear, restore_linear

MAX_ARCHIVE = 256*1024**2
MAX_STATE = 1024**3
MAX_OUTPUT_ELEMENTS = 16_777_216


def _fingerprint(model):
    state=model.state_dict()
    if not state or any(not isinstance(t,torch.Tensor) or t.device.type!='cpu' or t.layout!=torch.strided for t in state.values()):
        raise ValueError('unsupported parent state')
    if sum(t.numel()*t.element_size() for t in state.values())>MAX_STATE:
        raise ValueError('parent state budget exceeded')
    h=hashlib.sha256(b'omega-aq-v4-parent\0')
    for name,t in sorted(state.items()):
        header=json.dumps([name,str(t.dtype),list(t.shape)],ensure_ascii=True,separators=(',',':')).encode()
        h.update(len(header).to_bytes(8,'little')); h.update(header)
        h.update(memoryview(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return h.digest()


def _error(w, reconstructed, x):
    if len(x)*w.shape[0]>MAX_OUTPUT_ELEMENTS:
        raise ValueError('validation output budget exceeded')
    target=x.double()@w.double().T
    residual=x.double()@(reconstructed.double()-w.double()).T
    ratio=float(torch.linalg.vector_norm(residual)/torch.linalg.vector_norm(target).clamp_min(1e-12))
    if not math.isfinite(ratio): raise ValueError('nonfinite validation error')
    return ratio


@torch.no_grad()
def calibrate_and_pack(model, calibration, validation, *, max_error=.05, group_size=64,
                       max_rows=128, max_batches=16, max_sample_bytes=64*1024**2,
                       max_archive_bytes=MAX_ARCHIVE, forward=None):
    """Try 4, 6, then 8 bits; retain FP32 on failure or no net layer saving."""
    if not isinstance(max_error,(float,int)) or isinstance(max_error,bool) or not math.isfinite(max_error) or not 0<=max_error<=1:
        raise ValueError('invalid validation threshold')
    if type(group_size) is not int or not 1<=group_size<=256 or type(max_archive_bytes) is not int or not 1<=max_archive_bytes<=MAX_ARCHIVE:
        raise ValueError('invalid archive configuration')
    parent=_fingerprint(model)
    options=dict(max_rows=max_rows,max_batches=max_batches,max_bytes=max_sample_bytes,forward=forward)
    a=collect(model,calibration,**options); b=collect(model,validation,**options)
    if all(torch.equal(a[k],b[k]) for k in a):
        raise ValueError('identical calibration and validation samples')
    layers=eligible(model)
    archive={'__schema__':torch.tensor([4],dtype=torch.int64), '__parent__':torch.tensor(list(parent),dtype=torch.uint8)}
    records={}; original_bytes=0; packed_bytes=0
    for name,layer in layers.items():
        w=layer.weight.detach(); size=w.numel()*w.element_size(); original_bytes+=size
        record={'bits':32,'relative_output_error':0.,'bytes':size}
        if not bool(torch.isfinite(w).all()): raise ValueError('nonfinite parent weights')
        for bits in (4,6,8):
            p=pack_linear(quantize_linear(w,a[name],bits=bits,group_size=group_size),bits)
            error=_error(w,restore_linear(p),b[name])
            if error>max_error: continue
            raw,_=encode(p)
            if len(raw)>=size: continue
            if packed_bytes+len(raw)>max_archive_bytes: raise ValueError('archive budget exceeded')
            archive[name+'.weight']=torch.frombuffer(bytearray(raw),dtype=torch.uint8)
            packed_bytes+=len(raw); record={'bits':bits,'relative_output_error':error,'bytes':len(raw)}; break
        records[name]=record
    if not hmac.compare_digest(parent,_fingerprint(model)): raise ValueError('parent changed during calibration')
    data=save(archive)
    if len(data)>max_archive_bytes: raise ValueError('archive budget exceeded')
    return data,hashlib.sha256(data).hexdigest(),{'packed_layers':len(archive)-2,'original_bytes':original_bytes,
        'packed_bytes':packed_bytes+sum(r['bytes'] for r in records.values() if r['bits']==32),
        'archive_bytes':len(data),'max_error':max_error,'layers':records}


@torch.no_grad()
def restore_state(model, data: bytes, expected_sha256: str):
    """Return a strict-load-compatible state dict; never modify the parent model.

    Unchanged state tensors reference the parent, as with nn.Module.state_dict().
    """
    if not isinstance(data,bytes) or not 0<len(data)<=MAX_ARCHIVE:
        raise ValueError('archive size limit')
    if not isinstance(expected_sha256,str) or not re.fullmatch('[0-9a-f]{64}',expected_sha256) or not hmac.compare_digest(hashlib.sha256(data).hexdigest(),expected_sha256):
        raise ValueError('archive digest mismatch')
    archive=load(data); schema=archive.pop('__schema__',None); parent=archive.pop('__parent__',None)
    if schema is None or schema.dtype!=torch.int64 or schema.shape!=(1,) or schema.item()!=4:
        raise ValueError('invalid schema')
    if parent is None or parent.dtype!=torch.uint8 or parent.shape!=(32,) or not hmac.compare_digest(bytes(parent.tolist()),_fingerprint(model)):
        raise ValueError('parent digest mismatch')
    allowed={name+'.weight' for name in eligible(model)}
    if not set(archive)<=allowed: raise ValueError('protected or unknown weight')
    result=model.state_dict()
    for key,blob in archive.items():
        if blob.dtype!=torch.uint8 or blob.ndim!=1: raise ValueError('invalid packed payload')
        raw=blob.numpy().tobytes(); w=restore_linear(decode(raw,hashlib.sha256(raw).hexdigest()))
        if w.shape!=result[key].shape or w.dtype!=result[key].dtype: raise ValueError('packed weight shape or dtype mismatch')
        result[key]=w
    return result
