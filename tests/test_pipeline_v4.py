import hashlib
import pytest
import torch
from torch import nn
from safetensors.torch import load, save
from omega_geodepth.da3_quant.pipeline_v4 import calibrate_and_pack, restore_state

class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.backbone=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,64)); self.cam_dec=nn.Linear(64,4); self.head=nn.Linear(64,1)
    def forward(self,x):
        x=self.backbone(x); return self.head(x),self.cam_dec(x)

def fixture():
    torch.manual_seed(31); m=Model().eval()
    return m,[torch.randn(32,64)],[torch.randn(32,64)]

def test_pipeline_and_protected_weights():
    m,a,b=fixture(); orig={k:v.clone() for k,v in m.state_dict().items()}
    data,digest,report=calibrate_and_pack(m,a,b,max_error=.2)
    assert report['packed_layers']==2 and report['packed_bytes']<report['original_bytes']
    state=restore_state(m,data,digest)
    assert set(state)==set(orig)
    for k in orig:
        assert torch.equal(m.state_dict()[k],orig[k])
        if not k.startswith('backbone.') or not k.endswith('.weight'): assert torch.equal(state[k],orig[k])
    assert not torch.equal(state['backbone.0.weight'],orig['backbone.0.weight'])
    other=Model().eval(); other.load_state_dict(state,strict=True)
    assert torch.isfinite(other(b[0])[0]).all()

def test_quality_fallback():
    m,a,b=fixture(); data,digest,report=calibrate_and_pack(m,a,b,max_error=0.)
    assert report['packed_layers']==0
    state=restore_state(m,data,digest)
    assert all(torch.equal(v,state[k]) for k,v in m.state_dict().items())

def test_parent_pin_and_digest():
    m,a,b=fixture(); data,digest,_=calibrate_and_pack(m,a,b)
    with pytest.raises(ValueError,match='digest'): restore_state(m,data+b'x',digest)
    with torch.no_grad(): m.head.bias.add_(1)
    with pytest.raises(ValueError,match='parent'): restore_state(m,data,digest)

def test_forbidden_layer():
    m,a,b=fixture(); data,digest,_=calibrate_and_pack(m,a,b,max_error=.2)
    state=load(data); state['head.weight']=state['backbone.0.weight'].clone(); raw=save(state)
    with pytest.raises(ValueError,match='protected'): restore_state(m,raw,hashlib.sha256(raw).hexdigest())

def test_same_calibration_rejected():
    m,a,b=fixture()
    with pytest.raises(ValueError,match='identical'): calibrate_and_pack(m,a,a)

def test_invalid_threshold():
    m,a,b=fixture()
    with pytest.raises(ValueError): calibrate_and_pack(m,a,b,max_error=float('nan'))

def test_archive_limit():
    m,a,b=fixture()
    with pytest.raises(ValueError,match='budget'): calibrate_and_pack(m,a,b,max_error=.2,max_archive_bytes=64)
