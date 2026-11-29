import pytest
import torch
from torch import nn
from omega_geodepth.da3_quant.calibration_v4 import collect, eligible

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=nn.Sequential(nn.Linear(4,8),nn.ReLU(),nn.Linear(8,4))
        self.head=nn.Linear(4,2)
    def forward(self,x): return self.head(self.backbone(x))

def test_collect_bounded_deterministic():
    m=Net().eval(); x=torch.arange(80,dtype=torch.float32).reshape(20,4)
    a=collect(m,[x,x+1],max_rows=7); b=collect(m,[x,x+1],max_rows=7)
    assert list(a)==['backbone.0','backbone.2']
    assert all(torch.equal(a[k],b[k]) for k in a)
    assert a['backbone.0'].shape==(7,4)
    assert a['backbone.2'].shape==(7,8)
    assert not any(v.requires_grad for v in a.values())
    assert not any(layer._forward_pre_hooks for layer in m.modules())

def test_cleanup_on_failure():
    m=Net().eval()
    with pytest.raises(ValueError): collect(m,[torch.full((2,4),float('nan'))])
    assert not any(layer._forward_pre_hooks for layer in m.modules())

def test_eval_only():
    with pytest.raises(ValueError): collect(Net(),[torch.ones(2,4)])

def test_missing_observation():
    m=Net().eval()
    with pytest.raises(ValueError): collect(m,[torch.ones(2,4)],forward=lambda m,x: m.head(x))
    assert not any(layer._forward_pre_hooks for layer in m.modules())

def test_budget():
    with pytest.raises(ValueError,match='budget'): collect(Net().eval(),[torch.ones(2,4)],max_rows=16,max_bytes=16)

def test_protected_and_shared():
    m=Net().eval(); m.cam_dec=m.backbone[0]
    assert list(eligible(m))==['backbone.2']

def test_empty():
    with pytest.raises(ValueError): collect(Net().eval(),[])

def test_input_cap():
    with pytest.raises(ValueError): collect(Net().eval(),[torch.ones(2,4)]*3,max_batches=2)

def test_protected_nested_and_buffer_alias():
    m=Net().eval(); m.backbone.camera_head=nn.Linear(4,4)
    m.register_buffer('shadow',m.backbone[0].weight.detach())
    assert list(eligible(m))==['backbone.2']

def test_keyword_input():
    m=Net().eval()
    def forward(m,x): return m.backbone[2](input=m.backbone[1](m.backbone[0](input=x)))
    a=collect(m,[torch.ones(2,4)],forward=forward)
    assert set(a)=={'backbone.0','backbone.2'}
