import hashlib
import pytest
import torch
from torch import nn
from safetensors.torch import load, save
from omega_geodepth.da3_quant.standalone_v4 import build_archive, restore_archive
from omega_geodepth.da3_quant.pipeline_v4 import calibrate_and_pack, restore_state

class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.backbone=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,64)); self.head=nn.Linear(64,2)
    def forward(self,x): return self.head(self.backbone(x))

def fixture():
    torch.manual_seed(21); model=Net().eval()
    delta,digest,report=calibrate_and_pack(model,[torch.randn(32,64)],[torch.randn(32,64)],max_error=.2)
    assert report['packed_layers']==2
    return model,delta,digest

def test_roundtrip_without_parent_weights():
    model,delta,digest=fixture(); expected=restore_state(model,delta,digest)
    data,pin=build_archive(model,delta,digest)
    fresh=Net().eval(); assert not torch.equal(fresh.head.weight,model.head.weight)
    state=restore_archive(fresh,data,pin)
    assert all(torch.equal(state[k],v) for k,v in expected.items())
    fresh.load_state_dict(state,strict=True)
    assert torch.isfinite(fresh(torch.ones(2,64))).all()
    assert len(data)<sum(t.numel()*t.element_size() for t in model.state_dict().values())

def test_digest_and_schema():
    model,delta,digest=fixture(); data,pin=build_archive(model,delta,digest)
    with pytest.raises(ValueError,match='digest'): restore_archive(Net(),data+b'x',pin)
    state=load(data); state['schema'][0]=99; bad=save(state)
    with pytest.raises(ValueError,match='schema'): restore_archive(Net(),bad,hashlib.sha256(bad).hexdigest())

@pytest.mark.parametrize('mode',['missing','extra','protected','shape','dtype','nan','duplicate'])
def test_invalid_archive(mode):
    model,delta,digest=fixture(); data,_=build_archive(model,delta,digest); s=load(data)
    if mode=='missing': del s['raw:head.bias']
    if mode=='extra': s['raw:extra']=torch.ones(1)
    if mode=='protected': s['packed:head.weight']=s.pop('packed:backbone.0.weight'); del s['raw:head.weight']
    if mode=='shape': s['raw:head.bias']=torch.zeros(3)
    if mode=='dtype': s['raw:head.bias']=torch.zeros(2,dtype=torch.float64)
    if mode=='nan': s['raw:head.bias'][0]=float('nan')
    if mode=='duplicate': s['raw:backbone.0.weight']=model.backbone[0].weight.detach().clone()
    bad=save(s)
    with pytest.raises(ValueError): restore_archive(Net(),bad,hashlib.sha256(bad).hexdigest())

def test_wrong_parent():
    model,delta,digest=fixture()
    with torch.no_grad(): model.head.bias.add_(1)
    with pytest.raises(ValueError,match='parent'): build_archive(model,delta,digest)


def test_shared_state_consistency():
    model=Net().eval(); model.alias=model.head
    a=[torch.randn(32,64)]; b=[torch.randn(32,64)]
    delta,digest,_=calibrate_and_pack(model,a,b,max_error=.2)
    data,pin=build_archive(model,delta,digest)
    fresh=Net().eval(); fresh.alias=fresh.head
    state=restore_archive(fresh,data,pin)
    assert torch.equal(state['alias.weight'],state['head.weight'])
    s=load(data); s['raw:alias.weight'][0,0]+=1; bad=save(s)
    with pytest.raises(ValueError,match='shared'): restore_archive(fresh,bad,hashlib.sha256(bad).hexdigest())


def test_fp32_fallback():
    model=Net().eval(); delta,digest,_=calibrate_and_pack(model,[torch.randn(32,64)],[torch.randn(32,64)],max_error=0.)
    data,pin=build_archive(model,delta,digest)
    state=restore_archive(Net(),data,pin)
    assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())


def test_unsupported_shared_view_rejected_on_build():
    model=Net().eval(); model.register_buffer('view',model.head.weight.detach().flatten())
    delta,digest,_=calibrate_and_pack(model,[torch.randn(32,64)],[torch.randn(32,64)],max_error=.2)
    with pytest.raises(ValueError,match='shared'): build_archive(model,delta,digest)
