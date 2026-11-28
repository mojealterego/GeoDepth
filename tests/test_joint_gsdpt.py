import hashlib
import pytest
import torch
from safetensors.torch import load, save
from omega_geodepth.gsdpt import View, fit, render
from omega_geodepth.joint_gsdpt import JointHead, encode_head, decode_head


@pytest.mark.parametrize('channels', [384, 768])
def test_joint_training_and_reload(channels):
    g = torch.Generator().manual_seed(17)
    k = torch.tensor([[8.,0,3.5],[0,8.,3.5],[0,0,1.]])
    p = torch.eye(4); q = p.clone(); q[0,3] = .15
    yy,xx = torch.meshgrid(torch.arange(8),torch.arange(8),indexing='ij')
    rays = torch.stack(((xx.flatten()-3.5)/8,(yy.flatten()-3.5)/8,torch.ones(64)),1)
    rgb = torch.rand(64,3,generator=g)*.8+.1
    base = torch.cat((rgb,rays[:,:2]),1)
    f = torch.cat((base, *(torch.randn(64,channels,generator=g) for _ in range(3))),1)
    depth = torch.full((64,),2.)
    truth = (rays*2.2,rgb,torch.full((64,),.15),torch.full((64,),.8))
    views = []
    for pose in (p,q):
        im,a,z = render(truth,k,pose,8,8)
        views.append(View(k,pose,im,z,a>.1))
    h = JointHead(channels)
    result = fit(h,f,rays,depth,p,views[:1],views[1:],steps=40,lr=.005)
    print(channels,result)
    assert result['train_after'] < result['train_before']
    assert result['holdout_after'] < result['holdout_before']
    assert torch.count_nonzero(h.fusion.gate.weight)>0
    data,digest = encode_head(h,'1'*64)
    restored = decode_head(data,digest,'1'*64)
    assert not restored.training
    assert all(torch.equal(a,b) for a,b in zip(h(f,rays,depth,p),restored(f,rays,depth,p)))
    assert hashlib.sha256(data).hexdigest()==digest


def test_provenance_and_digest():
    data,digest = encode_head(JointHead(384),'1'*64)
    with pytest.raises(ValueError,match='parent'):
        decode_head(data,digest,'2'*64)
    with pytest.raises(ValueError,match='digest'):
        decode_head(data+b'x',digest,'1'*64)


@pytest.mark.parametrize('corruption',['shape','nan','extra','schema'])
def test_reject_invalid_archive(corruption):
    data,_ = encode_head(JointHead(384),'1'*64)
    state=load(data)
    if corruption=='shape': state['head.proj.weight']=torch.zeros(6,5)
    if corruption=='nan': state['fusion.gate.weight'][0,0]=float('nan')
    if corruption=='extra': state['extra']=torch.zeros(1)
    if corruption=='schema': state['schema'][0]=999
    raw=save(state)
    with pytest.raises(ValueError): decode_head(raw,hashlib.sha256(raw).hexdigest(),'1'*64)


def test_invalid_input():
    h=JointHead(384)
    with pytest.raises(ValueError,match='shape'):
        h(torch.zeros(1,5),torch.ones(1,3),torch.ones(1),torch.eye(4))
