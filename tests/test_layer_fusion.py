import pytest
import torch
from omega_geodepth.layer_fusion import LayerFusion, collect_layers

@pytest.mark.parametrize('channels',[384,768])
def test_fusion_gradients(channels):
    g=torch.Generator().manual_seed(13)
    features=tuple(torch.randn(7,channels,generator=g) for _ in range(3))
    base=torch.rand(7,5,generator=g)
    f=LayerFusion(channels)
    output,weights=f(base,features)
    assert output.shape==(7,5+channels)
    assert torch.equal(output[:,:5],base)
    torch.testing.assert_close(weights.sum(-1),torch.ones(7))
    output[:,5:].square().mean().backward()
    assert f.gate.weight.grad is not None and f.gate.weight.grad.abs().sum()>0

@pytest.mark.parametrize('bad',['shape','nan','count'])
def test_invalid_features(bad):
    f=LayerFusion(384); base=torch.zeros(2,5); xs=[torch.zeros(2,384) for _ in range(3)]
    if bad=='shape': xs[1]=torch.zeros(2,768)
    if bad=='nan': xs[0][0,0]=float('nan')
    if bad=='count': xs.pop()
    with pytest.raises(ValueError): f(base,tuple(xs))

@pytest.mark.parametrize('model,channels',[('DA3-SMALL',384),('DA3-BASE',768)])
def test_export_contract(model,channels):
    def net(x,ext,intr,layers,gs,ray,strategy):
        assert layers==[5,8,11] and not gs
        return {'aux':{f'feat_layer_{i}':torch.full((1,2,2,2,channels),float(i)) for i in layers}}
    raw,grids=collect_layers(net,torch.zeros(1,2,3,28,28),None,None,model,False)
    assert tuple(grids)==(5,8,11)
    assert all(v.shape==(2,2,2,channels) and v.device.type=='cpu' for v in grids.values())
    assert grids[8][0,0,0,0]==8

@pytest.mark.parametrize('case',['missing','shape','nonfinite'])
def test_export_rejects(case):
    def net(*args):
        aux={f'feat_layer_{i}':torch.zeros(1,1,2,2,384) for i in (5,8,11)}
        if case=='missing': del aux['feat_layer_8']
        if case=='shape': aux['feat_layer_8']=torch.zeros(1,1,2,2,768)
        if case=='nonfinite': aux['feat_layer_8'][0,0,0,0,0]=float('inf')
        return {'aux':aux}
    with pytest.raises(ValueError): collect_layers(net,torch.zeros(1,1,3,28,28),None,None,'DA3-SMALL',False)


def test_patch_sampling():
    from omega_geodepth.layer_fusion import sample_layers
    grid=torch.arange(4,dtype=torch.float32).reshape(1,2,2,1).expand(1,2,2,384)
    grids={i:grid+i for i in (5,8,11)}
    y=torch.tensor([0,13,14,27]); x=torch.tensor([0,14,13,27])
    out=sample_layers(grids,0,y,x,(28,28))
    torch.testing.assert_close(out[0][:,0],torch.tensor([5.,6.,7.,8.]))
    assert all(v.shape==(4,384) for v in out)


def test_invalid_patch_sampling():
    from omega_geodepth.layer_fusion import sample_layers
    grid=torch.zeros(1,2,2,384); grids={i:grid for i in (5,8,11)}
    with pytest.raises(ValueError):
        sample_layers(grids,0,torch.tensor([28]),torch.tensor([0]),(28,28))
