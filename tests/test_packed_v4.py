from dataclasses import replace
import hashlib
import pytest
import torch
from omega_geodepth.da3_quant.activation_v4 import quantize_linear
from omega_geodepth.da3_quant.packed_v4 import pack_linear, restore_linear, encode, decode

@pytest.mark.parametrize('bits',[4,6,8])
def test_roundtrip(bits):
    g=torch.Generator().manual_seed(19)
    q=quantize_linear(torch.randn(9,67,generator=g),torch.randn(20,67,generator=g),bits=bits,group_size=32)
    p=pack_linear(q,bits)
    data,digest=encode(p)
    restored=decode(data,digest)
    assert torch.equal(restore_linear(restored),q.restore())
    assert p.payload.numel()==(9*67*bits+7)//8
    assert hashlib.sha256(data).hexdigest()==digest

def test_reserved_symbol():
    p=pack_linear(quantize_linear(torch.ones(1,1),torch.ones(1,1),group_size=1),4)
    with pytest.raises(ValueError,match='reserved'):
        restore_linear(replace(p,payload=torch.tensor([15],dtype=torch.uint8)))

def test_unused_bits():
    p=pack_linear(quantize_linear(torch.ones(1,1),torch.ones(1,1),group_size=1),4)
    with pytest.raises(ValueError,match='padding'):
        restore_linear(replace(p,payload=torch.tensor([128],dtype=torch.uint8)))

def test_invalid_digest():
    with pytest.raises(ValueError,match='digest'):
        decode(b'bad','0'*64)

def test_invalid_scales():
    p=pack_linear(quantize_linear(torch.ones(1,1),torch.ones(1,1),group_size=1),4)
    with pytest.raises(ValueError,match='scales'):
        restore_linear(replace(p,scales=torch.zeros_like(p.scales)))

def test_resource_limit():
    p=pack_linear(quantize_linear(torch.ones(1,1),torch.ones(1,1),group_size=1),4)
    with pytest.raises(ValueError,match='limit'):
        restore_linear(replace(p,rows=16777217))

def test_reject_wrong_bit_width():
    q=quantize_linear(torch.ones(1,1),torch.ones(1,1),bits=8,group_size=1)
    with pytest.raises(ValueError,match='range'):
        pack_linear(q,4)

@pytest.mark.parametrize('bits',[4,6,8])
def test_codec_reference(bits):
    from omega_geodepth.da3_quant.bitpacking import pack_unsigned, unpack_unsigned
    for count in range(1,34):
        v=torch.arange(count,dtype=torch.int64).mul(17).remainder(1<<bits).to(torch.uint8)
        reference=sum(int(x)<<(i*bits) for i,x in enumerate(v)).to_bytes((count*bits+7)//8,'little')
        packed=pack_unsigned(v,bits)
        assert bytes(packed.tolist())==reference
        assert torch.equal(unpack_unsigned(packed,count,bits),v)
