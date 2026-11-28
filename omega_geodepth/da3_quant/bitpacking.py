"""Shared canonical little-endian unsigned bit codec for AQ v2 and v4."""
import numpy as np
import torch

BITS = (4, 6, 8)
MAX_PARAMS = 150_000_000


def _check_bits(bits: int) -> None:
    if type(bits) is not int or bits not in BITS:
        raise ValueError('bits must be 4, 6 or 8')


def pack_unsigned(values: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack uint8 values into canonical little-endian bit stream, without extra trailing bytes."""
    _check_bits(bits)
    if values.dtype != torch.uint8 or values.ndim != 1 or values.numel() == 0:
        raise ValueError('Expected nonempty 1D uint8 values')
    if torch.any(values > ((1 << bits) - 1)).item():
        raise ValueError('Value outside target bit width')
    data = values.detach().cpu().contiguous().numpy()
    padding = (-data.size) % 8
    if padding:
        data = np.pad(data, (0, padding))
    blocks = data.astype(np.uint64, copy=False).reshape(-1, 8)
    shifts = (np.arange(8, dtype=np.uint64) * np.uint64(bits))[None, :]
    words = np.bitwise_or.reduce(np.left_shift(blocks, shifts), axis=1).astype('<u8')
    used = (values.numel() * bits + 7) // 8
    packed = words.view(np.uint8).reshape(-1, 8)[:, :bits].reshape(-1)[:used]
    return torch.from_numpy(packed.copy())


def unpack_unsigned(packed: torch.Tensor, count: int, bits: int) -> torch.Tensor:
    """Validate canonical length/padding and unpack bit stream deterministically."""
    _check_bits(bits)
    if type(count) is not int or count <= 0 or count > MAX_PARAMS:
        raise ValueError('Invalid element count')
    expected = (count * bits + 7) // 8
    if packed.dtype != torch.uint8 or packed.ndim != 1 or packed.numel() != expected:
        raise ValueError('Noncanonical packed data length or dtype')
    rem = (count * bits) % 8
    if rem and (int(packed[-1]) >> rem):
        raise ValueError('Nonzero unused padding bits')
    raw = packed.cpu().contiguous().numpy()
    bytes_needed = ((count + 7) // 8) * bits
    buf = np.zeros(bytes_needed, dtype=np.uint8)
    buf[:raw.size] = raw
    rows = buf.reshape(-1, bits)
    # Append zero bytes to build exactly one uint64 word for every 8 symbols.
    padded = np.zeros((len(rows), 8), dtype=np.uint8)
    padded[:, :bits] = rows
    words = padded.reshape(-1).view('<u8')
    shifts = (np.arange(8, dtype=np.uint64) * np.uint64(bits))[None, :]
    values = np.bitwise_and(np.right_shift(words[:, None], shifts), (1 << bits) - 1)
    return torch.from_numpy(values.astype(np.uint8, copy=False).reshape(-1)[:count].copy())
