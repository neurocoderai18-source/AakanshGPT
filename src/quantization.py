"""Symmetric per-row weight storage. Inference uses restored FP32 tensors."""

import torch


def pack(weights, bits):
    if bits not in (4, 8, 16, 32):
        raise ValueError(bits)
    packed = {}
    for name, w in weights.items():
        w = w.detach().float().cpu()
        if bits >= 16 or w.ndim != 2:
            packed[name] = w.half() if bits == 16 else w
            continue
        bound = 2 ** (bits - 1) - 1
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / bound
        q = (w / scale).round().clamp(-bound, bound).to(torch.int8)
        if bits == 4:
            u = (q.flatten() + 8).byte()
            if u.numel() % 2:
                u = torch.cat([u, u.new_zeros(1)])
            q = u[::2] | (u[1::2] << 4)
        packed[name] = (q, scale, w.shape)
    return packed


def unpack(packed):
    result = {}
    for name, value in packed.items():
        if isinstance(value, torch.Tensor):
            result[name] = value.float()
        else:
            q, scale, shape = value
            if q.dtype == torch.uint8:
                u = torch.stack((q & 15, q >> 4), dim=1)
                q = u.flatten()[: shape.numel()].reshape(shape).float() - 8
            result[name] = q.float() * scale
    return result
