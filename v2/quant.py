"""Post-training storage study. Keep actual inference dtype separate from serialized codes."""

import math

import torch
from torch.nn import functional as F

from .cache import measure, prefix
from .metrics import documents, score
from .model import Config, Decoder
from .train import CK, DEVICE, load, read, write

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def family(name):
    if name == "token.weight":
        return "shared"
    if "attn" in name:
        return "attention"
    if "expand" in name or "project" in name:
        return "feedforward"
    return "other"


def encode(w, bits, kind):
    if bits not in (4, 8) or kind not in ("tensor", "row", "group"):
        raise ValueError("Unknown quantizer")
    w = w.detach().float().cpu()
    length = {"row": w.size(-1), "tensor": w.numel(), "group": 64}[kind]
    blocks = F.pad(w.flatten(), (0, (-w.numel()) % length)).view(-1, length)
    bound = 2 ** (bits - 1) - 1
    scale = blocks.abs().amax(1, keepdim=True).clamp_min(1e-12) / bound
    codes = (blocks / scale).round().clamp(-bound, bound).to(torch.int8)
    if bits == 4:
        u = (codes.flatten() + 8).byte()
        if len(u) % 2:
            u = F.pad(u, (0, 1))
        codes = u[::2] | (u[1::2] << 4)
    return dict(bits=bits, shape=list(w.shape), length=length, scale=scale, codes=codes)


def decode(obj):
    if isinstance(obj, torch.Tensor):
        return obj.float()
    length = obj["length"]
    codes = obj["codes"]
    scale = obj["scale"]
    if obj["bits"] == 4:
        pairs = torch.stack((codes & 15, codes >> 4), 1).flatten()
        codes = pairs[: len(scale) * length].reshape(-1, length).float() - 8
    shape = obj["shape"]
    return (codes.float() * scale).flatten()[: math.prod(shape)].reshape(shape)


def pack(weights, scheme):
    result = {}
    for key, w in weights.items():
        choice = scheme[family(key)] if isinstance(scheme, dict) else scheme
        if choice in DTYPES or w.ndim != 2:
            result[key] = w.to(dtype=DTYPES.get(choice, torch.float32), device="cpu")
        else:
            bits, kind = choice.split("_")
            result[key] = encode(w, int(bits), kind)
    return result


def reconstruct(config, packed):
    model = Decoder(config)
    model.load_state_dict({k: decode(v) for k, v in packed.items()})
    return model.eval()


def interventions(base, dev):
    """Separate tied input and output effects temporarily for diagnosis."""
    reference = score(base.to(DEVICE), dev)[0]["loss"]
    base.cpu()
    rows = {}
    for name in ("shared", "attention", "feedforward", "input_only", "readout_only"):
        rule = {
            k: ("4_group" if k == name else "fp32")
            for k in ("shared", "attention", "feedforward", "other")
        }
        m = reconstruct(base.c, pack(base.state_dict(), rule)).to(DEVICE)
        if name.endswith("_only"):
            original = base.token.weight.detach()
            compressed = decode(encode(original, 4, "group"))
            # A hook overrides only the embedding lookup. F.linear reads the parameter directly.
            input_table = (compressed if name == "input_only" else original).to(DEVICE)
            if name == "readout_only":
                m.token.weight.data.copy_(compressed)
            m.token.register_forward_hook(
                lambda mod, args, out: F.embedding(args[0], input_table)
            )
        cost = score(m, dev)[0]["loss"]
        rows[name] = dict(loss=cost, delta=cost - reference)
        del m
    return reference, rows


def main():
    torch.set_num_threads(3)
    base = load("base_modern", "cpu")
    dev = documents("dev", 128)
    reference, rows = interventions(base, dev)
    # Predeclared rule: protect component families costing over .01 dev nats/ID.
    mixed = {
        k: ("8_group" if rows[k]["delta"] > 0.01 else "4_group")
        for k in ("shared", "attention", "feedforward")
    }
    mixed["other"] = "fp32"
    rank = {k: "4_group" for k in ("shared", "attention", "feedforward")}
    rank[max(rank, key=lambda k: rows[k]["delta"])] = "8_group"
    rank["other"] = "fp32"
    write(
        "sensitivity",
        dict(
            reference=reference,
            rows=rows,
            policy=mixed,
            rank_policy=rank,
            documents=len(dev),
        ),
    )
    final = documents("final")
    results = []
    for name in [
        "fp32",
        "fp16",
        "bf16",
        "8_tensor",
        "8_row",
        "8_group",
        "4_tensor",
        "4_row",
        "4_group",
        "mixed",
        "rank",
    ]:
        obj = pack(base.state_dict(), {"mixed": mixed, "rank": rank}.get(name, name))
        file = CK / f"storage_{name}.pt"
        torch.save({"config": vars(base.c), "state": obj}, file)
        saved = torch.load(file, map_location="cpu", weights_only=True)
        m = reconstruct(Config(**saved["config"]), saved["state"])
        for runtime in ["fp32", name] if name in ("fp16", "bf16") else ["fp32"]:
            m = m.to(device=DEVICE, dtype=DTYPES[runtime])
            # Preserve RoPE phase tables in FP32 until sliced for use.
            m.cos, m.sin = base.cos.to(DEVICE), base.sin.to(DEVICE)
            quality, _, pred = score(m, final, read("corpus")["final"]["utf8"])
            if name == "fp32":
                original = pred
                original_size = file.stat().st_size
            timing = measure(m, prefix(1, 128), "static")
            row = dict(
                storage=name,
                runtime=runtime,
                bytes=file.stat().st_size,
                ratio=original_size / file.stat().st_size,
                agreement=(pred == original).float().mean().item(),
                **quality,
                **timing,
            )
            results.append(row)
            print(name, runtime, round(row["ppl"], 3), flush=True)
        del m
        write("compression", results)
    for row in results:
        row["pareto"] = row["runtime"] == "fp32" and not any(
            x["runtime"] == "fp32"
            and x["bytes"] <= row["bytes"]
            and x["ppl"] <= row["ppl"]
            and (x["bytes"] < row["bytes"] or x["ppl"] < row["ppl"])
            for x in results
        )
    write("compression", results)


if __name__ == "__main__":
    main()
