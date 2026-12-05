"""tools/q4_canon.py - rewrite a Qwen4-35B-A3B GGUF (Unsloth, llama.cpp's current converter) into the tensor layout
this engine reads (the layout of the Qwen3.8-Flash-Next GGUFs it was written against).

    python tools/q4_canon.py --gguf Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --out Qwen4-35B-A3B-strata-Q8_0.gguf

Both files are architecture qwen4exp.  The newer converter merges matrices that read the same input; each merge is a
plain row concatenation (llama.cpp src/models/qwen4exp.cpp, create_merged / build_hc_mix / build_layer_attn_linear):

    blk.N.attn_qkv_gate      [n_embd, qkv + v]   -> attn_qkv [n_embd, qkv]  +  attn_gate [n_embd, v]     (rows, as stored)
    blk.N.ssm_beta_alpha     [n_embd, 2 * h_v]   -> ssm_beta [n_embd, h_v]  +  ssm_alpha [n_embd, h_v]   (F32)
    blk.N.hc_X_down_inject   [hc_dim, lr + hc]   -> hc_X_down [hc_dim, lr]  +  hc_X_inject [hc_dim, hc]  (down as stored,
                                                                                                         inject F32)

Quantized row slices are copied byte for byte (a Q8_0 row is self-contained); the pieces the engine reads as floats
(ssm_alpha/beta and the injections, F32 in the Qwen3.8 files) are dequantized exactly to F32 - the packer then rounds
them to BF16 under --compat-bf16, as it does Unsloth's Q8_0 hyper-connection matrices.

The MTP layer (blk.<n_layers>.*, the GGUF's last block) is left out and block_count drops by one: the engine's draft
layer comes from its own file.  The PLE table (the quant's second shard) is not copied: pass that shard to the engine
with --ple-gguf.  Output is one file (no split keys).
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import add_gguf_py  # noqa: E402

add_gguf_py()
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as Q  # noqa: E402

ARCH = "qwen4exp"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True, type=pathlib.Path, help="the quant's first shard (metadata + model)")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args()

    r = gguf.GGUFReader(a.gguf, "r")
    arch = r.fields["general.architecture"].contents()
    if arch != ARCH:
        sys.exit(f"{a.gguf}: architecture {arch}, expected {ARCH}")
    n_blocks = int(r.fields[f"{ARCH}.block_count"].contents())
    n_mtp = int(r.fields[f"{ARCH}.nextn_predict_layers"].contents()) if f"{ARCH}.nextn_predict_layers" in r.fields else 0
    n_layers = n_blocks - n_mtp
    hc = int(r.fields[f"{ARCH}.hyper_connection.count"].contents())
    print(f"{a.gguf.name}: {len(r.tensors)} tensors, {n_blocks} blocks ({n_mtp} MTP) -> {n_layers} layers", flush=True)

    tmp = a.out.with_name(a.out.name + ".part")
    w = gguf.GGUFWriter(tmp, ARCH, use_temp_file=False)

    # ---- metadata: everything but the virtual/split keys, block_count and the per-layer arrays cut to n_layers
    per_layer_arrays = {f"{ARCH}.attention.recurrent_layers", f"{ARCH}.attention.compress_ratios"}
    for f in r.fields.values():
        if f.name.startswith("GGUF.") or f.name == "general.architecture" or f.name.startswith("split."):
            continue
        vt = f.types[0]
        st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = f.contents()
        if f.name == f"{ARCH}.block_count":
            val = n_layers
        elif f.name == f"{ARCH}.nextn_predict_layers":
            val = 0
        elif f.name in per_layer_arrays:
            val = list(val)[:n_layers]
        w.add_key_value(f.name, val, vt, sub_type=st)
    w.add_key_value("strata.canonical_from", a.gguf.name, gguf.GGUFValueType.STRING)

    # ---- the tensor plan: (name, data, raw_dtype)
    plan = []
    counts = {"copied": 0, "split": 0, "dropped": 0}

    def rows(t, r0, r1):
        return t.data[r0:r1]

    def f32_rows(t, r0, r1):
        return gguf.quants.dequantize(np.ascontiguousarray(t.data[r0:r1]), t.tensor_type).astype(np.float32)

    def piece(name, t, r0, r1, as_f32):
        if as_f32 and t.tensor_type not in (Q.F32,):
            plan.append((name, f32_rows(t, r0, r1), None))
        else:
            plan.append((name, rows(t, r0, r1), t.tensor_type))

    for t in r.tensors:
        name = t.name
        m = re.match(r"blk\.(\d+)\.(.*)$", name)
        if m and int(m.group(1)) >= n_layers:
            counts["dropped"] += 1
            continue
        if name == "per_layer_token_embd.weight":
            counts["dropped"] += 1
            continue
        ne0, ne1 = (int(t.shape[0]), int(t.shape[1])) if len(t.shape) >= 2 else (int(t.shape[0]), 1)
        suffix = m.group(2) if m else ""
        pre = name[: len(name) - len(suffix)] if m else ""
        if suffix == "attn_qkv_gate.weight":
            v = int(r.fields[f"{ARCH}.ssm.inner_size"].contents())          # value dim = the gate's rows
            piece(pre + "attn_qkv.weight", t, 0, ne1 - v, False)
            piece(pre + "attn_gate.weight", t, ne1 - v, ne1, False)
            counts["split"] += 1
        elif suffix == "ssm_beta_alpha.weight":
            hv = ne1 // 2
            piece(pre + "ssm_beta.weight", t, 0, hv, True)
            piece(pre + "ssm_alpha.weight", t, hv, ne1, True)
            counts["split"] += 1
        elif suffix in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
            half = suffix.split("_down_inject")[0]
            piece(pre + half + "_down.weight", t, 0, ne1 - hc, False)
            piece(pre + half + "_inject.weight", t, ne1 - hc, ne1, True)
            counts["split"] += 1
        else:
            plan.append((name, t.data, t.tensor_type))
            counts["copied"] += 1

    for name, data, raw in plan:
        if raw is None:
            w.add_tensor_info(name, data.shape, data.dtype, data.nbytes)
        else:
            w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, raw_dtype=raw)
    print(f"plan: {len(plan)} tensors ({counts})", flush=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    t0, done = time.time(), 0
    for i, (name, data, raw) in enumerate(plan):
        w.write_tensor_data(np.ascontiguousarray(data))
        done += data.nbytes
        if i % 100 == 0:
            print(f"  {i}/{len(plan)} {done / 1e9:.1f} GB {time.time() - t0:.0f} s", flush=True)
    w.close()
    tmp.rename(a.out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
