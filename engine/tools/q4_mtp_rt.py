"""tools/q4_mtp_rt.py - the MTP draft layer's runtime files (the layout tools/mtp_rt.py writes) from a Qwen4 GGUF's MTP
block: Unsloth's separate MTP/mtp-<model>-Q8_0.gguf or the model GGUF itself (the last block, blk.<n_layers>.*).

    python tools/q4_mtp_rt.py --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --out <dir>/mtp-rt

Writes
  experts.bin   the routed experts in the NATIVE blob layout (iq_kernels.hpp NativeExpertLayout): per expert
                [gate rows | up rows | down rows], the GGUF's own blocks (Q8_0), byte for byte.
  experts.fmt   "native <gu_type> <d_type> <n_embd> <n_ff> <n_expert>": tells the engine the blobs are native
                (without it the engine expects tools/mtp_rt.py's Q2_0 blobs).
  dense.bin / dense.txt   every other tensor under the names mtp.cpp reads (vLLM's), in the kinds it reads:
                q8_0 (as stored), bf16 (rounded from the GGUF's Q8_0/F32/BF16), f32 norms.  The GGUF's norm weights
                already carry llama.cpp's "+1" (tools/mtp_rt.py adds it to the checkpoint's raw GemmaRMSNorm weights),
                so they are copied unchanged.
Mapping (llama.cpp src/models/qwen4exp.cpp graph_mtp):
  nextn.eh_proj [2*n_embd -> n_embd] input = [enorm(embed) | hnorm(h stream)]  ->  fc_embedding = its first n_embd
      columns, fc_hidden = the last n_embd (Q8_0 blocks run along the input, so the halves are byte ranges of a row)
  nextn.enorm / hnorm -> pre_fc_norm_embedding / pre_fc_norm_hidden;  nextn.hc_head_* -> hyper_connection_mixer.*
  hc_attn_* / hc_ffn_* -> attn_hyper_connection.* / mlp_hyper_connection.* (down_inject split: down rows, inject rows)
  attn_q/k/v/output, attn_q/k_norm -> self_attn.*;  ffn_gate_inp -> mlp.gate;  *_shexp -> mlp.shared_expert.*
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as Q  # noqa: E402

ARCH = "qwen4exp"


def f32_of(t, r0=None, r1=None) -> np.ndarray:
    d = t.data if r0 is None else t.data[r0:r1]
    d = np.ascontiguousarray(d)
    if t.tensor_type == Q.F32:
        return d.astype(np.float32)
    return gguf.quants.dequantize(d, t.tensor_type).astype(np.float32)


def bf16_bytes(x: np.ndarray) -> bytes:
    if not np.isfinite(x).all():
        raise ValueError("non-finite weights")
    return gguf.quants.quantize(x.astype(np.float32), Q.BF16).tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    n_blocks = int(r.fields[f"{ARCH}.block_count"].contents())
    n_embd = int(r.fields[f"{ARCH}.embedding_length"].contents())
    hc = int(r.fields[f"{ARCH}.hyper_connection.count"].contents())
    il = n_blocks - 1
    pre = f"blk.{il}."
    T = {t.name[len(pre):]: t for t in r.tensors if t.name.startswith(pre)}
    if "nextn.eh_proj.weight" not in T:
        sys.exit(f"{a.gguf}: no MTP block (blk.{il}.nextn.*)")

    # ---- experts: native blobs
    g, u, dn = T["ffn_gate_exps.weight"], T["ffn_up_exps.weight"], T["ffn_down_exps.weight"]
    n_ff, n_expert = int(g.shape[1]), int(g.shape[2])
    assert int(g.shape[0]) == n_embd and int(dn.shape[0]) == n_ff and int(dn.shape[1]) == n_embd
    gd, ud, dd = np.asarray(g.data), np.asarray(u.data), np.asarray(dn.data)   # (expert, rows, row bytes)
    blob = gd[0].nbytes + ud[0].nbytes + dd[0].nbytes
    with open(out / "experts.bin", "wb") as f:
        for e in range(n_expert):
            f.write(gd[e].tobytes()); f.write(ud[e].tobytes()); f.write(dd[e].tobytes())
    (out / "experts.fmt").write_text(f"native {int(g.tensor_type)} {int(dn.tensor_type)} {n_embd} {n_ff} {n_expert}\n")

    # ---- dense
    items = []   # (name, kind, rows, cols, bytes)

    def q8(name, t, data=None, rows=None, cols=None):
        if t.tensor_type != Q.Q8_0:
            x = f32_of(t)
            data = gguf.quants.quantize(x, Q.Q8_0)
            rows, cols = x.shape
        elif data is None:
            data = np.ascontiguousarray(t.data)
            rows, cols = int(t.shape[1]), int(t.shape[0])
        items.append((name, "q8_0", rows, cols, data.tobytes()))

    def bf(name, x):
        x = x.reshape(x.shape[0], -1) if x.ndim > 1 else x.reshape(1, -1)
        items.append((name, "bf16", x.shape[0], x.shape[1], bf16_bytes(x)))

    def f32n(name, t):
        x = f32_of(t).reshape(-1)
        items.append((name, "f32", 1, x.size, x.astype(np.float32).tobytes()))

    eh = T["nextn.eh_proj.weight"]                       # [2 n_embd, n_embd] Q8_0, rows of 2 n_embd inputs
    assert eh.tensor_type == Q.Q8_0 and int(eh.shape[0]) == 2 * n_embd
    ehd = np.asarray(eh.data)                            # (n_embd rows, row bytes)
    half = ehd.shape[1] // 2
    q8("fc_embedding.weight", eh, np.ascontiguousarray(ehd[:, :half]), n_embd, n_embd)
    q8("fc_hidden.weight", eh, np.ascontiguousarray(ehd[:, half:]), n_embd, n_embd)
    f32n("pre_fc_norm_embedding.weight", T["nextn.enorm.weight"])
    f32n("pre_fc_norm_hidden.weight", T["nextn.hnorm.weight"])
    f32n("hyper_connection_mixer.hc_norm.weight", T["nextn.hc_head_norm.weight"])
    bf("hyper_connection_mixer.input_mix_weight_down.weight", f32_of(T["nextn.hc_head_down.weight"]))
    bf("hyper_connection_mixer.input_mix_weight_up.weight", f32_of(T["nextn.hc_head_up.weight"]))
    for gg, hf in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
        f32n(f"{hf}.hc_norm.weight", T[f"{gg}_norm.weight"])
        bf(f"{hf}.input_mix_weight_up.weight", f32_of(T[f"{gg}_up.weight"]))
        if f"{gg}_down_inject.weight" in T:
            t = T[f"{gg}_down_inject.weight"]
            rows = int(t.shape[1])
            bf(f"{hf}.input_mix_weight_down.weight", f32_of(t, 0, rows - hc))
            bf(f"{hf}.block_inject_weight.weight", f32_of(t, rows - hc, rows))
        else:
            bf(f"{hf}.input_mix_weight_down.weight", f32_of(T[f"{gg}_down.weight"]))
            bf(f"{hf}.block_inject_weight.weight", f32_of(T[f"{gg}_inject.weight"]))
    bf("mlp.gate.weight", f32_of(T["ffn_gate_inp.weight"]))
    bf("mlp.shared_expert_gate.weight", f32_of(T["ffn_gate_inp_shexp.weight"]).reshape(1, -1))
    q8("mlp.shared_expert.gate_proj.weight", T["ffn_gate_shexp.weight"])
    q8("mlp.shared_expert.up_proj.weight", T["ffn_up_shexp.weight"])
    q8("mlp.shared_expert.down_proj.weight", T["ffn_down_shexp.weight"])
    q8("self_attn.q_proj.weight", T["attn_q.weight"])
    q8("self_attn.k_proj.weight", T["attn_k.weight"])
    q8("self_attn.v_proj.weight", T["attn_v.weight"])
    q8("self_attn.o_proj.weight", T["attn_output.weight"])
    f32n("self_attn.q_norm.weight", T["attn_q_norm.weight"])
    f32n("self_attn.k_norm.weight", T["attn_k_norm.weight"])

    lines, off = [], 0
    with open(out / "dense.bin", "wb") as f:
        for name, kind, rows, cols, raw in items:
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"experts.bin {n_expert} x {blob} B (native {g.tensor_type.name}/{dn.tensor_type.name}), "
          f"dense.bin {off} B, {len(lines)} tensors -> {out}")
    for name in ("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "self_attn.q_norm.weight",
                 "attn_hyper_connection.hc_norm.weight"):
        raw = next(x for x in items if x[0] == name)[4]
        v = np.frombuffer(raw, dtype=np.float32)
        print(f"  {name}: mean {v.mean():.4f} min {v.min():.4f} max {v.max():.4f}")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
