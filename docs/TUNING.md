# How the engine is set up for a 16 GB card

The engine is [Strata](https://github.com/Niko1221/Strata), built for Qwen4-35B-A3B (`-DSTRATA_MODEL=qwen4-35b-a3b`).
It came from a server with two 32 GB cards that hold the whole model in VRAM. A gaming PC cannot do that, so
`engine/tools/ezllama_run.py` lays the model out differently. This page says what it decides and what was measured.

All numbers below were measured on 2026-12-05 on one PC: RTX 5080 (16 GB), Core Ultra 7 270K, 31 GB of RAM, NVMe SSD,
Linux, with a desktop using about 2.2 GB of the card. The target PC (RTX 5060 Ti 16 GB, 32 GB RAM, 8-core AMD,
Windows) has the same memory sizes and a slower card, so the memory figures carry over and the speeds will be lower.
Nothing here was measured on Windows.

## The model's parts and where they go

| Part | Size | Where it lives |
| --- | ---: | --- |
| Routed experts (40 layers x 256, IQ4_XS gate/up and Q4_K down) | 16.25 GiB | As many as fit in VRAM; the rest in page-locked RAM |
| Dense weights, token embedding, output head | about 1.9 GiB | VRAM |
| MTP draft layer (Q8_0) | 0.93 GiB | VRAM |
| Image encoder (mmproj F16) | 1.35 GiB | VRAM, in its own process |
| N-gram table ("engram", IQ4_NL) | 11.5 GB | Stays on the SSD; rows are read as needed (`--ple-io direct`) |
| Context K/V (10 attention layers) | 10.6 KB per token (INT8), 5.8 KB (4-bit) | Up to 65,536 tokens in VRAM; above that 65,536 cells in VRAM and all of it in page-locked RAM (`--kv-resident`) |

On a PC with less than 48 GB of RAM the engine keeps in RAM only the experts the card does not hold
(`--resident-experts`) instead of all of them.

## What a bigger context costs

The context's K/V is reserved when the model loads, not as a conversation grows. On a 32 GB PC that is the limit:

| Context | K/V | K/V in RAM | Experts in VRAM | Free RAM needed (estimate) | Writes |
| --- | --- | ---: | ---: | ---: | ---: |
| 32K, no image encoder, every expert kept in RAM | INT8, all in VRAM | 0 | 5,243 of 10,240 | 19.4 GiB used (measured) | 140 tokens/s |
| 1M, no image encoder | 4-bit, streamed | 5.6 GiB | 4,330 | about 24 GiB | 123 tokens/s |
| 1M | 4-bit, streamed | 5.6 GiB | 3,473 | about 25 GiB | 110-120 tokens/s |
| 512K | 4-bit, streamed | 2.8 GiB | not noted | about 22 GiB | 121 tokens/s |
| 1M | INT8, streamed | 10.3 GiB | 3,262 | about 30 GiB | 12-30 tokens/s on this PC: it did not fit |

"Writes" is a 250-700 token answer to a short prompt, thinking off, MTP on. The last row is what happens when the
layout does not fit: the engine keeps the hottest experts in RAM and reads the others from the model file while it
answers. The same happened to the 4-bit 1M layout when other programs left 22.6 GiB free instead of 25.8 GiB: 38-44
tokens/s.

So the launcher takes the largest layout that fits the RAM that is free when the model loads:

1. the context that was asked for with INT8 K/V,
2. the same context with 4-bit K/V (half the RAM, slightly lower precision),
3. the next smaller context (512K, 256K, 128K, 64K), again INT8 first.

It prints what it chose, and the app shows a note when the context is smaller than the setting. `--fit off` loads the
asked context whatever the RAM.

The estimate behind "fits" (`plan()` in `ezllama_run.py`): VRAM that is not expert cache is 5.05 GiB, plus the K/V
window, plus 1.45 GiB per 1M of context, plus 1.35 GiB with the image encoder. RAM beside the experts and the K/V is
5.5 GiB, and 3 GiB stays free (`STRATA_RESIDENT_HEADROOM_GIB`). Against the five loads above the estimate was within
about 1 GiB.

## Other measurements

- **Loading:** 18-28 s with the files in the OS cache.
- **Reading a long prompt:** 122,963 tokens in about 23 s (about 5,300 tokens/s), 1M context, 4-bit K/V.
- **Finding a detail in a long prompt** (`tools/needle_bench.py`): 6 of 6 at 32K and 128K, depths 10/50/90 %, 4-bit K/V.
- **A picture:** a 640x400 test image (two shapes and a line of text) described correctly in 1.1 s.
- **Preparing the model after the download:** 33 s.

Not measured: output quality of 4-bit K/V against INT8 beyond the retrieval test, contexts above 128K in practice,
and anything on the RTX 5060 Ti or on Windows. One Windows difference to watch for: when a card runs out of memory
the NVIDIA driver there can move data into shared system memory instead of refusing, which makes everything slow
rather than failing. The launcher leaves 1,000 MiB of the card free on Windows (700 MiB on Linux) for that reason.

## The first load after an install

Preparing the model writes a 20 GB file. A model loaded seconds after the preparation, with 25.1 GiB of RAM
reported free, found only 9.6 GiB left for the experts the card does not hold: it kept 6.4 of their 10.2 GiB in RAM
and wrote 36-61 tokens/s. Loaded again a few minutes later from the same 25.1 GiB, it kept all of them (10.65 GiB)
and wrote 110-135 tokens/s. The likely cause is the freshly written file still waiting in RAM to reach the disk.
The preparation now flushes its files before it reports that it is done. With that, a model loaded directly after
a fresh preparation (two runs) kept all its experts in RAM and wrote 120, 153 and 162 tokens/s on its first three
answers. The slow case was not reproduced once more without the flush, so the cause stays the likely one.

## Long prompts: the CPU's row mode is off

While a prompt is read, the CPU computes the experts the card does not hold. The engine's default way of doing
that ("row mode", `STRATA_PF_CPU_ROWS`) damages prompts from about 30,000 tokens on. The fault was first seen on
the engine's home server, where the model called a long text corrupted and missed a fact in it. On this PC the
test was a ledger of distinct records with three passwords planted in it; the model had to return the passwords,
copy three records word for word and say whether any of the ledger looked garbled.

| | passwords and copies right | ledgers called garbled |
| --- | --- | --- |
| row mode on (the engine's default), 11 ledgers of 34K-140K tokens | 11 of 11 | 9 of 11 |
| row mode off, 22 ledgers (the same 11, twice) | 22 of 22 | 0 of 22 |

So on this PC the answers asked for stayed right, and the model still saw damage in nearly every long prompt.
The launcher sets `STRATA_PF_CPU_ROWS=0` (the app sets it too, for engine packages installed before that). Reading
took the same time either way: 8-12 s for 34K-51K tokens, 30 s for 140K. The fault itself, in
`src/prefill/cpu_assist.cpp`, is not found or fixed; row mode is only switched off.

## Changes to the engine for this model file

- **Q4_K down projections.** Unsloth's UD-IQ4_XS stores every expert's down projection as Q4_K. The engine had GPU
  kernels for Q4_K only as a gate/up format and refused the file. The kernels are templates over the format, so the
  type was added to the list of down formats (`STRATA_D_FMTS` in `src/kernels/cuda/iq_kernels.cu`). The answers above
  come from that path; it has not been compared number by number with llama.cpp on this file.
- **No AVX-512 at program start.** A table in `src/kernels/cpu/kq_avx512.cpp` was built with AVX-512 instructions
  before `main()`, which stopped the program on any CPU without AVX-512. It is now built where it is used.
- **Windows.** The NUMA and CPU-assist code used POSIX calls; they have Windows branches now.
- **Thinking budget.** `reasoning_budget_tokens` is also read as `thinking_budget_tokens` or `thinking_budget`.
