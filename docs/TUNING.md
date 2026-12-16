# How the engine is set up for a 16 GB card

The engine is [Strata](https://github.com/Niko1221/Strata) as its project publishes it. The engine package carries
the Strata Terminal of one fixed release (`engine/UPSTREAM.json`: v0.2.32, engine 0.1.81); Strata's own installer
fetches the engine program for the PC's graphics card from that release's signed feed, prepares the model's files
and writes the run config. `engine/tools/ezllama_run.py` then decides the few things below and starts Strata's
server. This page says what it decides and what was measured.

Up to ezllama 0.1.3 the engine was ezllama's own build of an older Strata port. It is gone from this repository
(the tag `v0.1.3` has it); the first table says why.

All numbers were measured on 2026-12-16 on one PC: RTX 5080 (16 GB), Core Ultra 7 270K, 31 GB of RAM, NVMe SSD,
Linux, with a desktop using 1.5 to 1.9 GB of the card and 24.5 to 25 GiB of RAM free before each load. The target PC
(RTX 5060 Ti 16 GB, 32 GB RAM, 8-core AMD, Windows) has the same memory sizes and a slower card, so the memory
figures carry over and the speeds will be lower. Nothing here was measured on Windows.

The test: four 250 to 400 token answers to a short prompt, thinking off ("writes" is the last three; the first is
slower while the card's expert cache warms up: 137-160 tokens/s on Strata 0.1.81, 106 on ezllama's engine), then three ledgers of 34K, 34K and 75K tokens with three passwords
planted in each. The model had to return the passwords, copy three records word for word and say whether any of
the ledger looked garbled.

## Strata's release against ezllama's own engine

| Engine and layout | Writes | Reads 34K / 75K tokens | RAM left free |
| --- | ---: | ---: | ---: |
| ezllama 0.1.3's engine, 512K context, 4-bit K/V | up to 155 tokens/s | 8 s / 15 s | not noted |
| Strata 0.1.81, as the launcher sets it: 512K, INT8 K/V | 233-243 tokens/s | 5 s / 10 s | 3.4-3.8 GiB |
| Strata 0.1.81, 1M, 4-bit K/V | 238-246 tokens/s | 6 s / 12 s | 3.3 GiB |
| Strata 0.1.81, 512K, 4-bit K/V | 247-258 tokens/s | 6 s / 11 s | 6.7 GiB |
| Strata 0.1.81, 256K, INT8 K/V | 248-266 tokens/s | 5 s / 10 s | 7.3 GiB |
| Strata 0.1.81, 256K, INT8 K/V, draft layer off | 122-184 tokens/s | 5-6 s / 11 s | not noted |

Every ledger in every row came back right: 3 of 3 passwords, 3 of 3 exact copies, none called garbled (21
ledgers on Strata 0.1.81 in all). So Strata's release writes and reads about one and a half times as fast as
ezllama's own engine did. The Strata rows have the draft layer (MTP) on unless said and keep in RAM only
the experts the card does not hold (next section). The creativity setting made no difference to the speed
(temperature 0.2 to 1.0).

## What the launcher decides

**The draft layer is on.** Strata's installer leaves it to "auto", which on this PC meant off. On is what makes
the difference in the table: 233-266 against 122-184 tokens/s. The draft layer's file is Unsloth's
`mtp-Qwen4-35B-A3B-Q8_0.gguf`, which the app downloads with the model.

**On a PC with less than 48 GB of RAM, only the experts the card does not hold are kept in RAM**
(`--resident-experts`, with `STRATA_RESIDENT_HEADROOM_GIB=3`). Strata's own placement for such a PC locks all of
the experts into RAM. On this 31 GB PC that worked at 256K (249-301 tokens/s, with 2.5 GiB left free and the PC
swapping) and failed above it:

| Strata's own placement | Result on this PC |
| --- | --- |
| 256K, INT8 K/V | 249-301 tokens/s; 2.5 GiB of RAM left, 7 GB in swap |
| 512K, 4-bit K/V | loaded with 2.5 GiB left; the PC swapped and the server stopped answering |
| 1M, 4-bit K/V | 1.7 GiB short for the experts; the PC swapped and the model never became usable |
| 1M, INT8 K/V | 22-40 tokens/s; a 34K prompt took 53-58 s |

With `--resident-experts` the same PC holds 1M (first table). A PC with 48 GB or more gets Strata's own placement.

**The context and the K/V precision that fit.** The context's K/V is reserved when the model loads, not as a
conversation grows: 10.6 KB per token as INT8, 5.8 KB as 4-bit, in page-locked RAM. The launcher takes the largest
layout the free RAM holds:

1. the context that was asked for with INT8 K/V,
2. the same context with 4-bit K/V (half the RAM, slightly lower precision),
3. the next smaller context (512K, 256K, 128K, ...), again INT8 first.

It prints what it chose, and the app shows a note when the context is smaller than the setting. `--fit off` loads
the asked context whatever the RAM.

The estimate behind "fits" (`plan()` in `ezllama_run.py`): the routed experts are 18.2 GiB; the card holds what is
left of its free memory after 5.7 GiB and 2.1 GiB per 1M of context; the K/V, the experts the card does not hold,
5.3 GiB for everything else and 2.5 GiB of margin must fit in the free RAM. Against the loads above the estimate
was within 1 GiB. With 24.7 GiB free and 14.1 GiB of the card free it puts 1M at 25.4 GiB, so this PC loads 512K
unless something is closed first; with 15.3 GiB of the card free, 1M fits in 24.2 GiB.

**Where the server listens, the API key and the sampling defaults** are written into the run config after
Strata's installer made it.

One thing the launcher must not do: give the model another name in the run config. Strata finds the draft layer
by the model's name; with `"model_name": "qwen4-35b-a3b"` it loaded without it and wrote 165 instead of 240
tokens/s. The server answers requests whatever model name they carry.

## Other measurements

- **Loading:** 33-36 s with the files in the OS cache.
- **Preparing the model after the download:** 136-165 s, of which about 30 s is the engine program's download
  (556 MB on a fast line). The same step moves an ezllama 0.1.3 install to this engine: 140 s through the app,
  with the old engine's 21 GB of prepared files deleted first.
- **A picture:** asked about a 1000x720 screenshot of the app, the model named the app from its logo in 2.5 s
  (and was wrong about the colour of a button). Strata runs the image
  encoder on the CPU here, so it takes none of the card.
- **Thinking budget:** `reasoning_budget_tokens: 48` and `thinking_budget_tokens: 48` both cut the reasoning of one
  test question to about half (191 and 199 characters against 381).
- **Without a network:** the launcher's call of Strata's installer at each load takes about a second and needs no
  connection once the model is prepared.

Not measured: output quality of 4-bit K/V against INT8 beyond the ledger test, prompts above 140K tokens, a PC
with 48 GB of RAM or more, the 12 GB cards, and anything on the RTX 5060 Ti or on Windows. Strata's Windows engine
programs are the ones its project ships to its own users; what was checked here is that they are the files the
signed feed names and that they load only Windows' own libraries, the cuBLAS libraries beside them and NVIDIA's
driver (`smoke.yml`).

## The first load after an install

Preparing the model writes a 19 GB file. With ezllama's earlier engine, a model loaded seconds after the
preparation found part of the RAM still holding that file on its way to the disk, kept fewer experts in RAM and
wrote a third of its speed. The preparation flushes the file before it reports that it is done.
