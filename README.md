# ezllama

Run Qwen4 35B on a gaming PC, from one small Windows app.

ezllama installs the model, loads it onto your graphics card, and gives you a chat window and a handful of
settings. Nothing you type leaves the PC.

**What it needs:** Windows 10 or 11, an NVIDIA RTX card with 16 GB of memory (12 GB works, slower), 32 GB of RAM,
about 60 GB of free space on an SSD, and a current NVIDIA driver.

## Install

1. Download **ezllama_x.y.z_x64-setup.exe** from the [latest release](https://github.com/KaMuZunai/ezllama/releases/latest) and run it.
2. Open ezllama and press **Install**. It downloads the engine (under 1 GB) and the model (about 35 GB) and
   prepares the model. You can pause; it carries on where it stopped.
3. Press **Load model**, then open the **Chat** tab.

Closing the window keeps ezllama running in the tray, next to the clock. Right-click the icon to unload the model
or quit. Unload the model before you play: it uses nearly all of the graphics card's memory.

## What is in this repository

| | |
| --- | --- |
| `app/` | The desktop app (Tauri: a Rust backend and a React window). |
| `engine/` | The inference engine: a build of [Strata](https://github.com/Niko1221/Strata) for Qwen4-35B-A3B, its OpenAI-compatible server and the model tools. |
| `scripts/` | Packaging of the engine into the zip the app downloads. |
| `docs/` | How the engine is tuned for a 16 GB card, with the measurements. |

The model is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in Unsloth's
[UD-IQ4_XS quantization](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

## License

MIT for this repository's own code (`LICENSE`); the engine is MIT, by the Strata authors (`engine/LICENSE`), and
uses parts of llama.cpp / ggml (MIT). The model has its own license (Apache 2.0).
