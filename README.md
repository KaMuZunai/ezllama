# ezllama

Run Qwen4 35B on a gaming PC, from one small app. The download page is [www.ezllama.eu](https://www.ezllama.eu).

ezllama installs the model, loads it onto your graphics card, and gives you a chat window and a few settings.
Nothing you type leaves the PC.

**What it needs:** Windows 10 or 11, or Linux; an NVIDIA RTX card with 16 GB of memory (12 GB works, slower),
32 GB of RAM, about 60 GB of free space on an SSD, and a current NVIDIA driver (version 576 or newer).

## Install

1. Download **ezllama_x.y.z_x64-setup.exe** from the
   [latest release](https://github.com/KaMuZunai/ezllama/releases/latest) and run it. Windows may say it does not
   know the app, because the installer is not signed: choose **More info**, then **Run anyway**.
2. Open ezllama and press **Install**. It downloads the engine (under 1 GB) and the model (about 35 GB), checks
   them, and prepares the model, which takes a few minutes. You can pause; it carries on where it stopped.
3. Press **Load model**, then open the **Chat** tab.

Closing the window keeps ezllama running in the tray, next to the clock. Click the icon to open it again;
right-click it to unload the model or quit.

**Unload the model before you play.** A loaded model uses nearly all of the graphics card's memory.

### On Linux

```sh
curl -fsSL https://raw.githubusercontent.com/KaMuZunai/ezllama/main/scripts/install-linux.sh | sh
```

That downloads ezllama as an AppImage (one file) to `~/.local/bin/ezllama` and adds it to the app menu. Nothing is
installed system-wide and nothing needs sudo; `sh install-linux.sh --remove` takes it away again. The rest is the
same as on Windows: open ezllama, press **Install**, then **Load model**.

If you would rather do it by hand, the [latest release](https://github.com/KaMuZunai/ezllama/releases/latest) has
the same three forms: `ezllama-linux-x86_64.AppImage` (make it executable and run it),
`ezllama-linux-amd64.deb` (Ubuntu, Debian, Mint) and `ezllama-linux-x86_64.rpm` (Fedora, Nobara, openSUSE). The
AppImage updates itself from the app; a `.deb` or `.rpm` is updated by installing the newer one.

It needs a distribution from 2022 or later (glibc 2.35: Ubuntu 22.04, Debian 12, Fedora 36), NVIDIA's own driver
(`nvidia-smi` must work), and for the AppImage the FUSE 2 library, which the install script checks for.

## Settings

| | |
| --- | --- |
| **Memory** | How much of a conversation the model keeps in mind, from 16K to 1M tokens (1M is the default and the model's maximum). More memory needs more RAM. If the PC does not have enough free when the model loads, ezllama loads it with as much as fits and says so. |
| **Creativity** | The temperature. 1.0 is what the model's makers recommend. |
| **Thinking** | How long the model reasons before it answers: off, quick, thorough or maximum. |
| **More options** | Reading pictures, loading the model when ezllama opens, opening ezllama when the PC starts, Top-P and Top-K, and whether other apps must send the API key. |

## Updates

ezllama looks for a newer version when it starts and every six hours after that. When there is one, a strip under
the header says so, and **Update now** installs it: the model is unloaded, the new version is downloaded and
checked, and ezllama opens again by itself. Nothing is installed without that button. **Check for updates** under
More options looks right away.

Two things are updated this way: the app (on Windows, and the AppImage on Linux), and the engine it downloaded
at the install. The model's downloaded files stay as they are. When an update brings another engine, ezllama
prepares the model for it again when it opens; that takes a few minutes and downloads under 1 GB. To look for
updates, the app asks GitHub for two small files; it sends nothing about you or the PC.

## Using it from other apps

Any app that can talk to an "OpenAI-compatible" server can use the model. The **Model** tab shows the two things
such an app asks for, each with a Copy button:

- **Address:** `http://127.0.0.1:8080/v1`
- **API key:** made for you on the first start. **New** replaces it.

By default the server accepts any key, so the one shown works and so does anything else. Turn on **Require the API
key** under More options to accept only that key. The server listens on this PC only.

Apps that use Anthropic's API can use `http://127.0.0.1:8080` (`/v1/messages`), and the Responses API is at
`/v1/responses`. A request can limit the model's thinking with `reasoning_budget_tokens` (also read as
`thinking_budget_tokens` or `thinking_budget`).

## If something goes wrong

- **"The model didn't start"** names the reason when it knows it. Usually the graphics card or the RAM was full:
  close games and browsers and load again. **Open the log** shows the engine's own words.
- **Answers are slow.** The model loads with less memory when RAM is short, and says so under the Load button. If it
  is still slow, pick a smaller Memory setting and reload.
- **The install stopped.** Open ezllama and press **Continue**. Nothing is downloaded twice.
- Everything ezllama keeps (the model, logs, settings) is in one folder: More options, **Open folder**.
- **The first screen says the PC can't run it** and you think it can: `ezllama.exe --diagnose report.json` writes
  what the app found (graphics card, driver, RAM, free space) to that file.

**Removing it:** uninstall ezllama from Windows' list of apps and tick **Delete the application data** to remove
the model too (about 55 GB). If you chose your own folder during the install, delete that folder yourself.

## What is in this repository

| | |
| --- | --- |
| `app/` | The desktop app: a Rust backend ([Tauri](https://tauri.app)) and a React window. |
| `engine/` | What ezllama adds to the inference engine: the launcher and the prepare step (`engine/tools`), and which release of the engine a package carries (`engine/UPSTREAM.json`). |
| `scripts/` | Packaging of the engine into the zip the app downloads, the Linux install script, the update manifest. |
| `site/` | The download page at www.ezllama.eu. |
| `docs/TUNING.md` | How the engine is laid out on a 16 GB card, with the measurements. |

The engine is [Strata](https://github.com/Niko1221/Strata), as its project publishes it: its server (OpenAI,
Anthropic and Responses APIs), its installer and the engine program for the PC's graphics card. ezllama's own
build of an older Strata, which versions up to 0.1.3 ran, was about a third slower and was dropped
(`docs/TUNING.md`).

The model is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in Unsloth's
[UD-IQ4_XS quantization](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), with its MTP draft layer (faster
answers) and image encoder. The model's n-gram table stays on the SSD and is read as needed.

## Building

GitHub Actions builds everything that is published (`.github/workflows`):

- `engine.yml` makes the engine packages for Windows and Linux and attaches them to the `engine-v2` release.
  Nothing is compiled: a package is the Strata Terminal of the release named in `engine/UPSTREAM.json` (checked
  against the SHA-256 written there) plus `engine/tools`. The same job copies that release's signed feed and its
  engine programs for NVIDIA cards to the `engine-v2` release, unchanged; installs fetch them from there, and
  Strata's installer checks them against the feed's signature. A package reaches PCs that already have one when
  `engine/PACKAGE_BUILD` is raised.
- `app.yml` builds the Windows installer and the Linux AppImage, `.deb` and `.rpm`. A tag `v*` publishes them
  together with `latest.json` (`scripts/make_manifest.py`), the file installed apps read to learn of the version;
  `app/WHATSNEW.txt` is the sentence they show about it.

GitHub's machines have no graphics card, so the tests there stop short of loading the model. `app.yml` installs
and starts the app on Windows and on Linux, lets it install the engine package, and has it update itself from a
local server. `smoke.yml` runs the Windows package as far as Strata's installer, which reports the missing card,
and checks the Windows engine programs on the release against the feed. Preparing, loading the model and chatting
are tested on Linux, on an RTX 5080 with 16 GB (`docs/TUNING.md`).

To build on your own PC:

```sh
# the engine packages (downloads the Strata Terminal's archives)
python3 scripts/package_engine.py --os linux --tag engine-v2 --out out

# the app
cd app && npm install && npm run tauri dev
```

`EZLLAMA_ENGINE_DIR=/path/to/out/ezllama-engine-linux-x64` makes the app use a local engine package instead of
downloading one, `EZLLAMA_DATA_DIR` moves its data folder, and `EZLLAMA_STRATA_FEED` names another place for
Strata's feed (a release folder's address, or a folder).

## License

MIT for this repository's own code (`LICENSE`). The engine, Strata, is MIT, by Niko1221 and the Strata
contributors; its packages carry their own license files, including NVIDIA's for the CUDA runtime libraries, which
are redistributed under the CUDA EULA. The model has its own license (Apache 2.0).
