**Download `ezllama_VERSION_x64-setup.exe` below and run it.**

Windows may say it does not know the app, because the installer is not signed: choose **More info**, then
**Run anyway**. Then open ezllama and press **Install**. It downloads the engine and the Qwen4 35B model (about
35 GB), sets them up, and from there the model loads with one button.

It needs Windows 10 or 11, an NVIDIA RTX card with 16 GB of memory, 32 GB of RAM, 60 GB of free space on an SSD
and a current NVIDIA driver. The [README](https://github.com/KaMuZunai/ezllama#readme) has the rest.


**Linux:** `curl -fsSL https://raw.githubusercontent.com/KaMuZunai/ezllama/main/scripts/install-linux.sh | sh`
puts the AppImage in `~/.local/bin` and in the app menu. The `.AppImage`, `.deb` and `.rpm` below are the same
app for installing by hand.
