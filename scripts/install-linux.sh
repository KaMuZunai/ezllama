#!/bin/sh
# ezllama for Linux: downloads the AppImage, puts it in ~/.local/bin and adds it to the app menu.
#
#   curl -fsSL https://raw.githubusercontent.com/KaMuZunai/ezllama/main/scripts/install-linux.sh | sh
#
# Nothing is installed system-wide and nothing needs sudo.  Run it again to get the newest version (the app also
# updates itself).  To remove ezllama:  sh install-linux.sh --remove   (the model it downloaded is in
# ~/.local/share/com.ezllama.app; delete that folder to remove it too).
set -eu

REPO=https://github.com/KaMuZunai/ezllama
BIN="${XDG_BIN_HOME:-$HOME/.local/bin}"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
APP="$BIN/ezllama"
DESKTOP="$DATA/applications/ezllama.desktop"
ICON="$DATA/icons/hicolor/128x128/apps/ezllama.png"

if [ "${1:-}" = "--remove" ]; then
  rm -f "$APP" "$DESKTOP" "$ICON"
  echo "ezllama is removed. Its data (the model, about 55 GB) is in $DATA/com.ezllama.app."
  exit 0
fi

[ "$(uname -s)" = Linux ] || { echo "This installs ezllama on Linux. For Windows, see $REPO/releases/latest" >&2; exit 1; }
[ "$(uname -m)" = x86_64 ] || { echo "ezllama needs a 64-bit Intel or AMD PC (this is $(uname -m))." >&2; exit 1; }

fetch() { # fetch URL FILE
  if command -v curl > /dev/null 2>&1; then curl -fL --progress-bar -o "$2" "$1"
  elif command -v wget > /dev/null 2>&1; then wget -q --show-progress -O "$2" "$1"
  else echo "Neither curl nor wget is installed." >&2; exit 1
  fi
}

mkdir -p "$BIN" "$(dirname "$DESKTOP")" "$(dirname "$ICON")"
echo "Downloading ezllama"
fetch "$REPO/releases/latest/download/ezllama-linux-x86_64.AppImage" "$APP.part"
chmod +x "$APP.part"
mv -f "$APP.part" "$APP"
fetch "https://raw.githubusercontent.com/KaMuZunai/ezllama/main/app/src-tauri/icons/128x128.png" "$ICON" 2> /dev/null || true

cat > "$DESKTOP" <<END
[Desktop Entry]
Type=Application
Name=ezllama
Comment=Run an AI model on your own PC
Exec="$APP"
Icon=ezllama
Terminal=false
Categories=Utility;
StartupWMClass=ezllama
END
command -v update-desktop-database > /dev/null 2>&1 && update-desktop-database "$(dirname "$DESKTOP")" > /dev/null 2>&1 || true

echo
echo "ezllama is installed: open it from the app menu, or run  $APP"
case ":$PATH:" in *":$BIN:"*) ;; *) echo "($BIN is not on your PATH, so the short command 'ezllama' will not be found; the app menu works.)" ;; esac
# an AppImage needs FUSE 2 to open itself; most desktops have it
if ! ldconfig -p 2> /dev/null | grep -q "libfuse\.so\.2"; then
  echo
  echo "One thing is missing: the FUSE 2 library, which AppImages need."
  echo "  Ubuntu, Debian, Mint:   sudo apt install libfuse2      (Ubuntu 24.04 and later: libfuse2t64)"
  echo "  Fedora, Nobara:         sudo dnf install fuse-libs"
  echo "  Arch, CachyOS:          sudo pacman -S fuse2"
fi
if ! command -v nvidia-smi > /dev/null 2>&1; then
  echo
  echo "No NVIDIA driver was found (nvidia-smi). ezllama needs an NVIDIA RTX card with its driver installed."
fi
