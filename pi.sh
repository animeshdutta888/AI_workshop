#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -m) == aarch64 ]] || { echo "Use 64-bit Raspberry Pi OS"; exit 1; }
base="$HOME/.local/share/ai-workshop"
src="$base/llama.cpp"
bin="$src/build/bin/llama-server"
if [[ ! -x "$bin" || ! -f "$base/ready" ]]; then
  sudo apt-get update
  sudo apt-get install -y git cmake build-essential libcurl4-openssl-dev libssl-dev ca-certificates curl python3-opencv python3-flask python3-requests python3-psutil alsa-utils
  mkdir -p "$base"
  [[ -d "$src/.git" ]] || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$src"
  cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CPU_KLEIDIAI=ON
  cmake --build "$src/build" --target llama-server -j 2
  git -C "$src" rev-parse HEAD > "$base/ready"
fi
if [[ -f settings.sh ]]; then source ./settings.sh; fi
# Set VISION_HOST=127.0.0.1 in settings.sh for SSH-only access.
export VISION_HOST="${VISION_HOST:-0.0.0.0}"
/usr/bin/python3 - <<'PY'
import os, socket
for port in (5000,8080):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        try: s.bind((os.environ['VISION_HOST'] if port == 5000 else '127.0.0.1',port))
        except OSError: raise SystemExit(f"Pi port {port} busy. Stop the previous session first.")
PY
setup_voice() (
  local root="$HOME/whisper.cpp"
  local cli="$root/build/bin/whisper-cli"
  local model="$root/models/ggml-tiny.en.bin"
  if [[ ! -x "$cli" ]]; then
    echo "Building Whisper CLI..."
    if [[ ! -d "$root/.git" ]]; then
      git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git "$root" || return 1
    fi
    cmake -S "$root" -B "$root/build" -DCMAKE_BUILD_TYPE=Release || return 1
    cmake --build "$root/build" --target whisper-cli -j 2 || return 1
  fi
  if [[ ! -s "$model" ]]; then
    echo "Downloading Whisper tiny.en..."
    cd "$root" || return 1
    local tmp
    tmp=$(mktemp -d "$root/models/.download.XXXXXX") || return 1
    trap 'rm -rf -- "$tmp"' EXIT
    bash models/download-ggml-model.sh tiny.en "$tmp" || return 1
    [[ -s "$tmp/ggml-tiny.en.bin" ]] || return 1
    mv "$tmp/ggml-tiny.en.bin" "$model" || return 1
  fi
  [[ -x "$cli" && -s "$model" ]] && command -v arecord >/dev/null
)
if [[ "${SETUP_VOICE:-1}" == 1 ]]; then
  if setup_voice; then
    echo "Whisper installed. Available capture devices:"
    arecord -l || echo "Check your USB mic or use typed questions."
  else
    echo "Voice setup failed. Continuing with typed questions." >&2
  fi
fi

"$bin" -hf ggml-org/SmolVLM-500M-Instruct-GGUF:Q8_0 --host 127.0.0.1 --port 8080 -t 4 -c 4096 -np 1 &
pid=$!
cleanup() { kill "$pid" 2>/dev/null || true; wait "$pid" || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
until curl -fs --max-time 3 http://127.0.0.1:8080/health >/dev/null; do
  kill -0 "$pid" 2>/dev/null || { echo "Model server exited. Check logs above."; exit 1; }
  sleep 2
done
echo "Model ready. Open the forwarded port on your laptop (default http://127.0.0.1:5001)."
if [[ "$VISION_HOST" == 0.0.0.0 ]]; then
  echo "Studio is accessible without authentication on this network."
  for addr in $(hostname -I); do
    [[ "$addr" == *:* ]] || echo "LAN: http://$addr:5000"
  done
fi
/usr/bin/python3 edge_studio.py
