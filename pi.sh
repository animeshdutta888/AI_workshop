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
/usr/bin/python3 - <<'PY'
import socket
for port in (5000,8080):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        try: s.bind(('127.0.0.1',port))
        except OSError: raise SystemExit(f"Pi port {port} busy. Stop the previous session first.")
PY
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
VISION_HOST=127.0.0.1 /usr/bin/python3 edge_studio.py
