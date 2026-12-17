#!/usr/bin/env bash
set -euo pipefail
cd "$HOME"
[[ -d whisper.cpp/.git ]] || git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target whisper-cli -j 2
bash models/download-ggml-model.sh tiny.en
arecord -l
