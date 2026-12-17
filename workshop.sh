#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
target=${1:?Use bash workshop.sh user@raspberrypi.local}
case "$target" in -*) exit 2;; esac
port=${LOCAL_PORT:-5001}
tar -cf - edge_studio.py pi.sh | ssh "$target" 'mkdir -p ~/AI_Workshop && cd ~/AI_Workshop && tar -xf -'
ssh -t -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -L "127.0.0.1:$port:127.0.0.1:5000" "$target" 'cd ~/AI_Workshop && bash pi.sh'
