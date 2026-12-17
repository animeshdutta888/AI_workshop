# AI_Workshop · Edge AI Studio

Ask a question about a USB webcam frame on a Raspberry Pi 5. The browser shows a live preview, the image sent to SmolVLM, its answer and system metrics. Each question uses a single recent frame. Try a mug, change its position, then ask the same question again. Check the answer against the captured image.

## Start from a Mac

Use 64-bit Raspberry Pi OS with SSH enabled, a connected USB webcam, internet for installation, and a Pi account with sudo access. Close previous Studio and llama-server sessions. From this folder run the following with your Pi login.

```bash
bash workshop.sh USER@raspberrypi.local
```

The launcher copies pi.sh and edge_studio.py into ~/AI_Workshop on the Pi, replacing those two files on each launch. You may get two SSH password prompts and a sudo prompt. Verify any changed SSH identity directly on the Pi before proceeding. The first run installs system packages, builds llama.cpp with KleidiAI requested and downloads SmolVLM-500M Q8_0. Allow time before presenting. Check server logs for the vision projector and backend. The build flag alone does not prove kernel use.

After Flask starts, open [Studio](http://127.0.0.1:5001). Keep the terminal open. Ctrl+C stops the session. Restart with the same command. No Jupyter installation required. Edge_AI_Studio_SSH.ipynb preserves the original standalone two-terminal walkthrough as an alternative.

## Troubleshooting

- Replace raspberrypi.local with the Pi IP if discovery fails. If laptop port 5001 is busy, prepend LOCAL_PORT=5002 to the launch command and browse port 5002.
- For a missing preview run `ls -l /dev/video*` on the Pi. Put `export CAMERA_DEVICE=/dev/video1` in ~/AI_Workshop/settings.sh if needed. Restart after changes.
- For optional English voice input, run `ssh USER@raspberrypi.local 'bash -s' < voice.sh` from this folder after initial setup. This builds whisper.cpp in ~/whisper.cpp and downloads tiny.en. Use the printed card and device numbers to set e.g. `export MIC_DEVICE=plughw:3,0` in the same settings file. Restart and speak during the five-second recording.
- If the build fails, check free space with `df -h ~` and review the first build error. The dedicated build lives under ~/.local/share/ai-workshop. The ready file records the upstream Git revision. First setup pulls upstream HEAD, so rehearse before the workshop.
- For a Pi-side launch from a checkout use `bash pi.sh`. Forward port 5000 separately. Keep the demo private and use objects or consenting participants.

## Publish a private copy

From a Git clone with GitHub CLI authenticated, run `git remote rename origin bundle` if origin points to the local bundle. Then run `gh repo create AI_Workshop --private --source=. --remote=origin --push`. Model weights and third-party source trees are downloaded separately.
