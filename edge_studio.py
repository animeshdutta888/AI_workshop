#!/usr/bin/env python3
"""Local Raspberry Pi vision workshop: one camera, one inference at a time."""
import subprocess
import tempfile
from pathlib import Path
import base64
import os
import threading
import time
import cv2
import psutil
import requests
from flask import Flask, Response, jsonify, request

app = Flask(__name__)
MODEL_URL = 'http://127.0.0.1:8080'
MIC = os.getenv('MIC_DEVICE', 'plughw:CARD=Device,DEV=0')
WHISPER = Path.home() / 'whisper.cpp'
RECORD_SECONDS = 5
DEVICE = os.getenv('CAMERA_DEVICE', '/dev/video0')
HOST = os.getenv('VISION_HOST', '127.0.0.1')
PORT = 5000
lock = threading.Lock()
inference_lock = threading.Lock()
stop = threading.Event()
latest = None


def capture():
    """Only this thread owns the camera; reuse JPEGs for preview and inference."""
    global latest
    camera = cv2.VideoCapture(DEVICE, cv2.CAP_V4L2)
    if not camera.isOpened():
        print(f'Cannot open {DEVICE}; check v4l2-ctl --list-devices', flush=True)
        return
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, 15)
    try:
        while not stop.is_set():
            ok, frame = camera.read()
            if ok:
                ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    with lock:
                        latest = (jpg.tobytes(), time.monotonic())
            stop.wait(0.08)
    finally:
        camera.release()


def snapshot():
    with lock:
        if latest and time.monotonic() - latest[1] < 5:
            return latest[0]
    return None


@app.get('/video')
def video():
    def frames():
        while not stop.is_set():
            jpg = snapshot()
            if jpg:
                yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n'
            stop.wait(0.12)
    return Response(frames(), mimetype='multipart/x-mixed-replace; boundary=frame', headers={'Cache-Control': 'no-store'})


@app.get('/stats')
def stats():
    try:
        with open('/sys/class/thermal/thermal_zone0/temp') as f:
            temp = round(int(f.read()) / 1000, 1)
    except (OSError, ValueError):
        temp = None
    ram = psutil.virtual_memory()
    try:
        model_ready = requests.get(MODEL_URL + '/health', timeout=0.8).ok
    except requests.RequestException:
        model_ready = False
    return jsonify(cpu=psutil.cpu_percent(), ram=ram.percent, temp=temp,
                   camera=snapshot() is not None, model=model_ready)


@app.post('/ask')
@app.post('/voice')
def ask():
    data = request.get_json(silent=True) or {}
    question = str(data.get('question') or 'What do you see?').strip()[:1000]
    if not inference_lock.acquire(blocking=False):
        return jsonify(error='Inference already running. Try again shortly.'), 409
    try:
        voice_metrics = {}
        if request.path == '/voice':
            with tempfile.TemporaryDirectory() as directory:
                wav = Path(directory) / 'voice.wav'
                out = Path(directory) / 'transcript'
                started = time.perf_counter()
                print('Recording: speak now (5 seconds)', flush=True)
                subprocess.run(['arecord', '-D', MIC, '-f', 'S16_LE', '-r', '16000', '-c', '1', '-d', str(RECORD_SECONDS), str(wav)], check=True, capture_output=True, timeout=15)
                voice_metrics['recording'] = round(time.perf_counter()-started, 2)
                started = time.perf_counter()
                subprocess.run([str(WHISPER/'build/bin/whisper-cli'), '-m', str(WHISPER/'models/ggml-tiny.en.bin'), '-f', str(wav), '-t', '4', '-l', 'en', '-nt', '-otxt', '-of', str(out)], check=True, capture_output=True, timeout=120)
                question = out.with_suffix('.txt').read_text().strip()[:1000]
                voice_metrics['transcription'] = round(time.perf_counter()-started, 2)
                if not question:
                    return jsonify(error='No speech detected; try again or type.'), 400
        jpg = snapshot()
        if jpg is None:
            return jsonify(error='No fresh camera frame. Check camera connection.'), 503
        uri = 'data:image/jpeg;base64,' + base64.b64encode(jpg).decode('ascii')
        start = time.perf_counter()
        response = requests.post(MODEL_URL + '/v1/chat/completions', json={
            'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': uri}},
                {'type': 'text', 'text': question + '\nAnswer using only visible evidence. Be concise.'}
            ]}], 'max_tokens': 128, 'temperature': 0.2, 'stream': False
        }, timeout=180)
        response.raise_for_status()
        result = response.json()
        answer = result['choices'][0]['message']['content']
        elapsed = round(time.perf_counter() - start, 2)
        usage = result.get('usage') or {}
        timings = result.get('timings') or {}
        print(f'\nYou: {question}\nAI: {answer}\nRequest latency: {elapsed}s', flush=True)
        return jsonify(answer=answer, question=question, **voice_metrics, latency=elapsed, snapshot=uri,
                       tokens=usage.get('completion_tokens'),
                       tps=timings.get('predicted_per_second'))
    except subprocess.CalledProcessError as exc:
        return jsonify(error='Audio/transcription failed: ' + (exc.stderr or b'').decode(errors='replace')[-500:]), 502
    except (requests.RequestException, ValueError, KeyError, IndexError, OSError, subprocess.TimeoutExpired) as exc:
        print(f'Inference error: {exc}', flush=True)
        return jsonify(error=f'Inference failed: {exc}'), 502
    finally:
        inference_lock.release()


@app.get('/')
def home():
    return PAGE


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Edge AI Studio</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101419;color:#e6edf3;font:15px system-ui,sans-serif}main{max-width:1200px;margin:auto;padding:28px}header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}h1{font-size:30px;margin:0}h2{font-size:16px;margin:0 0 12px}.muted{color:#9ca9b7}.tag{border:1px solid #405362;border-radius:20px;padding:7px 12px;color:#b4d6c7}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}.tile,.panel{background:#191f26;border:1px solid #303943;border-radius:12px;padding:16px}.value{font-size:23px;font-weight:650;margin-top:8px}.layout{display:grid;grid-template-columns:1.2fr 1fr;gap:16px}.feed{width:100%;aspect-ratio:4/3;object-fit:contain;background:#080b0e;border-radius:8px}.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}input{flex:1;min-width:130px;background:#101419;color:inherit;border:1px solid #475569;border-radius:8px;padding:12px;font:inherit}button{background:#9ae6b4;color:#11251b;border:0;border-radius:8px;padding:12px;font:inherit;font-weight:650;cursor:pointer}button:disabled{opacity:.5;cursor:wait}.chip{background:#242e37;color:#d5e0e8;font-size:13px;padding:8px 10px}.answer{min-height:95px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.6;margin:16px 0}.snapshot{width:160px;max-width:100%;border-radius:6px}#history{max-height:220px;overflow:auto}.entry{border-top:1px solid #303943;padding:10px 0;white-space:pre-wrap;overflow-wrap:anywhere}footer{margin-top:22px;font-size:12px}@media(max-width:760px){main{padding:16px}.layout{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}}
</style></head><body><main>
<header><div><h1>Edge AI Studio</h1><div class="muted">Raspberry Pi 5 / USB camera / Local inference</div></div><span class="tag" id="status">Checking services...</span></header>
<section class="stats"><div class="tile"><div class="muted">CPU</div><div class="value" id="cpu">—</div></div><div class="tile"><div class="muted">RAM used</div><div class="value" id="ram">—</div></div><div class="tile"><div class="muted">Temperature</div><div class="value" id="temp">—</div></div><div class="tile"><div class="muted">Request latency</div><div class="value" id="latency">—</div></div></section>
<div class="layout"><section class="panel"><h2>Live camera</h2><img class="feed" src="/video" alt="Live USB camera stream"><p class="muted">Preview continues during inference. Each question uses one current frame.</p></section>
<section class="panel"><h2>Ask about the scene</h2><form class="row" id="form"><input id="question" placeholder="What do you see?" maxlength="1000" aria-label="Question"><button id="ask">Ask AI</button><button type="button" id="speak" style="background:#93c5fd">Speak &amp; Ask</button></form><p class="muted" id="voice">Pi USB microphone · five-second recording</p><div class="row" style="margin-top:12px"><button class="chip" data-q="Describe the scene.">Describe scene</button><button class="chip" data-q="What objects can you see?">Objects</button><button class="chip" data-q="How many people are visible?">Count people</button><button class="chip" data-q="What is the dominant color?">Colors</button></div><div class="answer" id="answer" role="status">Ask a question to start.</div><p class="muted" id="metrics"></p><div id="evidence" hidden><h2>Frame analysed</h2><img id="snapshot" class="snapshot" alt="Frame used for inference"></div></section></div>
<section class="panel" style="margin-top:16px"><h2>Session history</h2><div id="history" class="muted">No questions yet.</div></section><footer class="muted">Local workshop demo · No frames stored to disk by this app · AI descriptions may be inaccurate</footer></main>
<script>
const $=id=>document.getElementById(id);let busy=false, first=true;
async function stats(){try{const r=await fetch('/stats',{cache:'no-store'});const s=await r.json();$('cpu').textContent=s.cpu+'%';$('ram').textContent=s.ram+'%';$('temp').textContent=s.temp===null?'N/A':s.temp+'°C';$('status').textContent=(s.camera?'Camera ready':'Camera unavailable')+' / '+(s.model?'Model ready':'Model unavailable');}catch(e){$('status').textContent='Disconnected';}finally{setTimeout(stats,2000);}}stats();
async function ask(q,voice=false){if(busy)return;busy=true;const start=performance.now();$('speak').disabled=true;$('voice').textContent=voice?'Speak now — recording for five seconds, then transcribing…':'Typed question';$('ask').disabled=true;$('answer').textContent='Analysing the current camera frame…';$('metrics').textContent='';$('latency').textContent='—';$('evidence').hidden=true;try{const r=await fetch(voice?'/voice':'/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});const d=await r.json();if(!r.ok)throw Error(d.error||'Request failed');q=d.question; $('question').value=q; if(voice)$('voice').textContent='Heard: '+q+' · Record '+d.recording+' s · ASR '+d.transcription+' s · Total '+((performance.now()-start)/1000).toFixed(2)+' s'; $('answer').textContent=d.answer;$('latency').textContent=d.latency+' s';$('metrics').textContent=(d.tokens==null?'':d.tokens+' output tokens')+(d.tps==null?'':' · '+Number(d.tps).toFixed(1)+' decode tokens/s');$('snapshot').src=d.snapshot;$('evidence').hidden=false;const entry=document.createElement('div');entry.className='entry';entry.textContent=q+'\n'+d.answer+' ('+d.latency+' s)';if(first){$('history').textContent='';first=false;}$('history').prepend(entry);while($('history').children.length>20)$('history').lastChild.remove();}catch(e){$('answer').textContent=e.message;}finally{busy=false;$('ask').disabled=false;$('speak').disabled=false;}}
$('speak').addEventListener('click',()=>ask('',true));
$('form').addEventListener('submit',e=>{e.preventDefault();ask($('question').value.trim()||'What do you see?');});document.querySelectorAll('[data-q]').forEach(b=>b.addEventListener('click',()=>{$('question').value=b.dataset.q;ask(b.dataset.q);}));
</script></body></html>'''

if __name__ == '__main__':
    print(f'Edge AI Studio | http://{HOST}:{PORT} | mic: {MIC}', flush=True)
    worker = threading.Thread(target=capture, daemon=True)
    worker.start()
    try:
        app.run(host=HOST, port=PORT, threaded=True, use_reloader=False)
    finally:
        stop.set()
        worker.join(timeout=2)
