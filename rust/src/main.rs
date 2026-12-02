mod image;
mod layers;
mod weights;

use std::env;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use image::{load_pgm, preprocess_grayscale};
use layers::forward_crnn;
use weights::CrnnWeights;

const HTML_UI: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pure Rust OCR v0.5 — Alphanumeric & Math Engine</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #0f1117; color: #e6edf3; max-width: 780px; margin: 2rem auto; padding: 0 1rem; }
  h1 { font-size: 1.4rem; margin-bottom: 0.25rem; }
  p.sub { color: #8b949e; font-size: 0.9rem; margin-top: 0; }
  canvas { background: #ffffff; border: 2px solid #30363d; border-radius: 8px; touch-action: none; width: 100%; height: 180px; cursor: crosshair; display: block; }
  .controls { display: flex; flex-wrap: wrap; gap: 0.6rem; margin: 1rem 0; }
  button, label.btn { background: #238636; color: #fff; border: none; padding: 0.6rem 1.1rem; border-radius: 6px; font-weight: 600; cursor: pointer; font-size: 0.95rem; }
  button.secondary { background: #30363d; }
  input[type=file] { display: none; }
  .result-box { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 1.2rem; margin-top: 1rem; }
  .pred { font-family: 'JetBrains Mono', monospace; font-size: 1.6rem; color: #58a6ff; word-break: break-all; min-height: 2.2rem; }
  .meta { color: #8b949e; font-size: 0.85rem; margin-top: 0.4rem; }
</style>
</head>
<body>
  <h1>Pure Rust OCR v0.5 (Zero-Dependency CRNN)</h1>
  <p class="sub">Draw handwritten text or math equations below, or upload a camera photo.</p>

  <canvas id="pad" width="760" height="180"></canvas>

  <div class="controls">
    <button onclick="recognizeCanvas()">Recognize Drawing</button>
    <button class="secondary" onclick="clearCanvas()">Clear</button>
    <label class="btn" style="background:#1f6feb;">
      Upload / Camera Photo
      <input type="file" accept="image/*" capture="environment" onchange="handleImageUpload(event)">
    </label>
  </div>

  <div class="result-box">
    <div style="color:#8b949e;font-size:0.85rem;">PREDICTED SEQUENCE</div>
    <div class="pred" id="output">—</div>
    <div class="meta" id="timing">Ready</div>
  </div>

<script>
const canvas = document.getElementById('pad');
const ctx = canvas.getContext('2d');
let drawing = false;

function clearCanvas() {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  document.getElementById('output').textContent = '—';
  document.getElementById('timing').textContent = 'Canvas cleared';
}
clearCanvas();

function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  const clientX = e.touches ? e.touches[0].clientX : e.clientX;
  const clientY = e.touches ? e.touches[0].clientY : e.clientY;
  return {
    x: (clientX - rect.left) * (canvas.width / rect.width),
    y: (clientY - rect.top) * (canvas.height / rect.height)
  };
}

canvas.addEventListener('pointerdown', e => {
  drawing = true;
  const p = getPos(e);
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
});
canvas.addEventListener('pointermove', e => {
  if (!drawing) return;
  const p = getPos(e);
  ctx.lineWidth = 6;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = '#000000';
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
});
window.addEventListener('pointerup', () => { drawing = false; });

async function sendGrayscaleBuffer(grayBytes, w, h) {
  document.getElementById('timing').textContent = 'Running Rust CRNN inference...';
  const res = await fetch(`/ocr?w=${w}&h=${h}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: grayBytes
  });
  const data = await res.json();
  document.getElementById('output').textContent = data.text || '(empty)';
  document.getElementById('timing').textContent = `Inference time: ${data.ms} ms | Input: ${w}x${h}`;
}

function recognizeCanvas() {
  const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  const gray = new Uint8Array(canvas.width * canvas.height);
  for (let i = 0, j = 0; i < imgData.length; i += 4, j++) {
    gray[j] = Math.round(0.299 * imgData[i] + 0.587 * imgData[i + 1] + 0.114 * imgData[i + 2]);
  }
  sendGrayscaleBuffer(gray, canvas.width, canvas.height);
}

function handleImageUpload(ev) {
  const file = ev.target.files[0];
  if (!file) return;
  const img = new Image();
  img.onload = () => {
    const maxW = 900;
    const scale = img.width > maxW ? maxW / img.width : 1.0;
    const w = Math.round(img.width * scale);
    const h = Math.round(img.height * scale);
    const off = document.createElement('canvas');
    off.width = w;
    off.height = h;
    const octx = off.getContext('2d');
    octx.drawImage(img, 0, 0, w, h);
    const rgba = octx.getImageData(0, 0, w, h).data;
    const gray = new Uint8Array(w * h);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j++) {
      gray[j] = Math.round(0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]);
    }
    sendGrayscaleBuffer(gray, w, h);
  };
  img.src = URL.createObjectURL(file);
}
</script>
</body>
</html>
"#;

fn parse_query_dim(path: &str, key: &str) -> Option<usize> {
    let query = path.split('?').nth(1)?;
    for pair in query.split('&') {
        let mut kv = pair.split('=');
        if kv.next()? == key {
            return kv.next()?.parse().ok();
        }
    }
    None
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn handle_client(mut stream: TcpStream, weights: Arc<CrnnWeights>) {
    let mut header_buf = Vec::with_capacity(4096);
    let mut byte = [0u8; 1];

    while header_buf.len() < 16384 {
        match stream.read(&mut byte) {
            Ok(0) | Err(_) => return,
            Ok(_) => {
                header_buf.push(byte[0]);
                if header_buf.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
        }
    }

    let header_str = String::from_utf8_lossy(&header_buf);
    let first_line = header_str.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("/");

    if method == "GET" && (path == "/" || path == "/index.html") {
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            HTML_UI.len(),
            HTML_UI
        );
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    if method == "POST" && path.starts_with("/ocr") {
        let mut content_len = 0usize;
        for line in header_str.lines() {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("Content-Length") {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }

        let w = parse_query_dim(path, "w").unwrap_or(0);
        let h = parse_query_dim(path, "h").unwrap_or(0);

        if w == 0 || h == 0 || content_len != w * h || content_len > 10_000_000 {
            let err = r#"{"error":"Invalid dimensions or payload size"}"#;
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                err.len(),
                err
            );
            let _ = stream.write_all(resp.as_bytes());
            return;
        }

        let mut body = vec![0u8; content_len];
        if stream.read_exact(&mut body).is_err() {
            return;
        }

        let t0 = Instant::now();
        let tensor = preprocess_grayscale(&body, w, h);
        let text = forward_crnn(&tensor, &weights);
        let elapsed_ms = t0.elapsed().as_millis();

        let json = format!(r#"{{"text":"{}","ms":{}}}"#, json_escape(&text), elapsed_ms);
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            json.len(),
            json
        );
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    let not_found = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found";
    let _ = stream.write_all(not_found.as_bytes());
}

fn main() {
    let weights_path = env::var("WEIGHTS_PATH").unwrap_or_else(|_| "../weights/model_weights.bin".to_string());
    let t0 = Instant::now();
    let weights = CrnnWeights::load(&weights_path).unwrap_or_else(|e| {
        eprintln!("Failed to load weights from '{}': {}", weights_path, e);
        std::process::exit(1);
    });
    println!(
        "Loaded CRNN weights ({} conv layers + 2-layer BiGRU + 91-class FC) in {:.2} ms",
        weights.convs.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );

    let args: Vec<String> = env::args().collect();
    if args.len() > 1 {
        let (gray, w, h) = load_pgm(&args[1]).expect("Failed to load PGM image");
        let inf_t0 = Instant::now();
        let tensor = preprocess_grayscale(&gray, w, h);
        let text = forward_crnn(&tensor, &weights);
        println!("Image: {} ({}x{})", args[1], w, h);
        println!("Predicted: '{}' (in {} ms)", text, inf_t0.elapsed().as_millis());
        return;
    }

    let port = env::var("PORT").unwrap_or_else(|_| "8000".to_string());
    let addr = format!("0.0.0.0:{}", port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("Failed to bind {}: {}", addr, e);
        std::process::exit(1);
    });
    println!("Pure Rust OCR v0.5 server listening on http://0.0.0.0:{}", port);

    let shared_weights = Arc::new(weights);
    for stream in listener.incoming().flatten() {
        let w_clone = Arc::clone(&shared_weights);
        thread::spawn(move || handle_client(stream, w_clone));
    }
}
