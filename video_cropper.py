import base64
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
import cv2
import numpy as np


def crop_video_polygon(
    input_path: str,
    output_path: str,
    points: list,
    bg_color: tuple = (0, 0, 0),
) -> str:
    """
    Crops a video to an arbitrary polygon shape (convex or concave) using
    opencv-python-headless and saves the tightly cropped bounding-box video.

    Args:
        input_path: Path to source video.
        output_path: Path where the cropped .mp4 video will be saved.
        points: List of (x, y) vertices (pixel ints or normalized 0.0-1.0 floats).
        bg_color: BGR tuple for the area outside the polygon inside the bounding box.

    Returns:
        The absolute path of the saved cropped video.
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input video not found: {input_path}")

    if not points or len(points) < 3:
        raise ValueError("A polygon requires at least 3 (x, y) points.")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or np.isnan(fps) or fps <= 0:
        fps = 30.0

    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        cap.release()
        raise RuntimeError("Video contains no readable frames.")

    pts_array = np.array(points, dtype=np.float64)
    if pts_array.ndim != 2 or pts_array.shape[1] != 2:
        cap.release()
        raise ValueError("Points must be a sequence of (x, y) pairs.")

    # Support normalized coordinates (0.0 to 1.0) if floats are passed
    is_normalized = (
        np.all((pts_array >= 0.0) & (pts_array <= 1.0))
        and np.any(pts_array % 1 != 0)
    )
    if is_normalized:
        pts_array[:, 0] *= width
        pts_array[:, 1] *= height

    # Clamp out-of-bounds coordinates safely inside frame dimensions
    pts_int = np.round(pts_array).astype(np.int32)
    pts_int[:, 0] = np.clip(pts_int[:, 0], 0, width - 1)
    pts_int[:, 1] = np.clip(pts_int[:, 1], 0, height - 1)

    # Validate non-zero polygon area (rejects collinear points)
    if cv2.contourArea(pts_int) < 1.0:
        cap.release()
        raise ValueError("Polygon points are collinear or have zero area.")

    # Compute tight bounding rectangle around the polygon
    x, y, w, h = cv2.boundingRect(pts_int)

    # Ensure even width and height for MP4 codec compatibility
    if w % 2 != 0:
        if x + w < width:
            w += 1
        elif x > 0:
            x -= 1
            w += 1
    if h % 2 != 0:
        if y + h < height:
            h += 1
        elif y > 0:
            y -= 1
            h += 1

    if w < 2 or h < 2:
        cap.release()
        raise ValueError("Cropped bounding box is too small to encode.")

    # Precompute mask once in local cropped coordinates for fast frame processing
    shifted_pts = pts_int - np.array([x, y], dtype=np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [shifted_pts], 255)
    inv_mask = cv2.bitwise_not(mask)
    bg_patch = np.full((h, w, 3), bg_color, dtype=np.uint8)
    bg_masked = cv2.bitwise_and(bg_patch, bg_patch, mask=inv_mask)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Initialize VideoWriter with fallback codecs
    writer = None
    for codec in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        candidate = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        if candidate.isOpened():
            writer = candidate
            break
        candidate.release()

    if writer is None:
        cap.release()
        raise RuntimeError("Failed to initialize OpenCV VideoWriter.")

    # Process first frame already read, then stream remaining frames
    frame = first_frame
    while True:
        cropped = frame[y : y + h, x : x + w]
        fg_masked = cv2.bitwise_and(cropped, cropped, mask=mask)
        combined = cv2.add(fg_masked, bg_masked)
        writer.write(combined)

        ret, frame = cap.read()
        if not ret or frame is None:
            break

    cap.release()
    writer.release()
    return os.path.abspath(output_path)


def launch_interactive_cropper(input_path: str, output_path: str = "cropped_video.mp4"):
    """
    Opens a local browser-based polygon crop editor on the first video frame.
    Works seamlessly with opencv-python-headless (no cv2.imshow required).
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input video not found: {input_path}")

    cap = cv2.VideoCapture(input_path)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError("Could not read a preview frame from the video.")

    height, width = frame.shape[:2]
    _, png_buf = cv2.imencode(".png", frame)
    img_b64 = base64.b64encode(png_buf.tobytes()).decode("ascii")

    html_page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Polygon Video Cropper</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #121212; color: #f0f0f0; display: flex; flex-direction: column; align-items: center; padding: 16px; margin: 0; }}
  .toolbar {{ display: flex; gap: 10px; margin-bottom: 12px; align-items: center; flex-wrap: wrap; }}
  button {{ padding: 8px 14px; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; background: #2d2d2d; color: #fff; }}
  button:hover {{ background: #3e3e3e; }}
  button.primary {{ background: #2563eb; }}
  button.primary:hover {{ background: #1d4ed8; }}
  button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
  canvas {{ border: 2px solid #333; max-width: 92vw; max-height: 76vh; cursor: crosshair; background: #000; }}
  #status {{ font-size: 14px; color: #a3e635; margin-top: 8px; }}
</style>
</head>
<body>
  <div class="toolbar">
    <span><strong>Click</strong> to add points · <strong>Drag</strong> vertices to adjust</span>
    <button onclick="undoPoint()">Undo Point</button>
    <button onclick="clearPoints()">Clear</button>
    <label>Outside Fill:
      <select id="bgColor">
        <option value="0,0,0">Black</option>
        <option value="255,255,255">White</option>
      </select>
    </label>
    <button id="cropBtn" class="primary" onclick="submitCrop()">Crop & Download Video</button>
  </div>
  <canvas id="canvas" width="{width}" height="{height}"></canvas>
  <div id="status">Add at least 3 points to define your polygon crop area.</div>

<script>
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const img = new Image();
img.src = "data:image/png;base64,{img_b64}";

let points = [];
let draggingIdx = null;

img.onload = () => draw();

function getCanvasCoords(e) {{
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return [
    Math.round((e.clientX - rect.left) * scaleX),
    Math.round((e.clientY - rect.top) * scaleY)
  ];
}}

canvas.addEventListener("mousedown", (e) => {{
  const [x, y] = getCanvasCoords(e);
  const hitRadius = 12 * (canvas.width / canvas.getBoundingClientRect().width);
  for (let i = 0; i < points.length; i++) {{
    if (Math.hypot(points[i][0] - x, points[i][1] - y) <= hitRadius) {{
      draggingIdx = i;
      return;
    }}
  }}
  points.push([x, y]);
  draggingIdx = points.length - 1;
  draw();
}});

canvas.addEventListener("mousemove", (e) => {{
  if (draggingIdx === null) return;
  points[draggingIdx] = getCanvasCoords(e);
  draw();
}});

window.addEventListener("mouseup", () => {{ draggingIdx = null; }});

function undoPoint() {{ points.pop(); draw(); }}
function clearPoints() {{ points = []; draw(); }}

function draw() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0);

  if (points.length >= 3) {{
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, canvas.width, canvas.height);
    ctx.moveTo(points[0][0], points[0][1]);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
    ctx.closePath();
    ctx.fillStyle = "rgba(0, 0, 0, 0.55)";
    ctx.fill("evenodd");
    ctx.restore();
  }}

  if (points.length > 0) {{
    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
    if (points.length >= 3) ctx.closePath();
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = Math.max(2, canvas.width / 400);
    ctx.stroke();

    const r = Math.max(5, canvas.width / 160);
    points.forEach(([px, py], idx) => {{
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = idx === 0 ? "#22c55e" : "#facc15";
      ctx.fill();
      ctx.strokeStyle = "#000";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }});
  }}
  statusEl.textContent = `Points selected: ${{points.length}} ${{points.length < 3 ? "(need at least 3)" : "(ready to crop)"}}`;
}}

async function submitCrop() {{
  if (points.length < 3) {{
    alert("Please place at least 3 points on the video frame first.");
    return;
  }}
  const btn = document.getElementById("cropBtn");
  btn.disabled = true;
  statusEl.textContent = "Cropping video frames... please wait.";
  const bg = document.getElementById("bgColor").value.split(",").map(Number);

  try {{
    const res = await fetch("/crop", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ points, bg_color: bg }})
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Crop failed");
    statusEl.textContent = "Done! Downloading cropped video...";
    const a = document.createElement("a");
    a.href = "/download";
    a.download = "{os.path.basename(output_path)}";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }} catch (err) {{
    statusEl.textContent = "Error: " + err.message;
  }} finally {{
    btn.disabled = false;
  }}
}}
</script>
</body>
</html>"""

    saved_file = {"path": None}

    class CropRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # Keep console clean

        def do_GET(self):
            if self.path == "/":
                body = html_page.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/download" and saved_file["path"]:
                with open(saved_file["path"], "rb") as f:
                    video_bytes = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="{os.path.basename(output_path)}"',
                )
                self.send_header("Content-Length", str(len(video_bytes)))
                self.end_headers()
                self.wfile.write(video_bytes)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/crop":
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                try:
                    out = crop_video_polygon(
                        input_path=input_path,
                        output_path=output_path,
                        points=payload["points"],
                        bg_color=tuple(payload.get("bg_color", [0, 0, 0])),
                    )
                    saved_file["path"] = out
                    resp = json.dumps({"status": "ok", "output": out}).encode("utf-8")
                    self.send_response(200)
                except Exception as exc:
                    resp = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

    server = HTTPServer(("127.0.0.1", 0), CropRequestHandler)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    print(f"Interactive crop editor running at {url} (Press Ctrl+C to stop)")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


def run_all_tests():
    """Verifies all edge cases on a synthetic test video."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        sample_vid = os.path.join(tmpdir, "sample.mp4")
        writer = cv2.VideoWriter(
            sample_vid, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240)
        )
        for i in range(10):
            frame = np.full((240, 320, 3), (40 + i * 10, 120, 200), dtype=np.uint8)
            writer.write(frame)
        writer.release()

        # 1. Concave 5-point polygon + odd bounding box dimensions
        out1 = os.path.join(tmpdir, "concave.mp4")
        concave_pts = [(50, 40), (201, 40), (140, 110), (201, 181), (50, 181)]
        crop_video_polygon(sample_vid, out1, concave_pts)
        cap1 = cv2.VideoCapture(out1)
        assert int(cap1.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
        assert int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH)) % 2 == 0
        assert int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT)) % 2 == 0
        cap1.release()

        # 2. Out-of-bounds coordinates (auto-clamped)
        out2 = os.path.join(tmpdir, "clamped.mp4")
        crop_video_polygon(sample_vid, out2, [(-50, -20), (500, 10), (300, 400)])
        assert os.path.isfile(out2)

        # 3. Normalized coordinates (0.0 to 1.0)
        out3 = os.path.join(tmpdir, "normalized.mp4")
        crop_video_polygon(
            sample_vid, out3, [(0.1, 0.1), (0.9, 0.15), (0.8, 0.85), (0.2, 0.8)]
        )
        assert os.path.isfile(out3)

        # 4. Error handling: fewer than 3 points
        try:
            crop_video_polygon(sample_vid, out3, [(10, 10), (50, 50)])
            assert False, "Expected ValueError for <3 points"
        except ValueError:
            pass

        # 5. Error handling: collinear zero-area points
        try:
            crop_video_polygon(sample_vid, out3, [(10, 10), (20, 20), (30, 30)])
            assert False, "Expected ValueError for collinear points"
        except ValueError:
            pass

        print("All test cases passed successfully.")


if __name__ == "__main__":
    # Verify all edge cases first
    run_all_tests()

    # Option A: Interactive point placement in browser (uncomment with your video)
    # launch_interactive_cropper("input.mp4", "cropped_output.mp4")

    # Option B: Direct coordinate cropping without a browser
    # crop_video_polygon("input.mp4", "cropped_output.mp4", points=[(100, 50), (450, 80), (400, 380), (90, 320)])
