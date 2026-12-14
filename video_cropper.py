import base64
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
import cv2
import numpy as np


def _normalize_polygons(polygons, width: int, height: int) -> list:
    """Validates and normalizes one or more polygons into int32 pixel arrays."""
    if not polygons:
        raise ValueError("At least one polygon with >= 3 points is required.")

    # Support single polygon [(x, y), ...] or list of polygons [[(x, y), ...], ...]
    first_elem = polygons[0]
    if (
        isinstance(first_elem, (list, tuple, np.ndarray))
        and len(first_elem) == 2
        and not isinstance(first_elem[0], (list, tuple, np.ndarray))
    ):
        poly_list = [polygons]
    else:
        poly_list = list(polygons)

    valid_polys = []
    for poly in poly_list:
        if len(poly) < 3:
            raise ValueError("Each polygon requires at least 3 (x, y) points.")
        pts = np.array(poly, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("Polygon points must be (x, y) coordinate pairs.")

        # Support normalized coordinates (0.0 to 1.0)
        is_normalized = (
            np.all((pts >= 0.0) & (pts <= 1.0)) and np.any(pts % 1 != 0)
        )
        if is_normalized:
            pts[:, 0] *= width
            pts[:, 1] *= height

        pts_int = np.round(pts).astype(np.int32)
        pts_int[:, 0] = np.clip(pts_int[:, 0], 0, width - 1)
        pts_int[:, 1] = np.clip(pts_int[:, 1], 0, height - 1)

        if cv2.contourArea(pts_int) < 1.0:
            raise ValueError("Polygon points are collinear or have zero area.")
        valid_polys.append(pts_int)

    return valid_polys


def _context_diffusion_fill(
    ctx_frame: np.ndarray, ctx_keep_mask: np.ndarray
) -> np.ndarray:
    """Multi-scale normalized Gaussian pyramid extrapolation from valid pixels."""
    img = ctx_frame.astype(np.float32)
    mask = (ctx_keep_mask > 0).astype(np.float32)

    valid_pixels = ctx_frame[ctx_keep_mask > 0]
    fallback_color = (
        valid_pixels.mean(axis=0).astype(np.float32)
        if len(valid_pixels) > 0
        else np.zeros(3, dtype=np.float32)
    )

    img_pyr = [img * mask[:, :, None]]
    mask_pyr = [mask]

    while min(img_pyr[-1].shape[:2]) >= 16 and len(img_pyr) < 5:
        img_pyr.append(cv2.pyrDown(img_pyr[-1]))
        mask_pyr.append(cv2.pyrDown(mask_pyr[-1]))

    coarse_m = cv2.GaussianBlur(mask_pyr[-1], (31, 31), 0)
    coarse_i = cv2.GaussianBlur(img_pyr[-1], (31, 31), 0)
    fill = np.where(
        coarse_m[:, :, None] > 1e-5,
        coarse_i / np.maximum(coarse_m[:, :, None], 1e-5),
        fallback_color[None, None, :],
    )

    for lvl in range(len(img_pyr) - 2, -1, -1):
        target_h, target_w = img_pyr[lvl].shape[:2]
        up_fill = cv2.pyrUp(fill, dstsize=(target_w, target_h))
        local_m = cv2.GaussianBlur(mask_pyr[lvl], (15, 15), 0)
        local_i = cv2.GaussianBlur(img_pyr[lvl], (15, 15), 0)
        local_fill = np.where(
            local_m[:, :, None] > 1e-5,
            local_i / np.maximum(local_m[:, :, None], 1e-5),
            up_fill,
        )
        weight = np.clip(local_m * 2.5, 0.0, 1.0)[:, :, None]
        fill = weight * local_fill + (1.0 - weight) * up_fill

    return np.clip(fill, 0, 255).astype(np.uint8)


def _inpaint_context_fill(
    ctx_frame: np.ndarray,
    ctx_fill_mask: np.ndarray,
    method: int = cv2.INPAINT_TELEA,
    inpaint_scale: float = 0.5,
    inpaint_radius: int = 5,
) -> np.ndarray:
    """Inpaints masked regions using surrounding full-frame context."""
    if np.count_nonzero(ctx_fill_mask) == 0:
        return ctx_frame.copy()

    h, w = ctx_frame.shape[:2]
    scale = float(np.clip(inpaint_scale, 0.1, 1.0))

    if scale < 1.0 and min(h, w) >= 32:
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        small_img = cv2.resize(ctx_frame, (sw, sh), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(
            ctx_fill_mask, (sw, sh), interpolation=cv2.INTER_NEAREST
        )
        # Dilate by 1px to avoid sampling compression ringing right on UI/polygon borders
        small_mask = cv2.dilate(small_mask, np.ones((3, 3), np.uint8), iterations=1)
        scaled_radius = max(2, int(round(inpaint_radius * scale)))
        inpainted_small = cv2.inpaint(small_img, small_mask, scaled_radius, method)
        return cv2.resize(inpainted_small, (w, h), interpolation=cv2.INTER_LINEAR)

    dilated_mask = cv2.dilate(ctx_fill_mask, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(ctx_frame, dilated_mask, inpaint_radius, method)


def _estimate_static_background(
    cap: cv2.VideoCapture, max_samples: int = 25
) -> np.ndarray:
    """Computes a temporal median background plate across sampled video frames."""
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    samples = []

    if total_frames > 1:
        indices = np.linspace(
            0, total_frames - 1, min(total_frames, max_samples), dtype=int
        )
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frm = cap.read()
            if ret and frm is not None:
                samples.append(frm)
    else:
        for _ in range(max_samples):
            ret, frm = cap.read()
            if not ret or frm is None:
                break
            samples.append(frm)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if not samples:
        raise RuntimeError("Could not sample frames for temporal background model.")
    return np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)


def crop_video_polygon(
    input_path: str,
    output_path: str,
    points: list,
    region_mode: str = "keep_polygon",
    fill_mode: str = "inpaint_telea",
    bg_color: tuple = (0, 0, 0),
    inpaint_scale: float = 0.5,
    feather_edge: bool = True,
) -> str:
    """
    Crops or cleans a video using arbitrary polygons and fills masked regions
    with surrounding whole-image background context to prevent detector false alarms.

    Args:
        input_path: Path to source video.
        output_path: Path where processed .mp4 video will be saved.
        points: Single polygon [(x, y), ...] or list of polygons [[(x, y), ...], ...].
        region_mode:
            - "keep_polygon": Crops tightly around polygon(s) and fills outer corners
              and gaps between polygons using surrounding background context.
            - "remove_polygon": Keeps full frame and erases inside the polygon(s)
              (e.g., removing UI overlays/watermarks) using surrounding background.
        fill_mode:
            - "inpaint_telea": Whole-frame context Fast-Marching inpainting (recommended).
            - "inpaint_ns": Whole-frame context Navier-Stokes inpainting.
            - "temporal_inpaint": Fast static-scene median background + inpainting.
            - "context_diffusion": Ultra-fast multi-scale Gaussian pyramid extrapolation.
            - "solid": Legacy solid BGR color fill.
        bg_color: BGR tuple used only when fill_mode="solid".
        inpaint_scale: Resolution scale (0.1 to 1.0) for inpainting speed/smoothness.
        feather_edge: Softens the polygon seam by ~2px to remove sharp synthetic edges.

    Returns:
        Absolute path to the saved output video.
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input video not found: {input_path}")

    valid_region_modes = {"keep_polygon", "remove_polygon"}
    if region_mode not in valid_region_modes:
        raise ValueError(f"region_mode must be one of {valid_region_modes}")

    valid_fill_modes = {
        "inpaint_telea",
        "inpaint_ns",
        "temporal_inpaint",
        "context_diffusion",
        "solid",
    }
    if fill_mode not in valid_fill_modes:
        raise ValueError(f"fill_mode must be one of {valid_fill_modes}")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or np.isnan(fps) or fps <= 0:
        fps = 30.0

    valid_polys = _normalize_polygons(points, width, height)

    # Build full-frame keep mask (255 = preserve original pixels, 0 = fill with context)
    full_keep_mask = np.zeros((height, width), dtype=np.uint8)
    if region_mode == "keep_polygon":
        cv2.fillPoly(full_keep_mask, valid_polys, 255)
        all_pts = np.vstack(valid_polys)
        x, y, w, h = cv2.boundingRect(all_pts)
    else:  # "remove_polygon" (erase UI elements in full frame)
        full_keep_mask[:] = 255
        cv2.fillPoly(full_keep_mask, valid_polys, 0)
        x, y, w, h = 0, 0, width, height

    if np.count_nonzero(full_keep_mask) == 0:
        cap.release()
        raise ValueError("Entire frame is masked out; nothing remains to keep.")

    # Enforce even dimensions for MP4 codec compatibility
    if w % 2 != 0:
        if x + w < width:
            w += 1
        elif x > 0:
            x -= 1
            w += 1
        else:
            w -= 1
    if h % 2 != 0:
        if y + h < height:
            h += 1
        elif y > 0:
            y -= 1
            h += 1
        else:
            h -= 1

    if w < 2 or h < 2:
        cap.release()
        raise ValueError("Output frame dimensions are too small to encode.")

    # Expand context window around output crop so inpainting uses whole-image surroundings
    pad = max(32, int(0.15 * max(w, h)))
    cx1 = max(0, x - pad)
    cy1 = max(0, y - pad)
    cx2 = min(width, x + w + pad)
    cy2 = min(height, y + h + pad)

    ox, oy = x - cx1, y - cy1
    ctx_keep_mask = full_keep_mask[cy1:cy2, cx1:cx2]
    ctx_fill_mask = cv2.bitwise_not(ctx_keep_mask)
    has_masked_pixels = np.count_nonzero(ctx_fill_mask) > 0

    # Precompute feathered alpha mask so object detectors see zero sharp synthetic seams
    if feather_edge and has_masked_pixels:
        soft_keep = cv2.GaussianBlur(
            ctx_keep_mask.astype(np.float32) / 255.0, (5, 5), 1.0
        )
        core_keep = (
            cv2.erode(ctx_keep_mask, np.ones((3, 3), np.uint8), iterations=1) > 0
        )
        alpha_ctx = np.where(core_keep, 1.0, soft_keep)[:, :, None]
    else:
        alpha_ctx = (ctx_keep_mask > 0).astype(np.float32)[:, :, None]

    # Precompute static background plate once if using temporal_inpaint
    static_filled_ctx = None
    if fill_mode == "temporal_inpaint" and has_masked_pixels:
        bg_plate = _estimate_static_background(cap)
        bg_ctx = bg_plate[cy1:cy2, cx1:cx2]
        static_filled_ctx = _inpaint_context_fill(
            bg_ctx, ctx_fill_mask, cv2.INPAINT_TELEA, inpaint_scale=inpaint_scale
        )

    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        cap.release()
        raise RuntimeError("Video contains no readable frames.")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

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

    frame = first_frame
    while True:
        ctx_frame = frame[cy1:cy2, cx1:cx2]

        if not has_masked_pixels:
            out_frame = ctx_frame[oy : oy + h, ox : ox + w]
        else:
            if fill_mode == "inpaint_telea":
                filled_ctx = _inpaint_context_fill(
                    ctx_frame,
                    ctx_fill_mask,
                    cv2.INPAINT_TELEA,
                    inpaint_scale=inpaint_scale,
                )
            elif fill_mode == "inpaint_ns":
                filled_ctx = _inpaint_context_fill(
                    ctx_frame,
                    ctx_fill_mask,
                    cv2.INPAINT_NS,
                    inpaint_scale=inpaint_scale,
                )
            elif fill_mode == "temporal_inpaint":
                filled_ctx = static_filled_ctx
            elif fill_mode == "context_diffusion":
                filled_ctx = _context_diffusion_fill(ctx_frame, ctx_keep_mask)
            else:  # "solid"
                filled_ctx = np.full_like(ctx_frame, bg_color, dtype=np.uint8)

            blended_ctx = (
                alpha_ctx * ctx_frame.astype(np.float32)
                + (1.0 - alpha_ctx) * filled_ctx.astype(np.float32)
            ).astype(np.uint8)
            out_frame = blended_ctx[oy : oy + h, ox : ox + w]

        writer.write(out_frame)

        ret, frame = cap.read()
        if not ret or frame is None:
            break

    cap.release()
    writer.release()
    return os.path.abspath(output_path)


def launch_interactive_cropper(input_path: str, output_path: str = "cropped_video.mp4"):
    """
    Opens a local browser-based multi-polygon editor on the first video frame.
    Supports both ROI cropping (filling outer corners/gaps with background context)
    and UI-element removal (erasing selected polygons inside the full frame).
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
<title>Context-Aware Polygon Video Cropper</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #121212; color: #f0f0f0; display: flex; flex-direction: column; align-items: center; padding: 14px; margin: 0; }}
  .toolbar {{ display: flex; gap: 8px; margin-bottom: 10px; align-items: center; flex-wrap: wrap; justify-content: center; }}
  button, select {{ padding: 7px 12px; border: none; border-radius: 6px; font-weight: 600; background: #2d2d2d; color: #fff; cursor: pointer; }}
  button:hover {{ background: #3e3e3e; }}
  button.primary {{ background: #2563eb; }}
  button.primary:hover {{ background: #1d4ed8; }}
  button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
  canvas {{ border: 2px solid #333; max-width: 92vw; max-height: 75vh; cursor: crosshair; background: #000; }}
  #status {{ font-size: 14px; color: #a3e635; margin-top: 8px; }}
</style>
</head>
<body>
  <div class="toolbar">
    <select id="regionMode" onchange="draw()">
      <option value="keep_polygon">Keep Polygon (Crop & Fill Outside)</option>
      <option value="remove_polygon">Remove UI (Erase Inside Polygon)</option>
    </select>
    <select id="fillMode">
      <option value="inpaint_telea">Context Inpaint (Telea - Best)</option>
      <option value="inpaint_ns">Context Inpaint (Navier-Stokes)</option>
      <option value="temporal_inpaint">Temporal Static BG + Inpaint (Fast)</option>
      <option value="context_diffusion">Multi-Scale Context Diffusion</option>
      <option value="solid">Solid Black</option>
    </select>
    <button onclick="newPolygon()">+ New Polygon</button>
    <button onclick="undoPoint()">Undo Point</button>
    <button onclick="clearAll()">Clear All</button>
    <button id="cropBtn" class="primary" onclick="submitCrop()">Process & Download</button>
  </div>
  <canvas id="canvas" width="{width}" height="{height}"></canvas>
  <div id="status">Click to place polygon vertices · Drag points to adjust · Use "+ New Polygon" for multiple regions.</div>

<script>
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const img = new Image();
img.src = "data:image/png;base64,{img_b64}";

let polygons = [[]];
let dragging = null; // {{ polyIdx, ptIdx }}

img.onload = () => draw();

function getCanvasCoords(e) {{
  const rect = canvas.getBoundingClientRect();
  return [
    Math.round((e.clientX - rect.left) * (canvas.width / rect.width)),
    Math.round((e.clientY - rect.top) * (canvas.height / rect.height))
  ];
}}

canvas.addEventListener("mousedown", (e) => {{
  const [x, y] = getCanvasCoords(e);
  const hitRadius = 12 * (canvas.width / canvas.getBoundingClientRect().width);
  for (let p = 0; p < polygons.length; p++) {{
    for (let i = 0; i < polygons[p].length; i++) {{
      if (Math.hypot(polygons[p][i][0] - x, polygons[p][i][1] - y) <= hitRadius) {{
        dragging = {{ polyIdx: p, ptIdx: i }};
        return;
      }}
    }}
  }}
  const activeIdx = polygons.length - 1;
  polygons[activeIdx].push([x, y]);
  dragging = {{ polyIdx: activeIdx, ptIdx: polygons[activeIdx].length - 1 }};
  draw();
}});

canvas.addEventListener("mousemove", (e) => {{
  if (!dragging) return;
  polygons[dragging.polyIdx][dragging.ptIdx] = getCanvasCoords(e);
  draw();
}});

window.addEventListener("mouseup", () => {{ dragging = null; }});

function newPolygon() {{
  if (polygons[polygons.length - 1].length >= 3) {{
    polygons.push([]);
    draw();
  }} else {{
    alert("Finish the current polygon (at least 3 points) before adding another.");
  }}
}}

function undoPoint() {{
  const curr = polygons[polygons.length - 1];
  if (curr.length > 0) curr.pop();
  else if (polygons.length > 1) polygons.pop();
  draw();
}}

function clearAll() {{ polygons = [[]]; draw(); }}

function draw() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0);
  const mode = document.getElementById("regionMode").value;
  const completePolys = polygons.filter(p => p.length >= 3);

  if (completePolys.length > 0) {{
    ctx.save();
    ctx.beginPath();
    if (mode === "keep_polygon") {{
      ctx.rect(0, 0, canvas.width, canvas.height);
    }}
    completePolys.forEach(poly => {{
      ctx.moveTo(poly[0][0], poly[0][1]);
      for (let i = 1; i < poly.length; i++) ctx.lineTo(poly[i][0], poly[i][1]);
      ctx.closePath();
    }});
    ctx.fillStyle = mode === "keep_polygon" ? "rgba(0, 0, 0, 0.55)" : "rgba(239, 68, 68, 0.45)";
    ctx.fill(mode === "keep_polygon" ? "evenodd" : "nonzero");
    ctx.restore();
  }}

  const r = Math.max(5, canvas.width / 160);
  polygons.forEach((poly, pIdx) => {{
    if (poly.length === 0) return;
    ctx.beginPath();
    ctx.moveTo(poly[0][0], poly[0][1]);
    for (let i = 1; i < poly.length; i++) ctx.lineTo(poly[i][0], poly[i][1]);
    if (poly.length >= 3) ctx.closePath();
    ctx.strokeStyle = mode === "keep_polygon" ? "#38bdf8" : "#f87171";
    ctx.lineWidth = Math.max(2, canvas.width / 400);
    ctx.stroke();

    poly.forEach(([px, py], idx) => {{
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = idx === 0 ? "#22c55e" : "#facc15";
      ctx.fill();
      ctx.strokeStyle = "#000";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }});
  }});

  statusEl.textContent = `Complete polygons: ${{completePolys.length}} · Shaded regions will be filled with surrounding background context.`;
}}

async function submitCrop() {{
  const validPolys = polygons.filter(p => p.length >= 3);
  if (validPolys.length === 0) {{
    alert("Please complete at least one polygon (3+ points).");
    return;
  }}
  const btn = document.getElementById("cropBtn");
  btn.disabled = true;
  statusEl.textContent = "Reconstructing background and processing video...";

  try {{
    const res = await fetch("/crop", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{
        points: validPolys,
        region_mode: document.getElementById("regionMode").value,
        fill_mode: document.getElementById("fillMode").value
      }})
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Processing failed");
    statusEl.textContent = "Done! Downloading video...";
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
            pass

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
                        region_mode=payload.get("region_mode", "keep_polygon"),
                        fill_mode=payload.get("fill_mode", "inpaint_telea"),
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
    print(f"Context-aware crop editor running at {url} (Press Ctrl+C to stop)")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


def run_all_tests():
    """Tests polygon cropping, UI erasure, gap filling, and edge cases."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        sample_vid = os.path.join(tmpdir, "sample.mp4")
        writer = cv2.VideoWriter(
            sample_vid, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240)
        )
        for i in range(8):
            # Create a green/teal natural background with a bright red UI box in the corner
            frame = np.full((240, 320, 3), (90, 160, 70), dtype=np.uint8)
            cv2.rectangle(frame, (220, 10), (310, 60), (0, 0, 255), -1)  # Fake UI overlay
            writer.write(frame)
        writer.release()

        # 1. Keep-polygon crop with whole-frame context inpainting (no black corners)
        out1 = os.path.join(tmpdir, "keep_inpaint.mp4")
        poly = [(60, 40), (200, 40), (140, 120), (200, 190), (60, 190)]
        crop_video_polygon(
            sample_vid, out1, poly, region_mode="keep_polygon", fill_mode="inpaint_telea"
        )
        cap1 = cv2.VideoCapture(out1)
        ret, f1 = cap1.read()
        cap1.release()
        assert ret and f1 is not None
        # Top-right corner inside the crop box (outside the concave notch) should match green bg, NOT black
        corner_pixel = f1[80, f1.shape[1] - 5]
        assert int(corner_pixel[1]) > 120 and int(corner_pixel[0]) > 50

        # 2. Multi-polygon crop: gap between two polygons filled with background correspondence
        out2 = os.path.join(tmpdir, "multi_poly_gap.mp4")
        poly_left = [(40, 40), (110, 40), (110, 180), (40, 180)]
        poly_right = [(160, 40), (210, 40), (210, 180), (160, 180)]
        crop_video_polygon(
            sample_vid,
            out2,
            [poly_left, poly_right],
            region_mode="keep_polygon",
            fill_mode="context_diffusion",
        )
        cap2 = cv2.VideoCapture(out2)
        ret, f2 = cap2.read()
        cap2.release()
        assert ret and f2 is not None
        mid_gap_pixel = f2[70, f2.shape[1] // 2]
        assert int(mid_gap_pixel[1]) > 120  # Gap filled with green background, not black

        # 3. UI removal mode: erases the red UI box in full frame using surrounding green bg
        out3 = os.path.join(tmpdir, "remove_ui.mp4")
        ui_poly = [(215, 5), (315, 5), (315, 65), (215, 65)]
        crop_video_polygon(
            sample_vid,
            out3,
            ui_poly,
            region_mode="remove_polygon",
            fill_mode="inpaint_ns",
        )
        cap3 = cv2.VideoCapture(out3)
        ret, f3 = cap3.read()
        cap3.release()
        assert ret and f3.shape[:2] == (240, 320)
        erased_ui_pixel = f3[35, 265]
        assert int(erased_ui_pixel[1]) > 120 and int(erased_ui_pixel[2]) < 110

        # 4. Temporal static background + inpainting mode
        out4 = os.path.join(tmpdir, "temporal.mp4")
        crop_video_polygon(
            sample_vid,
            out4,
            poly,
            region_mode="keep_polygon",
            fill_mode="temporal_inpaint",
        )
        cap4 = cv2.VideoCapture(out4)
        assert int(cap4.get(cv2.CAP_PROP_FRAME_COUNT)) == 8
        cap4.release()

        print("All context-fill and UI-removal test cases passed successfully.")


if __name__ == "__main__":
    run_all_tests()

    # Interactive browser mode:
    # launch_interactive_cropper("input.mp4", "clean_output.mp4")

    # Direct Python usage examples:
    # 1) Crop to polygon(s) and fill outside corners/gaps with surrounding background:
    # crop_video_polygon("input.mp4", "cropped_clean.mp4", points=[(100, 50), (450, 80), (400, 380), (90, 320)], region_mode="keep_polygon", fill_mode="inpaint_telea")

    # 2) Keep full frame and erase unwanted UI elements/watermarks inside polygons:
    # crop_video_polygon("input.mp4", "no_ui.mp4", points=[(10, 10), (220, 10), (220, 75), (10, 75)], region_mode="remove_polygon", fill_mode="inpaint_telea")
