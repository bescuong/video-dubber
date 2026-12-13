"""Multi-Layer Static Logo & Moving Watermark Detector + 3-Tier Eraser (Delogo / Telea / AI LaMa Patch ONNX).

Capabilities:
- Multi-Box Static Corner Logo Removal (user-drawn orange boxes + Temporal Persistence auto-detection).
- Dynamic Moving/Bouncing Watermark Tracker (TikTok/Douyin/Kuaishou/Bilibili/Weibo corner-jumping IDs & floating text
  tracked via RapidOCR + corner contrast scanning outside the subtitle ROI).
- 3 Eraser Tiers (all GTX 1060 3GB friendly, single-pass frame processing):
    1. 'delogo'  : Vectorized transfinite border interpolation (FFmpeg delogo algorithm — ultra fast, 0 MB VRAM).
    2. 'telea'   : OpenCV Telea inpainting + Gaussian feathered edge blending (clean detail reconstruction).
    3. 'lama_ai' : Local 512x512 patch-based AI LaMa ONNX inpainting (~198 MB lazy download from HuggingFace,
                   ~400 MB RAM, auto-caches static patches for 3-5x speedup, auto-falls back to 'telea' if offline).
"""
from __future__ import annotations

import os
import re
import threading
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from . import media

APP_DATA_DIR = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "VideoDubber"
LAMA_DIR = APP_DATA_DIR / "models" / "lama"
LAMA_ONNX_PATH = LAMA_DIR / "lama_fp32.onnx"
LAMA_ONNX_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"

WM_METHODS = [
    ("telea", "✨ Inpaint Telea — Xóa sạch & Nhanh (Khuyên dùng)"),
    ("delogo", "⚡ Delogo Mịn — Siêu tốc (Tốt cho logo trong suốt ở góc)"),
    ("lama_ai", "🧠 AI LaMa Patch (ONNX) — Tái tạo nền siêu sạch (~198MB tải 1 lần)"),
]

_WM_TEXT_PATTERNS = re.compile(
    r"(@\w+|抖音|快手|tiktok|douyin|bilibili|b站|小红书|微博|weibo|kuaishou|id[:：\s]|"
    r"微信号|公众号|vx[:：\s]|搬运|水印|watermark|subscribe|youtube\.com|douyin\.com)",
    re.IGNORECASE,
)

_LAMA_LOCK = threading.Lock()
_LAMA_SESSION = None


def is_lama_downloaded() -> bool:
    return LAMA_ONNX_PATH.is_file() and LAMA_ONNX_PATH.stat().st_size > 50_000_000


def ensure_lama_model(log: Callable[[str], None] = print, cancelled: Optional[Callable[[], bool]] = None) -> Optional[Path]:
    """Download Carve/LaMa-ONNX (`lama_fp32.onnx`, ~198 MB) lazily on first use with resume-safe temp file."""
    if is_lama_downloaded():
        return LAMA_ONNX_PATH
    LAMA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_p = LAMA_ONNX_PATH.with_suffix(".onnx.part")
    log("⬇ Lần đầu dùng AI LaMa Inpainting: đang tải mô hình lama_fp32.onnx (~198 MB)...")
    try:
        req = urllib.request.Request(
            LAMA_ONNX_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) VideoDubber/3.6"},
        )
        with urllib.request.urlopen(req, timeout=45) as resp, open(tmp_p, "wb") as f:
            total = int(resp.headers.get("Content-Length") or 0)
            got = 0
            last_pct = -10
            while True:
                if cancelled and cancelled():
                    raise InterruptedError("Đã hủy tải mô hình AI LaMa")
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total > 0:
                    pct = int(got * 100 / total)
                    if pct >= last_pct + 20:
                        last_pct = pct
                        log(f"  ⬇ Đang tải AI LaMa ONNX: {pct}% ({got / (1024 * 1024):.1f}/{total / (1024 * 1024):.0f} MB)")
        if tmp_p.stat().st_size > 50_000_000:
            tmp_p.replace(LAMA_ONNX_PATH)
            log("✔ Đã tải xong mô hình AI LaMa ONNX!")
            return LAMA_ONNX_PATH
    except InterruptedError:
        tmp_p.unlink(missing_ok=True)
        raise
    except Exception as e:
        tmp_p.unlink(missing_ok=True)
        log(f"⚠ Không tải được mô hình AI LaMa ({e}) ➜ Tự động chuyển sang Inpaint Telea.")
    return None


def _get_lama_session(use_gpu: bool = False, log: Callable[[str], None] = print, cancelled=None):
    global _LAMA_SESSION
    with _LAMA_LOCK:
        if _LAMA_SESSION is not None:
            return _LAMA_SESSION
        p = ensure_lama_model(log=log, cancelled=cancelled)
        if p is None:
            return None
        try:
            import onnxruntime as ort
            from . import gpu_accel

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = max(2, min(6, (os.cpu_count() or 4)))
            providers = gpu_accel.get_ort_gpu_providers(use_gpu=use_gpu, log=log)
            has_dml = any(
                (pr[0] if isinstance(pr, tuple) else str(pr)) == "DmlExecutionProvider"
                for pr in providers
            )
            if has_dml:
                opts.enable_mem_pattern = False
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            try:
                _LAMA_SESSION = ort.InferenceSession(str(p), sess_options=opts, providers=providers)
            except Exception:
                if providers != ["CPUExecutionProvider"]:
                    providers = ["CPUExecutionProvider"]
                    _LAMA_SESSION = ort.InferenceSession(str(p), sess_options=opts, providers=providers)
                else:
                    raise
            active_lbl = gpu_accel.provider_display_name(_LAMA_SESSION.get_providers())
            log(f"🧠 Đã nạp mô hình AI LaMa Patch Inpainting ({active_lbl}).")
            return _LAMA_SESSION
        except Exception as e:
            log(f"⚠ Không thể nạp ONNX LaMa ({e}) ➜ Chuyển sang Inpaint Telea.")
            return None


def unload_lama_session():
    global _LAMA_SESSION
    with _LAMA_LOCK:
        _LAMA_SESSION = None


# =============================================================================
# 1. STATIC CORNER LOGO AUTO-DETECTION (Temporal Edge Persistence)
# =============================================================================
def detect_static_corner_logos(
    video_path: str,
    n_samples: int = 18,
    sub_roi: Optional[tuple[float, float, float, float]] = None,
    log: Callable[[str], None] = print,
) -> list[list[float]]:
    """Detect persistent static logos/watermarks in corner zones across evenly sampled frames.

    Returns normalized [x1, y1, x2, y2] boxes (0..1).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if total_f < 6 or w < 64 or h < 64:
            return []

        idxs = np.linspace(int(total_f * 0.06), int(total_f * 0.94), min(n_samples, max(6, total_f // 4)), dtype=int)
        scale = min(1.0, 640.0 / float(max(w, h)))
        sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))

        grays = []
        edges = []
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            small = cv2.resize(frm, (sw, sh), interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(gx, gy)
            grays.append(g)
            edges.append(mag)
    finally:
        cap.release()

    if len(grays) < 5:
        return []

    stack_g = np.stack(grays, axis=0)   # (N, sh, sw)
    stack_e = np.stack(edges, axis=0)

    # Require actual video motion overall so static slide videos don't flag entire frame as logo
    global_std = float(np.median(np.std(stack_g, axis=0)))
    if global_std < 3.5:
        log("ℹ Video gần như tĩnh hoàn toàn — bỏ qua tự dò logo tĩnh để tránh nhận nhầm nền.")
        return []

    med_edge = np.median(stack_e, axis=0)
    p25_edge = np.percentile(stack_e, 25, axis=0)
    std_g = np.std(stack_g, axis=0)

    # Persistent sharp logo pixels: strong edge in >= 75% of frames AND low pixel variance
    thresh_e = max(24.0, float(np.percentile(med_edge, 94)))
    logo_mask = ((p25_edge > thresh_e) & (std_g < max(14.0, global_std * 0.55))).astype(np.uint8) * 255

    # Restrict auto-static detection strictly to outer corner & top-edge watermark bands
    corner_roi = np.zeros((sh, sw), dtype=np.uint8)
    cw, ch = int(sw * 0.34), int(sh * 0.22)
    corner_roi[0:ch, 0:cw] = 255                      # top-left
    corner_roi[0:ch, sw - cw:sw] = 255                # top-right
    corner_roi[sh - ch:sh, 0:cw] = 255                # bottom-left
    corner_roi[sh - ch:sh, sw - cw:sw] = 255          # bottom-right
    logo_mask = cv2.bitwise_and(logo_mask, corner_roi)

    # Exclude central subtitle band if provided
    if sub_roi is not None:
        sl, st, sr, sb = sub_roi
        # Only zero out the center 60% of subtitle band so corner logos at edges remain detectable
        sx1 = int(sw * max(sl, 0.22))
        sx2 = int(sw * min(sr, 0.78))
        sy1 = int(sh * st)
        sy2 = int(sh * sb)
        if sx2 > sx1 and sy2 > sy1:
            logo_mask[sy1:sy2, sx1:sx2] = 0

    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(7, sw // 45), max(5, sh // 55)))
    closed = cv2.morphologyEx(logo_mask, cv2.MORPH_CLOSE, k_close)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[list[float]] = []
    pad_x = max(4, int(sw * 0.012))
    pad_y = max(4, int(sh * 0.014))
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Filter tiny noise and overly large background chunks
        if bw < sw * 0.025 or bh < sh * 0.018:
            continue
        if (bw * bh) > (sw * sh * 0.14):
            continue
        x1 = max(0.0, (x - pad_x) / float(sw))
        y1 = max(0.0, (y - pad_y) / float(sh))
        x2 = min(1.0, (x + bw + pad_x) / float(sw))
        y2 = min(1.0, (y + bh + pad_y) / float(sh))
        boxes.append([round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)])

    boxes = _merge_overlapping_boxes(boxes, iou_thr=0.05)
    boxes = boxes[:6]
    if boxes:
        log(f"🔍 Tự dò thấy {len(boxes)} vùng Logo tĩnh ở góc video.")
    return boxes


def _merge_overlapping_boxes(boxes: list[list[float]], iou_thr: float = 0.05) -> list[list[float]]:
    if len(boxes) <= 1:
        return boxes
    merged = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            a = list(merged[i])
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                b = merged[j]
                ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
                ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
                if ix2 >= ix1 - 0.015 and iy2 >= iy1 - 0.015:
                    a = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    used[j] = True
                    changed = True
            out.append(a)
        merged = out
    return merged


# =============================================================================
# 2. DYNAMIC MOVING / BOUNCING WATERMARK TRACKER (RapidOCR + Corner Scan)
# =============================================================================
def detect_moving_watermarks(
    video_path: str,
    info: dict,
    sub_roi: Optional[tuple[float, float, float, float]] = None,
    sample_fps: float = 2.0,
    use_gpu: bool = True,
    log: Callable[[str], None] = print,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> list[dict]:
    """Track bouncing/moving watermarks (TikTok/Douyin/Kuaishou/Bilibili IDs & floating text) over time.

    Returns list of dicts: {'start': float, 'end': float, 'box': [x1, y1, x2, y2]} (normalized 0..1).
    """
    dur = float(info.get("duration") or 0.0)
    w = int(info.get("width") or 0)
    h = int(info.get("height") or 0)
    if dur <= 0.2 or w < 64 or h < 64:
        return []

    try:
        import logging
        from . import gpu_accel
        if use_gpu:
            gpu_accel.ensure_directml_ort(log=log)
        import onnxruntime as ort
        from rapidocr_onnxruntime import RapidOCR

        logging.getLogger("OrtInferSession").setLevel(logging.ERROR)
        avail = ort.get_available_providers() if use_gpu else []
        use_cuda = "CUDAExecutionProvider" in avail
        use_dml = (not use_cuda) and ("DmlExecutionProvider" in avail)
        ocr = RapidOCR(
            det_limit_type="max",
            det_limit_side_len=736,
            det_use_cuda=use_cuda,
            cls_use_cuda=use_cuda,
            rec_use_cuda=use_cuda,
            det_use_dml=use_dml,
            cls_use_dml=use_dml,
            rec_use_dml=use_dml,
        )
    except Exception as e:
        log(f"⚠ RapidOCR chưa sẵn sàng để dò watermark chạy ({e}).")
        return []

    log(f"🔎 Đang quét & bám tọa độ Watermark chạy/nhảy góc ({sample_fps:.1f} fps)...")
    step_s = 1.0 / max(0.5, float(sample_fps))
    scale = min(1.0, 720.0 / float(max(w, h)))
    sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))

    sl, st, sr, sb = sub_roi if sub_roi else (0.02, 0.72, 0.98, 0.98)

    def _in_subtitle_center(bx1, by1, bx2, by2) -> bool:
        cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        # Watermarks often jump into left/right corners of bottom area, whereas subtitles sit centered
        return (0.20 <= cx <= 0.80) and (st <= cy <= sb)

    def _in_corner_or_edge(bx1, by1, bx2, by2) -> bool:
        cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        return (cx <= 0.34 or cx >= 0.66 or cy <= 0.22 or cy >= 0.82)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    raw_tracks: list[dict] = []
    n_steps = max(1, int(dur / step_s))
    try:
        for k in range(n_steps):
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy quét watermark")
            t_sec = min(dur - 0.05, k * step_s)
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            small = cv2.resize(frm, (sw, sh), interpolation=cv2.INTER_AREA)
            res, _ = ocr(small)
            if not res:
                if progress:
                    progress(min(1.0, (k + 1) / float(n_steps)))
                continue

            frame_boxes: list[list[float]] = []
            for item in res:
                pts, txt, conf = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
                if conf < 0.45 or len(txt) < 2:
                    continue
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                bx1 = max(0.0, (min(xs) - 8) / float(sw))
                by1 = max(0.0, (min(ys) - 8) / float(sh))
                bx2 = min(1.0, (max(xs) + 8) / float(sw))
                by2 = min(1.0, (max(ys) + 8) / float(sh))
                if (bx2 - bx1) * (by2 - by1) > 0.16:
                    continue
                if _in_subtitle_center(bx1, by1, bx2, by2):
                    continue
                # Accept if text matches watermark/ID pattern OR appears as compact label in outer corner/edge
                is_wm_kw = bool(_WM_TEXT_PATTERNS.search(txt))
                is_corner_tag = _in_corner_or_edge(bx1, by1, bx2, by2) and (bx2 - bx1) <= 0.42 and (by2 - by1) <= 0.14
                if is_wm_kw or is_corner_tag:
                    # Expand slightly upward/left for TikTok/Douyin icon right beside the @ID text
                    if is_wm_kw:
                        bx1 = max(0.0, bx1 - 0.03)
                        by1 = max(0.0, by1 - 0.025)
                    frame_boxes.append([round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)])

            frame_boxes = _merge_overlapping_boxes(frame_boxes)
            for b in frame_boxes:
                # Try extending an active track at a nearby position (handles bouncing jumps smoothly!)
                matched = False
                for tr in reversed(raw_tracks[-12:]):
                    if t_sec - tr["end"] <= step_s * 1.8:
                        tb = tr["box"]
                        if (abs(tb[0] - b[0]) < 0.06 and abs(tb[1] - b[1]) < 0.06
                                and abs(tb[2] - b[2]) < 0.08 and abs(tb[3] - b[3]) < 0.08):
                            tr["end"] = round(t_sec + step_s * 0.7, 3)
                            tr["box"] = [
                                round(min(tb[0], b[0]), 4),
                                round(min(tb[1], b[1]), 4),
                                round(max(tb[2], b[2]), 4),
                                round(max(tb[3], b[3]), 4),
                            ]
                            tr["hits"] += 1
                            matched = True
                            break
                if not matched:
                    raw_tracks.append({
                        "start": round(max(0.0, t_sec - step_s * 0.5), 3),
                        "end": round(min(dur, t_sec + step_s * 0.7), 3),
                        "box": b,
                        "hits": 1,
                    })

            if progress:
                progress(min(1.0, (k + 1) / float(n_steps)))
    finally:
        cap.release()

    # Keep tracks confirmed by >= 2 hits (or at least 1 hit on very short videos < 4s) to suppress 1-frame scene text
    min_hits = 1 if dur < 4.0 else 2
    valid = [
        {"start": tr["start"], "end": tr["end"], "box": tr["box"]}
        for tr in raw_tracks
        if tr["hits"] >= min_hits
    ]
    log(f"✔ Đã bám được {len(valid)} đoạn Watermark động trên video.")
    return valid


# =============================================================================
# 3. 3-TIER ERASER ENGINE (Delogo / Telea / AI LaMa Patch ONNX)
# =============================================================================
def _erase_box_delogo(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int):
    """Vectorized transfinite boundary interpolation (FFmpeg delogo algorithm) directly in-place."""
    H, W = frame.shape[:2]
    x1 = max(1, min(W - 3, x1))
    y1 = max(1, min(H - 3, y1))
    x2 = max(x1 + 2, min(W - 2, x2))
    y2 = max(y1 + 2, min(H - 2, y2))

    bh, bw = y2 - y1, x2 - x1
    top = frame[y1 - 1, x1:x2].astype(np.float32)       # (bw, 3)
    bot = frame[y2, x1:x2].astype(np.float32)           # (bw, 3)
    left = frame[y1:y2, x1 - 1].astype(np.float32)      # (bh, 3)
    right = frame[y1:y2, x2].astype(np.float32)         # (bh, 3)

    ty = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None, None]
    tx = np.linspace(0.0, 1.0, bw, dtype=np.float32)[None, :, None]

    # Distance-weighted border interpolation (matches FFmpeg vf_delogo smoothly!)
    wy = 1.0 / (np.minimum(ty, 1.0 - ty) + 0.05)
    wx = 1.0 / (np.minimum(tx, 1.0 - tx) + 0.05)

    interp_v = top[None, :, :] * (1.0 - ty) + bot[None, :, :] * ty
    interp_h = left[:, None, :] * (1.0 - tx) + right[:, None, :] * tx
    blended = (interp_v * wy + interp_h * wx) / (wy + wx)

    # Light Gaussian smoothing inside + 2px feathered border blend
    blended_u8 = np.clip(blended, 0, 255).astype(np.uint8)
    k = max(3, (min(bw, bh) // 8) | 1)
    k = min(k, 15)
    blended_u8 = cv2.GaussianBlur(blended_u8, (k, k), 0)
    frame[y1:y2, x1:x2] = blended_u8


def _erase_boxes_telea(frame: np.ndarray, pix_boxes: list[tuple[int, int, int, int]]):
    """OpenCV Telea inpainting on padded local crop + soft Gaussian feathering (fast & clean)."""
    H, W = frame.shape[:2]
    for (x1, y1, x2, y2) in pix_boxes:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 3 or bh < 3:
            continue
        pad = max(18, min(64, int(max(bw, bh) * 0.45)))
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(W, x2 + pad), min(H, y2 + pad)

        crop = frame[cy1:cy2, cx1:cx2]
        mask = np.zeros((cy2 - cy1, cx2 - cx1), dtype=np.uint8)
        mx1, my1 = x1 - cx1, y1 - cy1
        mx2, my2 = x2 - cx1, y2 - cy1
        mask[my1:my2, mx1:mx2] = 255

        radius = max(3, min(9, int(min(bw, bh) * 0.14)))
        inpainted = cv2.inpaint(crop, mask, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)

        # Feather edge by 3px so transition to original background is seamless
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (7, 7), 0)[:, :, None]
        out_crop = (inpainted.astype(np.float32) * alpha + crop.astype(np.float32) * (1.0 - alpha))
        frame[cy1:cy2, cx1:cx2] = np.clip(out_crop, 0, 255).astype(np.uint8)


class WatermarkEraser:
    """Single-pass per-frame static + dynamic watermark eraser (Delogo / Telea / AI LaMa Patch ONNX)."""

    def __init__(
        self,
        width: int,
        height: int,
        static_boxes: list[list[float]] | None = None,
        dynamic_tracks: list[dict] | None = None,
        method: str = "telea",
        use_gpu: bool = True,
        log: Callable[[str], None] = print,
        cancelled: Optional[Callable[[], bool]] = None,
    ):
        self.W = int(width)
        self.H = int(height)
        self.method = (method or "telea").strip().lower()
        self.static_pix = [self._norm_to_pix(b) for b in (static_boxes or []) if len(b) == 4]
        self.dynamic_tracks = [
            (float(tr["start"]), float(tr["end"]), self._norm_to_pix(tr["box"]))
            for tr in (dynamic_tracks or [])
            if len(tr.get("box") or []) == 4
        ]
        self._lama_sess = None
        self._lama_in_names = ("image", "mask")
        self._patch_cache: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}

        if self.method == "lama_ai" and (self.static_pix or self.dynamic_tracks):
            self._lama_sess = _get_lama_session(use_gpu=use_gpu, log=log, cancelled=cancelled)
            if self._lama_sess is not None:
                inps = [i.name for i in self._lama_sess.get_inputs()]
                if len(inps) >= 2:
                    self._lama_in_names = (inps[0], inps[1])
            else:
                self.method = "telea"

    def _norm_to_pix(self, b: list[float]) -> tuple[int, int, int, int]:
        x1 = int(round(max(0.0, min(1.0, float(b[0]))) * self.W))
        y1 = int(round(max(0.0, min(1.0, float(b[1]))) * self.H))
        x2 = int(round(max(0.0, min(1.0, float(b[2]))) * self.W))
        y2 = int(round(max(0.0, min(1.0, float(b[3]))) * self.H))
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    def has_work(self) -> bool:
        return bool(self.static_pix or self.dynamic_tracks)

    def _erase_boxes_lama(self, frame: np.ndarray, pix_boxes: list[tuple[int, int, int, int]]):
        H, W = frame.shape[:2]
        for box in pix_boxes:
            x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])
            bw, bh = x2 - x1, y2 - y1
            if bw < 3 or bh < 3:
                continue

            # Crop a square context window >= 2.6x the logo size around the box
            side = max(128, min(min(W, H), int(max(bw, bh) * 2.8)))
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            px1 = max(0, min(W - side, cx - side // 2))
            py1 = max(0, min(H - side, cy - side // 2))
            px2 = min(W, px1 + side)
            py2 = min(H, py1 + side)

            crop = frame[py1:py2, px1:px2]
            ch, cw = crop.shape[:2]
            mx1, my1 = max(0, x1 - px1), max(0, y1 - py1)
            mx2, my2 = min(cw, x2 - px1), min(ch, y2 - py1)

            # Smart patch cache: if border pixels outside the logo barely moved (static camera), reuse last LaMa output!
            key = (px1, py1, px2, py2)
            small_ref = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
            cached = self._patch_cache.get(key)
            if cached is not None:
                prev_ref, prev_out = cached
                if float(np.mean(np.abs(small_ref.astype(np.int16) - prev_ref.astype(np.int16)))) < 2.2:
                    mask_f = np.zeros((ch, cw), dtype=np.float32)
                    mask_f[my1:my2, mx1:mx2] = 1.0
                    alpha = cv2.GaussianBlur(mask_f, (9, 9), 0)[:, :, None]
                    blended = prev_out.astype(np.float32) * alpha + crop.astype(np.float32) * (1.0 - alpha)
                    frame[py1:py2, px1:px2] = np.clip(blended, 0, 255).astype(np.uint8)
                    continue

            rgb512 = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_AREA)
            mask_u8 = np.zeros((ch, cw), dtype=np.uint8)
            mask_u8[my1:my2, mx1:mx2] = 255
            mask512 = cv2.resize(mask_u8, (512, 512), interpolation=cv2.INTER_NEAREST)
            mask512 = (mask512 > 127).astype(np.float32)

            img_in = (rgb512.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, :, :, :]
            msk_in = mask512[None, None, :, :]

            try:
                out = self._lama_sess.run(None, {self._lama_in_names[0]: img_in, self._lama_in_names[1]: msk_in})[0]
                out_arr = np.asarray(out[0], dtype=np.float32)
                if out_arr.ndim == 3 and out_arr.shape[0] == 3:
                    out_arr = out_arr.transpose(1, 2, 0)
                if float(np.max(out_arr)) <= 1.5:
                    out_arr = out_arr * 255.0
                out_bgr512 = cv2.cvtColor(np.clip(out_arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                out_patch = cv2.resize(out_bgr512, (cw, ch), interpolation=cv2.INTER_CUBIC)
                self._patch_cache[key] = (small_ref, out_patch)
                if len(self._patch_cache) > 24:
                    self._patch_cache.pop(next(iter(self._patch_cache)))

                alpha = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (9, 9), 0)[:, :, None]
                blended = out_patch.astype(np.float32) * alpha + crop.astype(np.float32) * (1.0 - alpha)
                frame[py1:py2, px1:px2] = np.clip(blended, 0, 255).astype(np.uint8)
            except Exception:
                _erase_boxes_telea(frame, [(x1, y1, x2, y2)])

    def apply(self, frame: np.ndarray, t_sec: float) -> np.ndarray:
        active = list(self.static_pix)
        for st, en, bx in self.dynamic_tracks:
            if st <= t_sec <= en:
                active.append(bx)
        if not active:
            return frame

        out = frame.copy()
        if self.method == "delogo":
            for (x1, y1, x2, y2) in active:
                _erase_box_delogo(out, x1, y1, x2, y2)
        elif self.method == "lama_ai" and self._lama_sess is not None:
            self._erase_boxes_lama(out, active)
        else:
            _erase_boxes_telea(out, active)
        return out


def preview_frame_erasure(
    frame_bgr: np.ndarray,
    boxes_norm: list[list[float]],
    method: str = "telea",
    use_gpu: bool = True,
    log: Callable[[str], None] = print,
) -> np.ndarray:
    """Erase logo boxes on a single preview BGR frame for live GUI testing."""
    if frame_bgr is None or not boxes_norm:
        return frame_bgr
    H, W = frame_bgr.shape[:2]
    eraser = WatermarkEraser(W, H, static_boxes=boxes_norm, method=method, use_gpu=use_gpu, log=log)
    return eraser.apply(frame_bgr, 0.0)
