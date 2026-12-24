"""Studio Video Re-up Engine (Aspect Ratio Framing, Blurred Backdrop, PiP, Logo Watermark & Post Copy).

Implements and upgrades K-Media Downloader's Re-up pipeline:
- Aspect Ratios: `original` | `9:16` (Shorts/Reels/TikTok) | `1:1` | `4:5` | `16:9`
- Frame Layouts: `blur_pad` (Video centered over Gaussian-blurred backdrop) | `crop_fill` (Zoom fill) | `pip` (Picture-in-Picture with crisp white border over blurred backdrop)
- Custom Logo Watermark: Top-Left, Top-Right, Bottom-Left, Bottom-Right with scale & opacity
- Anti-Duplicate Re-up Registry: remembers already re-upped files/IDs so batch jobs never double-reup!
- Auto `.post.txt` generator (Title, Summary, Description & Hashtags ready to paste/upload).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from . import media

APP_DATA_DIR = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "VideoDubber"
REUP_REGISTRY_FILE = APP_DATA_DIR / "reup_history.json"

ASPECT_PRESETS = [
    ("original", "📐 Giữ nguyên tỉ lệ gốc của video"),
    ("9:16", "📱 9:16 — TikTok / YouTube Shorts / Reels (1080x1920)"),
    ("1:1", "🟦 1:1 — Khung vuông Facebook / Instagram (1080x1080)"),
    ("4:5", "🖼 4:5 — Bảng tin dọc Facebook / IG Feed (1080x1350)"),
    ("16:9", "🖥 16:9 — Màn hình ngang YouTube chuẩn (1920x1080)"),
]

LAYOUT_PRESETS = [
    ("blur_pad", "✨ Đặt trên nền mờ chuyển động của chính video (Đề xuất)"),
    ("crop_fill", "🔍 Phóng đầy toàn bộ khung hình (Zoom Fill)"),
    ("pip", "🪟 Hình trong hình (PiP) có viền trắng nổi bật trên nền mờ"),
]

LOGO_POSITIONS = [
    ("top_right", "↗ Góc trên bên phải"),
    ("top_left", "↖ Góc trên bên trái"),
    ("bottom_right", "↘ Góc dưới bên phải"),
    ("bottom_left", "↙ Góc dưới bên trái"),
]


def compute_target_canvas(src_w: int, src_h: int, aspect_code: str) -> Tuple[int, int]:
    """Compute even-pixel `(out_w, out_h)` canvas dimensions for target aspect ratio."""
    if aspect_code == "9:16":
        return (1080, 1920) if max(src_w, src_h) <= 2160 else (1440, 2560)
    if aspect_code == "1:1":
        return (1080, 1080)
    if aspect_code == "4:5":
        return (1080, 1350)
    if aspect_code == "16:9":
        return (1920, 1080)
    # original
    return (src_w - (src_w % 2), src_h - (src_h % 2))


def is_already_reupped(video_path_or_id: str) -> Optional[dict]:
    """Check if a video (by path stem or platform ID) already has a recorded `_reup` output."""
    p = Path(video_path_or_id)
    if p.stem.lower().endswith("_reup") or ".vi_reup" in p.name.lower():
        return {"reason": "is_reup_file", "reup_path": str(p)}
    if not REUP_REGISTRY_FILE.is_file():
        return None
    try:
        reg = json.loads(REUP_REGISTRY_FILE.read_text(encoding="utf-8"))
        key1 = str(p.resolve()).lower() if p.exists() else video_path_or_id.lower()
        return reg.get(key1)
    except Exception:
        return None


def record_reup_done(src_key: str, reup_path: str):
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    reg = {}
    if REUP_REGISTRY_FILE.is_file():
        try:
            reg = json.loads(REUP_REGISTRY_FILE.read_text(encoding="utf-8"))
        except Exception:
            reg = {}
    import time
    p = Path(src_key)
    k = str(p.resolve()).lower() if p.exists() else src_key.lower()
    reg[k] = {"reup_path": str(reup_path), "created_at": int(time.time())}
    REUP_REGISTRY_FILE.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        from . import channel_tracker
        channel_tracker.record_action_for_source(str(src_key), "clipped", output_path=str(reup_path))
    except Exception:
        pass


def build_reup_filter_complex(
    src_w: int,
    src_h: int,
    aspect_code: str = "9:16",
    layout_code: str = "blur_pad",
    blur_sigma: int = 28,
    has_logo_input: bool = False,
    logo_input_idx: int = 1,
    logo_pos: str = "top_right",
    logo_scale_pct: int = 14,
    logo_opacity: float = 0.90,
    ass_sub_filename: str = "",
) -> Tuple[str, str, int, int]:
    """Build FFmpeg `-filter_complex` string returning `(filter_complex, out_v_label, out_w, out_h)`.

    Input `[0:v]` is the source video stream. If `has_logo_input` is True, `[<logo_input_idx>:v]` is the logo image.
    """
    out_w, out_h = compute_target_canvas(src_w, src_h, aspect_code)
    same_ratio = abs((src_w / max(1, src_h)) - (out_w / max(1, out_h))) < 0.03

    steps: List[str] = []
    cur_v = "0:v"

    if layout_code == "pip":
        fg_w = int((out_w * 0.84) // 2 * 2)
        fg_h = int((out_h * 0.84) // 2 * 2)
        steps.append(
            f"[{cur_v}]split=2[bg_in][fg_in];"
            f"[bg_in]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur={max(10, blur_sigma)}:2,eq=brightness=-0.06[bg];"
            f"[fg_in]scale={fg_w}:{fg_h}:force_original_aspect_ratio=decrease,"
            f"pad=iw+8:ih+8:4:4:white[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2:shortest=1[v_framed]"
        )
        cur_v = "v_framed"
    elif same_ratio and aspect_code == "original":
        steps.append(f"[{cur_v}]scale={out_w}:{out_h}[v_framed]")
        cur_v = "v_framed"
    elif layout_code == "crop_fill":
        steps.append(
            f"[{cur_v}]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h}[v_framed]"
        )
        cur_v = "v_framed"
    else:
        # Default `blur_pad`: full video centered cleanly over blurred copy of itself
        steps.append(
            f"[{cur_v}]split=2[bg_in][fg_in];"
            f"[bg_in]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur={max(10, blur_sigma)}:2,eq=brightness=-0.05[bg];"
            f"[fg_in]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2:shortest=1[v_framed]"
        )
        cur_v = "v_framed"

    if ass_sub_filename:
        steps.append(f"[{cur_v}]subtitles={ass_sub_filename}[v_subbed]")
        cur_v = "v_subbed"

    if has_logo_input:
        lw = max(48, int(out_w * max(5, min(40, logo_scale_pct)) / 100.0))
        margin = max(18, int(min(out_w, out_h) * 0.025))
        pos_expr = {
            "top_left": f"{margin}:{margin}",
            "top_right": f"W-w-{margin}:{margin}",
            "bottom_left": f"{margin}:H-h-{margin}",
            "bottom_right": f"W-w-{margin}:H-h-{margin}",
        }.get(logo_pos, f"W-w-{margin}:{margin}")
        op = max(0.15, min(1.0, float(logo_opacity)))
        steps.append(
            f"[{logo_input_idx}:v]scale={lw}:-1,format=rgba,"
            f"colorchannelmixer=aa={op:.2f}[logo_s];"
            f"[{cur_v}][logo_s]overlay={pos_expr}[v_out]"
        )
        cur_v = "v_out"

    return ";".join(steps), f"[{cur_v}]", out_w, out_h


def render_standalone_reup(
    video_path: str,
    out_path: str = "",
    aspect_code: str = "9:16",
    layout_code: str = "blur_pad",
    blur_sigma: int = 28,
    logo_path: str = "",
    logo_pos: str = "top_right",
    logo_scale_pct: int = 14,
    hide_old_sub_roi: Optional[Tuple[float, float, float, float]] = None,  # (left, top, right, bottom) 0..1
    hide_old_sub_mode: str = "blur",  # "none" | "blur" | "box"
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
) -> str:
    """Create a standalone `_reup.mp4` from any local video with GPU acceleration."""
    src_p = Path(video_path).resolve()
    dest_p = Path(out_path).resolve() if out_path else src_p.with_name(f"{media.sanitize_safe_stem(src_p.stem)}_reup.mp4")
    info = media.probe(str(src_p))
    W, H = info["width"], info["height"]

    from .pipeline import _pick_encoder, _enc_args
    enc = _pick_encoder(use_gpu, W, H)
    has_logo = bool(logo_path and os.path.isfile(logo_path))

    pre_chain = ""
    src_label = "0:v"
    if hide_old_sub_roi and hide_old_sub_mode in ("blur", "box"):
        l_f, t_f, r_f, b_f = hide_old_sub_roi
        bx = max(0, int(W * l_f))
        by = max(0, int(H * t_f))
        bw = max(16, min(W - bx, int(W * (r_f - l_f))))
        bh = max(16, min(H - by, int(H * (b_f - t_f))))
        if hide_old_sub_mode == "box":
            pre_chain = f"[0:v]drawbox=x={bx}:y={by}:w={bw}:h={bh}:color=black@0.88:t=fill[v_clean];"
        else:
            pre_chain = (
                f"[0:v]split=2[v_main][v_subcrop];"
                f"[v_subcrop]crop={bw}:{bh}:{bx}:{by},boxblur=22:2[v_blurred];"
                f"[v_main][v_blurred]overlay={bx}:{by}[v_clean];"
            )
        src_label = "v_clean"

    f_complex, out_v_lbl, out_w, out_h = build_reup_filter_complex(
        src_w=W,
        src_h=H,
        aspect_code=aspect_code,
        layout_code=layout_code,
        blur_sigma=blur_sigma,
        has_logo_input=has_logo,
        logo_input_idx=1,
        logo_pos=logo_pos,
        logo_scale_pct=logo_scale_pct,
    )
    if pre_chain:
        f_complex = pre_chain + f_complex.replace("[0:v]", f"[{src_label}]", 1)

    stage_p = Path(media.make_atomic_mp4_stage(dest_p))
    enc_flags = _enc_args(enc, 20, out_w, out_h, info["fps"])
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src_p)]
    if has_logo:
        cmd += ["-i", str(logo_path)]
    cmd += ["-filter_complex", f_complex, "-map", out_v_lbl]
    if info["has_audio"]:
        cmd += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "192k"]
    cmd += enc_flags + ["-f", "mp4", "-movflags", "+faststart", str(stage_p)]

    if log:
        log(f"🎬 Đang xuất Video Re-up ({aspect_code}, {layout_code}) bằng {enc}...")
    try:
        media.run(cmd)
        dest_p = Path(media.commit_atomic_mp4_stage(stage_p, dest_p))
    finally:
        stage_p.unlink(missing_ok=True)
    record_reup_done(str(src_p), str(dest_p))
    return str(dest_p)


def write_post_companion_txt(
    video_out_path: str,
    title: str,
    transcript_or_translation: List[str],
    target_lang: str = "vi",
    ai_mode: str = "gemini",
) -> str:
    """Generate `Title.post.txt` beside the output video with catchy Title, Description & Hashtags."""
    out_v = Path(video_out_path)
    post_txt_p = out_v.with_suffix(".post.txt")
    sample_text = " ".join(x.strip() for x in transcript_or_translation if x.strip())[:3500]

    content = ""
    try:
        from . import llm_engine
        res = llm_engine.generate_post_metadata(
            base_title=title or out_v.stem,
            script_text=sample_text,
            target_lang=target_lang,
            ai_mode=ai_mode,
        )
        content = (
            f"📌 TIÊU ĐỀ ĐỀ XUẤT:\n{res['title']}\n\n"
            f"📝 MÔ TẢ ĐĂNG BÀI:\n{res['description']}\n\n"
            f"📖 TÓM TẮT NỘI DUNG:\n{res['summary']}\n\n"
            f"#️⃣ HASHTAG:\n{res['hashtags']}\n"
        )
    except Exception:
        words = [w.strip(".,?!:;\"'()[]") for w in (title or out_v.stem).split() if len(w) > 2][:6]
        tags = " ".join(f"#{w}" for w in words) + " #xuhuong #reels #shorts #tiktok"
        content = (
            f"📌 TIÊU ĐỀ:\n{title or out_v.stem}\n\n"
            f"📝 MÔ TẢ:\n{(sample_text[:300] + '...') if sample_text else title}\n\n"
            f"#️⃣ HASHTAG:\n{tags.strip()}\n"
        )

    post_txt_p.write_text(content, encoding="utf-8")
    return str(post_txt_p)
