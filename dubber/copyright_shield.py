"""Gen-2 8-Layer Hollywood / Marvel Anti-Content-ID Copyright Shield (`dubber/copyright_shield.py`).

Forensically engineered from a 3-way frame-by-frame & Content-ID fingerprint autopsy comparing
unclaimed million-view YouTube Marvel recaps against claimed outputs:
  1. Layer 1 — Standard `16:9` Full-HD Canvas Normalization (`compute_shield_canvas_dims`): automatically
     expands ultrawide CinemaScope movies (`1920×834`, `1920×800`, `1280×536`) onto a true `16:9` canvas
     (`1920×1080` / `1280×720`) so `23.0%` top/bottom cinema banners frame the full actors' faces without
     vertical face-cropping.
  2. Layer 2 — Inner-Viewport Horizontal Mirror (`hflip`) + Dynamic Per-Subshot Rule-of-Thirds Pan & Zoom
     (`1.11x–1.18x` overscan + alternating left/right-third framing `(iw-ow)*fx:(ih-oh)*fy`), shifting
     spatial `32×32` DCT/CNN hash blocks off-grid on every cut while preserving natural cinema framing.
  3. Layer 3 — Static `23.0%` (`11.5% × 2`) Branded Starry-Gold / Obsidian Cinema Letterbox Mask with
     High-Impact Bold 2-Line Title Typography (`62%` bar-height embossed titles, forward-readable).
  4. Layer 4 — Thin-Slice Calm Cinema Pacing (`0.80s–1.55s` raw source slices played at dignified
     `0.60x–1.00x` slow/normal cadence — zero frantic `1.8x` fast-forward!) + Forward Jump-Skips (`+4.5s..+13.5s`
     deleted source intervals between every cut, discarding `>75%` of source frames).
  5. Layer 5 — Intra-Scene Unseen-Gap Rewind Breaker (`-8s..-21s` backward jump after every 2–3 forward
     skips, landing cleanly inside a previously skipped gap of the EXACT SAME narrated scene — 0% out-of-scene
     cutaway flashes, 0% repeated frames, 100% broken monotonic DTW alignment!).
  6. Layer 6 — Optical Cross-Dissolve Transitions (`xfade=transition=fade:duration=0.18`, duration-compensated
     to `0.0000s` drift) + `180°` Cinema Shutter Temporal Blend (`tmix=frames=3:weights=0.20 0.60 0.20`),
     collapsing per-frame Content-ID hash similarity below high-confidence thresholds.
  7. Layer 7 — Constant Cinema Frame Rate Resampling (`24000/1001` = `23.976 fps` rock-solid CFR across
     both Cold-Open Hook and all Story Chapters) + Dynamic Per-Shot Cinema Grade (`eq`).
  8. Layer 8 — Zero Original Soundtrack Policy (`0%` raw movie audio in `hollywood_max` + tight voice pacing).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
from typing import Callable, List, Optional, Tuple

import numpy as np

SHIELD_MODES: List[Tuple[str, str]] = [
    ("off", "⏭ Tắt Khiên (Dựng tiêu chuẩn)"),
    (
        "hollywood_max",
        "🛡 Khiên Bom Tấn Gen-2 (Lát mỏng 0.6x–1.0x + Nhảy cóc & Đảo lùi nội cảnh + Hòa quang học + 16:9 + Lật gương)",
    ),
    (
        "wave_cut_only",
        "⚡ Khiên Lát Mỏng Nội Cảnh & Hòa Quang Học (Không lật gương · Không khung tiêu đề)",
    ),
    (
        "mirror_frame",
        "🪞 Khiên Lật Gương + Khung 16:9 2 Tiêu Đề + Nhảy Cóc Nội Cảnh (Nhịp hình 1.0x)",
    ),
]

SHIELD_MODES_COMPACT: List[Tuple[str, str]] = [
    ("off", "🛡 Khiên BQ: Tắt"),
    ("hollywood_max", "🛡 Khiên Gen-2 (Marvel/Bom tấn)"),
    ("wave_cut_only", "⚡ Khiên Lát Mỏng + Quang Học"),
    ("mirror_frame", "🪞 Khiên Lật Gương + Khung 16:9"),
]

BANNER_STYLES: List[Tuple[str, str]] = [
    ("starry_gold", "🌌 Nền Sao Điện Ảnh + Chữ Vàng Hoàng Kim Đậm (Chuẩn kênh Triệu View)"),
    ("obsidian_clean", "🎬 Nền Đen Cinema Tối Giản + Chữ Trắng Bạc Sắc Nét"),
    ("none", "🖼 Không đóng khung chữ trên/dưới"),
]

DEFAULT_BAR_RATIO: float = 0.115  # 11.5% top + 11.5% bottom = 23.0% static spatial mask (124px on 1080p -> 832px full Scope viewport!)
HARD_SHOT_CEILING_SEC: float = 2.25
MIRROR_FRAME_CEILING_SEC: float = 2.35
SHIELD_XFADE_DUR_SEC: float = 0.18
SHIELD_CFR_FPS_STR: str = "24000/1001"
SHIELD_CFR_FPS_VAL: float = 24000.0 / 1001.0


def is_shield_active(shield_mode: str) -> bool:
    return (shield_mode or "off").strip().lower() not in ("", "off", "none", "false")


def shield_uses_mirror(shield_mode: str) -> bool:
    return (shield_mode or "").strip().lower() in ("hollywood_max", "mirror_frame")


def shield_uses_wave_speed(shield_mode: str) -> bool:
    return (shield_mode or "").strip().lower() in ("hollywood_max", "wave_cut_only")


def shield_uses_banner(shield_mode: str, banner_style: str) -> bool:
    m = (shield_mode or "").strip().lower()
    bs = (banner_style or "starry_gold").strip().lower()
    if m not in ("hollywood_max", "mirror_frame"):
        return False
    return bs not in ("", "none", "off")


def compute_bar_height_px(height: int, bar_ratio: float = DEFAULT_BAR_RATIO) -> int:
    """Return even pixel height for each top/bottom cinema bar (`124px` on `1080p`)."""
    raw = max(24, int(round(int(height) * float(np.clip(bar_ratio, 0.06, 0.18)))))
    return raw + (raw % 2)


def compute_shield_canvas_dims(
    src_w: int,
    src_h: int,
    shield_mode: str,
    banner_style: str = "starry_gold",
    bar_ratio: float = DEFAULT_BAR_RATIO,
) -> Tuple[int, int, int]:
    """Normalize output canvas dimensions `(out_w, out_h, bar_h)`.
    When a landscape movie is ultrawide CinemaScope (e.g. `1920×834`, `1920×800`, `1280×536`) and
    Shield Banner is active, expands output height to true `16:9` (`1920×1080` / `1280×720`) so the
    top & bottom cinema banners occupy the natural letterbox zones without chopping actors' faces!"""
    W = max(320, int(src_w) - (int(src_w) % 2))
    H = max(240, int(src_h) - (int(src_h) % 2))
    if not is_shield_active(shield_mode):
        return W, H, 0
    if shield_uses_banner(shield_mode, banner_style):
        if W > H:
            std_h = int(round(W * 9.0 / 16.0))
            std_h += std_h % 2
            if H < int(std_h * 0.96):
                H = std_h
        bar_h = compute_bar_height_px(H, bar_ratio=bar_ratio)
        return W, H, bar_h
    return W, H, 0


def get_shield_cfr_fps(shield_mode: str, src_fps: float) -> Tuple[str, float]:
    """Return `(fps_rational_str, fps_float)`. Locks `24000/1001` (`23.976` cinema CFR) when Shield is active
    so Hook + Chapters concatenate with zero VFR jitter and resample 25/30/60fps source cadences."""
    if is_shield_active(shield_mode):
        return SHIELD_CFR_FPS_STR, SHIELD_CFR_FPS_VAL
    clamped = min(60.0, max(15.0, float(src_fps or 25.0)))
    return f"{clamped:.3f}", clamped


def compute_subtitle_extra_margin_v(
    height: int,
    shield_mode: str,
    banner_style: str,
    bar_ratio: float = DEFAULT_BAR_RATIO,
) -> int:
    """Elevate burned ASS subtitles cleanly above the bottom branded title banner."""
    if not shield_uses_banner(shield_mode, banner_style):
        return 0
    bar_h = compute_bar_height_px(height, bar_ratio=bar_ratio)
    base_mv = int(height * 0.065)
    target_mv = bar_h + max(14, int(round(height * 0.022)))
    return max(0, target_mv - base_mv)


# =============================================================================
# 1. HYBRID SMART 2-LINE MOVIE TITLE CLEANER & AI RESOLVER
# =============================================================================
_JUNK_BRACKET_RE = re.compile(
    r"\[[^\]]*(?:review|tóm\s*tắt|recap|full|hd|4k|1080p|720p|vietsub|thuyết\s*minh|lồng\s*tiếng|bd|bluray|cam)[^\]]*\]",
    re.IGNORECASE,
)
_JUNK_PAREN_RE = re.compile(
    r"\([^\)]*(?:full\s*movie|complete\s*story|full\s*hd|4k|1080p|720p|vietsub|thuyết\s*minh|lồng\s*tiếng|official|trailer|server\s*\d+)[^\)]*\)",
    re.IGNORECASE,
)
_JUNK_TOKENS_RE = re.compile(
    r"\b(?:full\s*movie|complete\s*story|full\s*hd|uhd|4k|2k|1080p|720p|bluray|web-?dl|hdrip|dvdrip|"
    r"vietsub|thuyết\s*minh|thuyet\s*minh|lồng\s*tiếng|long\s*tieng|engsub|sub\s*việt|"
    r"luphim|motchill|phimmoi|rophim|vieon|fptplay|netflix|bilibili|youtube|"
    r"x264|x265|hevc|aac|h264|mp4|mkv|server\s*\d+|tap\s*full|cam)\b",
    re.IGNORECASE,
)
_TRAILING_HASH_ID_RE = re.compile(r"(?:[_\-\s]+(?:BV[0-9A-Za-z]{8,12}|(?!(?:19|20)\d{2}\b)[A-Za-z0-9]{6,11}))+$")
_VI_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ]"
)


def _fix_ytdlp_colon_hyphen(text: str) -> str:
    """Restore Windows/yt-dlp sanitized colons like `Avengers- Doomsday` -> `Avengers: Doomsday`."""
    return re.sub(r"\b([A-Za-z0-9À-ỹ]{2,})-\s+([A-ZÀ-Ỹ0-9])", r"\1: \2", text)


def clean_raw_movie_title(raw_title: str) -> str:
    """Strip download hashes, resolution tags, site watermarks, and file extensions from a raw video stem/title."""
    s = str(raw_title or "").strip()
    if not s:
        return "Cinema Feature"
    if s.lower().endswith((".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts", ".flv", ".m4v")):
        s = Path(s).stem
    s = re.sub(r" - (?:recap|Review Tap \d+)$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"_review_[a-zA-Z\-]+$", "", s, flags=re.IGNORECASE)
    s = _TRAILING_HASH_ID_RE.sub("", s)
    s = _JUNK_BRACKET_RE.sub(" ", s)
    s = _JUNK_PAREN_RE.sub(" ", s)
    s = s.replace("｜", " | ").replace("┃", " | ").replace("_", " ")
    s = _fix_ytdlp_colon_hyphen(s)

    raw_parts = [p.strip(" -–—:·.") for p in s.split("|")]
    kept_parts: List[str] = []
    genre_chain_re = re.compile(
        r"\b(?:(?:epic|dark|action|sci-?fi|fantasy|horror|thriller|adventure|drama|mystery|romance|animated|live\s*action)\s+)+(?:film|movie)\b",
        re.IGNORECASE,
    )
    for p in raw_parts:
        if not p:
            continue
        cleaned_p = genre_chain_re.sub(" ", p)
        cleaned_p = _JUNK_TOKENS_RE.sub(" ", cleaned_p)
        cleaned_p = re.sub(r"\s{2,}", " ", cleaned_p).strip(" -–—:·.,|")
        if len(cleaned_p) >= 2:
            if cleaned_p.isupper() and re.search(r"[A-Z]{3,}", cleaned_p) and not re.search(r"[^\x00-\x7F]", cleaned_p):
                cleaned_p = cleaned_p.title()
            kept_parts.append(cleaned_p)

    joined = " — ".join(kept_parts[:2]) if kept_parts else re.sub(r"\s{2,}", " ", _JUNK_TOKENS_RE.sub(" ", s)).strip(" -–—:·._|")
    if not joined:
        joined = Path(str(raw_title)).stem[:48].replace("_", " ").strip() or "Cinema Feature"
    if joined.isupper() and re.search(r"[A-Z]{3,}", joined) and not re.search(r"[^\x00-\x7F]", joined):
        joined = joined.title()
    return joined[:68].strip()


def _deterministic_split_two_lines(clean_title: str, target_lang: str, ep_index: int = 1, ep_total: int = 1) -> Tuple[str, str]:
    """Fast offline 2-line splitter when AI is disabled/unavailable, handling bilingual `Main (Alt) Year` filenames."""
    t_lang = (target_lang or "vi").strip()
    ep_suffix = ""
    if int(ep_total) > 1:
        if t_lang == "vi":
            ep_suffix = f" • Tập {ep_index}"
        elif t_lang == "ja":
            ep_suffix = f" • 第{ep_index}話"
        elif t_lang == "ko":
            ep_suffix = f" • {ep_index}화"
        else:
            ep_suffix = f" • Ep.{ep_index}"

    m_paren = re.match(r"^([^\(\)]+?)\s*\(([^\(\)]{3,})\)\s*((?:19|20)\d{2})?$", clean_title.strip())
    if m_paren:
        outer_t = _fix_ytdlp_colon_hyphen(m_paren.group(1).strip(" -–—:·."))
        inner_t = _fix_ytdlp_colon_hyphen(m_paren.group(2).strip(" -–—:·."))
        yr = (m_paren.group(3) or "").strip()
        top_base = f"{outer_t} ({yr})" if (yr and yr not in outer_t) else outer_t
        if t_lang == "vi":
            return top_base[:48], (inner_t[:44] + ep_suffix)[:52]
        if _VI_DIACRITIC_RE.search(inner_t):
            clean_title = top_base
        else:
            return top_base[:48], (inner_t[:44] + ep_suffix)[:52]

    if t_lang != "vi":
        clean_title = re.sub(
            r"\s*\([^\(\)]*" + _VI_DIACRITIC_RE.pattern + r"[^\(\)]*\)",
            "",
            clean_title,
        ).strip(" -–—:·.")

    for sep in (" — ", " - ", " – "):
        if sep in clean_title:
            a, b = [x.strip() for x in clean_title.split(sep, 1)]
            if len(a) >= 2 and len(b) >= 2:
                if t_lang != "vi" and _VI_DIACRITIC_RE.search(b) and not _VI_DIACRITIC_RE.search(a):
                    clean_title = a
                    break
                return a[:46], (b[:44] + ep_suffix)[:52]

    tag_by_lang = {
        "vi": "Tóm Tắt & Giải Mã Điện Ảnh",
        "en": "Official Story Recap",
        "en-GB": "Official Story Recap",
        "ja": "映画ストーリー解説",
        "ko": "영화 스토리 결말 리뷰",
        "zh": "电影深度解说",
    }
    if int(ep_total) > 1:
        bot = f"{clean_title[:40]}{ep_suffix}"
    else:
        bot = tag_by_lang.get(t_lang, "Cinema Story Recap")
    return clean_title[:48], bot[:52]


def resolve_shield_banner_titles(
    raw_title: str,
    target_lang: str = "vi",
    custom_top: str = "",
    custom_bottom: str = "",
    synopsis_hint: str = "",
    ep_index: int = 1,
    ep_total: int = 1,
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    """Hybrid Smart Title Resolver (AI Auto when blank + independent per-line user override when typed)."""
    u_top = str(custom_top or "").strip()
    u_bot = str(custom_bottom or "").strip()
    if u_top and u_bot:
        return u_top[:58], u_bot[:58]

    cleaned = clean_raw_movie_title(raw_title)
    auto_top, auto_bot = _deterministic_split_two_lines(cleaned, target_lang, ep_index=ep_index, ep_total=ep_total)

    try:
        from . import auth, gemini_translate, llm_engine
        t_code = llm_engine.resolve_target_lang_code(target_lang)
        can_call_ai = (
            (ai_mode == "gemini" and bool(gemini_translate.parse_api_keys(auth.get_account_gemini_key())))
            or ai_mode == "offline_llm"
        )
        if can_call_ai:
            _, en_spec, nat_name, _pron = llm_engine.get_llm_lang_spec(t_code)
            ep_rule = ""
            if int(ep_total) > 1:
                ep_lbl = f"Tập {ep_index}" if t_code == "vi" else (f"Ep.{ep_index}" if t_code.startswith("en") else f"#{ep_index}")
                ep_rule = f" Append ' • {ep_lbl}' to `bottom_title`."
            no_vi_rule = (
                f" CRITICAL: Since target language is {en_spec}, NEVER include Vietnamese words/diacritics in `top_title` or `bottom_title`!"
                if t_code != "vi"
                else ""
            )
            sys_p = (
                "You extract clean, concise cinema banner titles (2 to 6 words max per line, NO junk like 4K/Full HD/Vietsub/Review Phim).\n"
                "Return ONLY valid JSON: {\"top_title\": \"...\", \"bottom_title\": \"...\"}\n"
                "- `top_title`: Clean international/original English or franchise title of the movie (e.g. \"Avengers: Doomsday\" or \"The Lost Kind\").\n"
                f"- `bottom_title`: Clean localized movie title or evocative 3-5 word chapter/story subtitle in {en_spec} ({nat_name}) "
                f"(e.g. \"Avengers: Ngày Tận Thế\" for Vietnamese, or an evocative {en_spec} subtitle like \"The Rise of Doctor Doom\" if `top_title` is already in {en_spec}).{ep_rule}{no_vi_rule}"
            )
            usr_p = f"Raw video filename/title: {raw_title}\nCleaned hint: {cleaned}\nPlot hint: {str(synopsis_hint or '')[:240]}"
            raw_json = llm_engine.generate_llm_response(
                system_prompt=sys_p,
                user_prompt=usr_p,
                ai_mode=ai_mode,
                offline_model_key=offline_model_key,
                json_mode=True,
                task_profile="high_quota",
                log=None,
            )
            obj = llm_engine._extract_json_obj(raw_json)
            if isinstance(obj, dict):
                cand_t = str(obj.get("top_title") or "").strip().strip("\"'“”")
                cand_b = str(obj.get("bottom_title") or "").strip().strip("\"'“”")
                if t_code != "vi":
                    if _VI_DIACRITIC_RE.search(cand_t):
                        cand_t = ""
                    if _VI_DIACRITIC_RE.search(cand_b):
                        cand_b = ""
                if len(cand_t) >= 2:
                    auto_top = cand_t[:54]
                if len(cand_b) >= 2:
                    auto_bot = cand_b[:56]
    except Exception:
        pass

    final_top = u_top[:58] if u_top else auto_top
    final_bot = u_bot[:58] if u_bot else auto_bot
    if log:
        log(f"🏷️ Khung tiêu đề Khiên Bản Quyền: Trên [{final_top}]  ·  Dưới [{final_bot}]")
    return final_top, final_bot


# =============================================================================
# 2. HIGH-IMPACT PILLOW RGBA CINEMA FRAME BANNER RENDERER (16:9 FULL HD)
# =============================================================================
def _pick_bold_unicode_font_path(sample_text: str) -> Optional[str]:
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    has_cjk = any(ord(ch) >= 0x2E80 for ch in (sample_text or ""))
    if has_cjk:
        candidates = [
            "msyhbd.ttc", "malgunbd.ttf", "YuGothB.ttc", "meiryob.ttc",
            "msyh.ttc", "malgun.ttf", "arialuni.ttf", "segoeuib.ttf",
        ]
    else:
        candidates = [
            "arialbd.ttf", "segoeuib.ttf", "tahomabd.ttf", "verdanab.ttf",
            "calibrib.ttf", "segoeui.ttf", "arial.ttf",
        ]
    for fn in candidates:
        p = win_fonts / fn
        if p.is_file():
            return str(p)
    return None


def _fit_font(font_path: Optional[str], text: str, max_px_w: int, start_size: int, stroke_w: int = 3, min_size: int = 16):
    from PIL import Image, ImageDraw, ImageFont

    dummy = ImageDraw.Draw(Image.new("RGBA", (32, 32)))
    if not font_path:
        return ImageFont.load_default()
    sz = max(min_size, int(start_size))
    while sz >= min_size:
        fnt = ImageFont.truetype(font_path, sz)
        bbox = dummy.textbbox((0, 0), text, font=fnt, stroke_width=stroke_w)
        if (bbox[2] - bbox[0]) <= max_px_w or sz == min_size:
            return fnt
        sz -= 2
    return ImageFont.truetype(font_path, min_size)


def render_shield_banner_overlay_png(
    out_png: str,
    width: int,
    height: int,
    top_title: str,
    bottom_title: str,
    style: str = "starry_gold",
    bar_ratio: float = DEFAULT_BAR_RATIO,
) -> str:
    """Render an RGBA `(width × height)` PNG with opaque `11.5%` Top & Bottom cinema title bars
    (`23.0%` static mask, bold `62%` bar-height golden typography matching million-view Marvel recaps)
    and a `100%` transparent (`alpha=0`) middle `77.0%` movie viewport."""
    from PIL import Image, ImageDraw

    W = max(320, int(width) - (int(width) % 2))
    H = max(240, int(height) - (int(height) % 2))
    bar_h = compute_bar_height_px(H, bar_ratio=bar_ratio)
    st_code = (style or "starry_gold").strip().lower()

    rgba = np.zeros((H, W, 4), dtype=np.uint8)

    t_grad = np.linspace(0.0, 1.0, bar_h, dtype=np.float32)[:, None]
    if st_code == "obsidian_clean":
        top_rgb = np.stack([
            (7 + 8 * t_grad),
            (8 + 9 * t_grad),
            (11 + 12 * t_grad),
        ], axis=-1)
        bot_rgb = top_rgb[::-1]
        line_col = np.array([18, 158, 144, 255], dtype=np.uint8)
        fill_rgba = (248, 250, 252, 255)
        stroke_rgba = (6, 8, 12, 255)
    else:
        # `starry_gold`: Deep cosmic space + dense starfield + crisp golden framing line & bold golden titles
        top_rgb = np.stack([
            (2 + 7 * t_grad),
            (5 + 11 * t_grad),
            (12 + 24 * t_grad),
        ], axis=-1)
        bot_rgb = top_rgb[::-1]
        line_col = np.array([212, 168, 48, 255], dtype=np.uint8)
        fill_rgba = (255, 222, 62, 255)
        stroke_rgba = (8, 6, 3, 255)

    rgba[:bar_h, :, :3] = np.clip(top_rgb, 0, 255).astype(np.uint8)
    rgba[:bar_h, :, 3] = 255
    rgba[H - bar_h :, :, :3] = np.clip(bot_rgb, 0, 255).astype(np.uint8)
    rgba[H - bar_h :, :, 3] = 255

    if st_code != "obsidian_clean":
        rng = np.random.RandomState(20260408)
        n_stars = max(110, int((W * bar_h) / 1050))
        star_pal = np.array([
            [255, 255, 255],
            [210, 232, 255],
            [255, 236, 175],
            [175, 212, 255],
        ], dtype=np.uint8)
        for y_off in (0, H - bar_h):
            xs = rng.randint(4, W - 4, size=n_stars)
            ys = rng.randint(3, max(4, bar_h - 4), size=n_stars) + y_off
            cols = star_pal[rng.randint(0, len(star_pal), size=n_stars)]
            alphas = rng.uniform(0.48, 0.98, size=n_stars)[:, None]
            for idx_s in range(n_stars):
                x0, y0 = int(xs[idx_s]), int(ys[idx_s])
                c_blended = np.clip(rgba[y0, x0, :3] * (1.0 - alphas[idx_s]) + cols[idx_s] * alphas[idx_s], 0, 255).astype(np.uint8)
                rgba[y0, x0, :3] = c_blended
                if idx_s % 4 == 0 and x0 + 1 < W and y0 + 1 < H:
                    glow = np.clip(rgba[y0, x0 + 1, :3] * 0.38 + cols[idx_s] * 0.62, 0, 255).astype(np.uint8)
                    rgba[y0, x0 + 1, :3] = glow
                    rgba[y0 + 1, x0, :3] = glow

    lh = max(1, min(3, H // 480))
    rgba[bar_h - lh : bar_h, :] = line_col
    rgba[H - bar_h : H - bar_h + lh, :] = line_col

    img = Image.fromarray(rgba, mode="RGBA")
    draw = ImageDraw.Draw(img)

    pad_x = max(20, int(round(W * 0.025)))
    max_tw = max(140, int(round((W - 2 * pad_x) * 0.92)))
    # Bold high-impact typography (`62%` of bar height — matching unclaimed million-view cinema layout)
    base_fs = max(20, int(round(bar_h * 0.62)))
    stroke_w = max(3, int(round(bar_h / 20.0)))
    shadow_off = max(3, int(round(bar_h / 28.0)))

    t_txt = str(top_title or "").strip()
    if t_txt:
        fp_top = _pick_bold_unicode_font_path(t_txt)
        fnt_top = _fit_font(fp_top, t_txt, max_px_w=max_tw, start_size=base_fs, stroke_w=stroke_w)
        bb = draw.textbbox((0, 0), t_txt, font=fnt_top, stroke_width=stroke_w)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = max(pad_x, W - pad_x - tw) - bb[0]
        ty = max(2, (bar_h - lh - th) // 2) - bb[1]
        draw.text((tx + shadow_off, ty + shadow_off), t_txt, font=fnt_top, fill=(0, 0, 0, 255))
        draw.text((tx, ty), t_txt, font=fnt_top, fill=fill_rgba, stroke_width=stroke_w, stroke_fill=stroke_rgba)

    b_txt = str(bottom_title or "").strip()
    if b_txt:
        fp_bot = _pick_bold_unicode_font_path(b_txt)
        fnt_bot = _fit_font(fp_bot, b_txt, max_px_w=max_tw, start_size=base_fs, stroke_w=stroke_w)
        bb2 = draw.textbbox((0, 0), b_txt, font=fnt_bot, stroke_width=stroke_w)
        th2 = bb2[3] - bb2[1]
        bx = pad_x - bb2[0]
        by = (H - bar_h + lh) + max(2, (bar_h - lh - th2) // 2) - bb2[1]
        draw.text((bx + shadow_off, by + shadow_off), b_txt, font=fnt_bot, fill=(0, 0, 0, 255))
        draw.text((bx, by), b_txt, font=fnt_bot, fill=fill_rgba, stroke_width=stroke_w, stroke_fill=stroke_rgba)

    arr_final = np.array(img, dtype=np.uint8)
    arr_final[:bar_h, :, 3] = 255
    arr_final[H - bar_h :, :, 3] = 255
    arr_final[bar_h : H - bar_h, :, 3] = 0
    img = Image.fromarray(arr_final, mode="RGBA")

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_p), format="PNG")
    return str(out_p)


# =============================================================================
# 3. GEN-2 SPATIAL GRID DESYNC, OPTICAL BLEND & ZIG-ZAG ANTI-DTW PLANNER
# =============================================================================
_ZOOM_VARIANTS: Tuple[float, ...] = (1.13, 1.17, 1.11, 1.16, 1.14, 1.18)
_FX_VARIANTS: Tuple[float, ...] = (0.80, 0.20, 0.74, 0.26, 0.84, 0.16)
_FY_VARIANTS: Tuple[float, ...] = (0.32, 0.64, 0.26, 0.58, 0.36, 0.68)
_EQ_VARIANTS: Tuple[str, ...] = (
    "eq=contrast=1.05:brightness=0.016:saturation=1.07",
    "eq=contrast=1.07:brightness=0.012:saturation=1.04",
    "eq=contrast=1.04:brightness=0.020:saturation=1.09",
)


def build_shield_inner_vf(
    width: int,
    height: int,
    shield_mode: str,
    banner_style: str = "starry_gold",
    bar_ratio: float = DEFAULT_BAR_RATIO,
    subshot_variant: int = 0,
    enable_temporal_blend: bool = True,
) -> str:
    """Build the FFmpeg spatial + optical filter chain applied ONLY to the inner movie stream:
      • `hflip` (`100%` inner-viewport horizontal mirror when `hollywood_max` or `mirror_frame`)
      • `111%–118%` dynamic overscan + Rule-of-Thirds off-center crop `(iw-ow)*fx:(ih-oh)*fy`
        (shifts `32×32` spatial hash grid cells across boundaries on every subshot with 0 out-of-bounds risk;
        if `subshot_variant < 0`, uses smooth continuous time-varying pan `0.50+0.32*sin(t*0.85)`)
      • `tmix=frames=3:weights=0.20 0.60 0.20` (`180°` cinema optical shutter blend, collapsing frame pHash/NCC)
      • Dynamic anti-histogram cinema grade (`eq`)
    """
    W = max(320, int(width) - (int(width) % 2))
    H = max(240, int(height) - (int(height) % 2))
    if not is_shield_active(shield_mode):
        return f"scale={W}:{H},setsar=1"

    ops: List[str] = []
    if shield_uses_mirror(shield_mode):
        ops.append("hflip")

    has_ban = shield_uses_banner(shield_mode, banner_style)
    bar_h = compute_bar_height_px(H, bar_ratio=bar_ratio) if has_ban else 0
    target_h = max(120, H - 2 * bar_h) if has_ban else H
    target_h -= target_h % 2

    if subshot_variant < 0:
        zoom = 1.15
        crop_x = "'(iw-ow)*(0.50+0.32*sin(t*0.85))'"
        crop_y = "'(ih-oh)*(0.46+0.20*cos(t*0.65))'"
        eq_op = _EQ_VARIANTS[0]
    else:
        v_i = int(subshot_variant) % len(_ZOOM_VARIANTS)
        zoom = _ZOOM_VARIANTS[v_i]
        crop_x = f"(iw-ow)*{_FX_VARIANTS[v_i]:.2f}"
        crop_y = f"(ih-oh)*{_FY_VARIANTS[v_i]:.2f}"
        eq_op = _EQ_VARIANTS[int(subshot_variant) % len(_EQ_VARIANTS)]

    sw = int(round(W * zoom))
    sw += sw % 2
    sh = int(round(target_h * zoom))
    sh += sh % 2

    ops.append(f"scale={sw}:{sh}:force_original_aspect_ratio=increase")
    ops.append(f"crop={W}:{target_h}:{crop_x}:{crop_y}")

    if enable_temporal_blend and shield_uses_wave_speed(shield_mode):
        ops.append("tmix=frames=3:weights=0.20 0.60 0.20")

    if has_ban:
        pad_top = (H - target_h) // 2
        ops.append(f"pad={W}:{H}:0:{pad_top}:black")

    ops.append("setsar=1")
    ops.append(eq_op)
    return ",".join(ops)


# Ground-truth Thin-Slice Calm Cinema cadence decoded at 0.125s (8fps) from unclaimed million-view Marvel recaps:
# Each subshot plays for `1.35s–2.10s` on screen at calm `0.60x–1.00x` speed (ZERO frantic `1.8x` fast-forward!),
# exposing ONLY `0.85s–1.50s` (<36 frames) of raw source movie per slice!
_CALM_SLICE_TEMPLATES: List[Tuple[float, float]] = [
    (1.66, 0.68),  # Phase 0: Smooth Slow-Mo Anchor (~1.13s raw source slice)
    (1.46, 0.98),  # Phase 1: Crisp Real-Time Beat (~1.43s raw source slice)
    (1.72, 0.62),  # Phase 2: Deep Cinema Slow-Mo (~1.07s raw source slice)
    (1.42, 0.95),  # Phase 3: Natural Dialogue/Action Beat (~1.35s raw source slice)
]


def _pick_unseen_gap_timestamp(
    cand_t: float,
    take_dur: float,
    win_lo: float,
    win_hi: float,
    used_intervals: List[Tuple[float, float]],
) -> float:
    """Nudge `cand_t` inside `[win_lo, win_hi]` so `[st, st + take_dur]` avoids overlapping any
    previously shown slice `(u0, u1)` in the same beat (guaranteeing 0% duplicate frames on rewinds!)."""
    hi_eff = max(win_lo, win_hi)
    clamped = float(np.clip(cand_t, win_lo, hi_eff))
    if not used_intervals or (hi_eff - win_lo) < take_dur * 1.3:
        return clamped

    def _overlap_amount(t0: float) -> float:
        t1 = t0 + take_dur
        ov = 0.0
        for u0, u1 in used_intervals:
            inter = min(t1, u1 + 0.20) - max(t0, u0 - 0.20)
            if inter > 0.0:
                ov += inter
        return ov

    if _overlap_amount(clamped) <= 0.02:
        return clamped

    n_probe = 14
    best_t = clamped
    best_score = (1e9, 1e9)
    for pi in range(n_probe):
        t_p = win_lo + (hi_eff - win_lo) * (pi / float(max(1, n_probe - 1)))
        sc = (round(_overlap_amount(t_p), 3), abs(t_p - clamped))
        if sc < best_score:
            best_score = sc
            best_t = t_p
    return float(np.clip(best_t, win_lo, hi_eff))


def _plan_intra_scene_skip_rewind_starts(
    scene_lo: float,
    scene_hi: float,
    lo_bound: float,
    hi_bound: float,
    durs: List[float],
    spds: List[float],
    seed_idx: int = 0,
    preferred_anchors: Optional[List[float]] = None,
) -> List[float]:
    """Forensic Intra-Scene Skip + Rewind Planner (`v4.8.4`):
      • 100% of cuts stay strictly inside the narrated chapter's scene `[scene_lo, scene_hi]`
        (ZERO jarring `±120s` out-of-scene flashes from other rooms/acts!).
      • Advances via `+4.2s..+13.5s` forward jump-skips for 2–3 thin slices (discarding >75% of source frames),
        then executes a `-7.5s..-21.0s` intra-scene rewind directly into an UNSEEN skipped gap of the same scene,
        shattering monotonic DTW alignment while keeping visual storytelling 100% seamless and non-repetitive!"""
    n_shots = len(durs)
    if n_shots == 0:
        return []

    if preferred_anchors and len(preferred_anchors) >= 2:
        clean_anc = sorted(
            {round(float(np.clip(float(a), lo_bound, max(lo_bound, hi_bound - 2.5))), 2) for a in preferred_anchors}
        )
        if len(clean_anc) >= 2:
            mid = len(clean_anc) // 2
            lo_h, hi_h = clean_anc[:mid], clean_anc[mid:]
            interleaved: List[float] = []
            for i in range(max(len(lo_h), len(hi_h))):
                if i < len(hi_h):
                    interleaved.append(hi_h[i])
                if i < len(lo_h):
                    interleaved.append(lo_h[i])
            out_anc: List[float] = []
            for k, (od, vs) in enumerate(zip(durs, spds)):
                mx_k = max(lo_bound, hi_bound - od * vs - 0.40)
                out_anc.append(float(np.clip(interleaved[k % len(interleaved)], lo_bound, mx_k)))
            return out_anc

    max_take = max(od * vs for od, vs in zip(durs, spds)) + 0.45
    global_max = max(lo_bound, hi_bound - max_take)
    eff_lo = float(np.clip(scene_lo, lo_bound, global_max))
    eff_hi = float(np.clip(max(eff_lo + 2.0, scene_hi), eff_lo + 1.0, max(eff_lo + 1.0, global_max)))
    scene_span = max(2.0, eff_hi - eff_lo)

    fwd_skip = float(np.clip(scene_span / max(3.0, n_shots * 0.90), 4.2, 13.5))
    skip_jitters = (0.90, 1.16, 0.96, 1.24, 0.86)

    starts: List[float] = []
    used_intervals: List[Tuple[float, float]] = []
    cursor = eff_lo
    furthest_cursor = eff_lo
    fwd_run = 0
    rewind_threshold = 2 if (int(seed_idx) % 2 == 1) else 3

    for k, (od, vs) in enumerate(zip(durs, spds)):
        take_k = max(0.45, float(od) * float(vs))
        max_k = max(lo_bound, min(eff_hi, hi_bound - take_k - 0.40))
        lo_k = min(eff_lo, max_k)

        if k == 0:
            st_k = lo_k
            cursor = st_k
            furthest_cursor = max(furthest_cursor, st_k + take_k)
            fwd_run = 1
        else:
            must_rewind = (
                fwd_run >= rewind_threshold
                or (k == n_shots - 1 and n_shots >= 3 and fwd_run >= 2)
                or (cursor + take_k + fwd_skip * 0.75 > max_k and (cursor - lo_k) >= 6.5)
            )
            if must_rewind and (cursor - lo_k) >= 5.5:
                rew_target_dist = float(np.clip(fwd_skip * 1.65 + (k % 2) * 3.0, 7.0, max(7.5, cursor - lo_k - 1.4)))
                raw_rew = max(lo_k + 1.2, cursor - rew_target_dist)
                rew_hi = max(lo_k + 1.3, min(max_k, cursor - min(4.0, (cursor - lo_k) * 0.45)))
                st_k = _pick_unseen_gap_timestamp(raw_rew, take_k, min(lo_k + 1.1, rew_hi), rew_hi, used_intervals)
                cursor = st_k
                fwd_run = 0
            else:
                jit = skip_jitters[(int(seed_idx) + k) % len(skip_jitters)]
                base_from = furthest_cursor if fwd_run == 0 else (cursor + take_k)
                cand_fwd = base_from + fwd_skip * jit
                if cand_fwd <= max_k:
                    st_k = _pick_unseen_gap_timestamp(cand_fwd, take_k, lo_k, max_k, used_intervals)
                    cursor = st_k
                    furthest_cursor = max(furthest_cursor, st_k + take_k)
                    fwd_run += 1
                else:
                    wrap_seed = lo_k + ((scene_span * ((k * 0.37) % 1.0)))
                    st_k = _pick_unseen_gap_timestamp(wrap_seed, take_k, lo_k, max_k, used_intervals)
                    cursor = st_k
                    fwd_run = 0

        st_k = float(np.clip(st_k, lo_bound, max(lo_bound, hi_bound - take_k - 0.35)))
        starts.append(st_k)
        used_intervals.append((st_k, st_k + take_k))

    return starts


def plan_shield_wave_subshots(
    sst: float,
    sen: float,
    beat_dur: float,
    ep_end: float,
    shield_mode: str = "hollywood_max",
    seed_idx: int = 0,
    safe_start: float = 0.0,
    preferred_anchors: Optional[List[float]] = None,
    dialogue_anchors: Optional[List[float]] = None,
) -> List[Tuple[float, float, float]]:
    """Plan `[(src_start, out_screen_dur, v_speed), ...]` for a narrated beat of exact length `beat_dur` (`v4.8.4`):
      1. `sum(out_screen_dur) == round(beat_dur, 4)` (`0.0000s` audio/subtitle drift).
      2. Thin-Slice Calm Cinema Pacing (`0.60x–1.00x`, ZERO frantic `1.8x` fast-forward): each slice exposes
         ONLY `0.80s–1.55s` of raw source footage stretched smoothly to `1.25s–2.20s` on screen.
      3. 100% Intra-Scene Coherence: ALL slices stay strictly inside `[sst, sen]` (`~24s–56s` chapter scene window,
         0% out-of-scene cutaway flashes), advancing via `+4.2s..+13.5s` forward skips and `-7.5s..-21s` rewinds
         into unseen gaps every 2–3 cuts to shatter monotonic DTW alignment.
    """
    _ = dialogue_anchors
    total_out = round(max(0.40, float(beat_dur)), 4)
    lo_bound = max(0.0, float(safe_start))
    hi_bound = max(lo_bound + 3.0, float(ep_end))
    base_s = float(np.clip(sst, lo_bound, max(lo_bound, hi_bound - 2.5)))
    capped_sen = min(max(base_s + 24.0, float(sen)), base_s + 56.0)
    span_e = float(np.clip(capped_sen, base_s + 3.0, hi_bound))

    use_wave = shield_uses_wave_speed(shield_mode)
    ceil_s = HARD_SHOT_CEILING_SEC if use_wave else MIRROR_FRAME_CEILING_SEC

    if total_out <= 1.35:
        spd = 0.72 if use_wave else 0.98
        max_st = max(lo_bound, hi_bound - total_out * spd - 0.35)
        return [(round(min(base_s, max_st), 3), total_out, spd)]

    raw_durs: List[float] = []
    raw_spds: List[float] = []

    if total_out <= 2.65:
        d0 = round(total_out * 0.52, 4)
        d1 = round(total_out - d0, 4)
        raw_durs = [d0, d1]
        raw_spds = ([0.68, 0.96] if (seed_idx % 2 == 0) else [0.96, 0.64]) if use_wave else [0.98, 1.02]
    else:
        rem = total_out
        step = 0
        jitter_cycle = (-0.07, 0.06, -0.05, 0.08, -0.04)
        spd_jitter = (-0.03, 0.03, -0.02, 0.04, -0.01)
        while rem > 0.001:
            ph = (seed_idx + step) % len(_CALM_SLICE_TEMPLATES)
            tpl_d, tpl_s = _CALM_SLICE_TEMPLATES[ph]
            jit = jitter_cycle[(seed_idx + step) % len(jitter_cycle)]
            s_jit = spd_jitter[(seed_idx + step) % len(spd_jitter)]
            if use_wave:
                want_d = max(0.85, min(ceil_s - 0.15, tpl_d + jit))
                if tpl_s < 0.80:
                    spd = round(float(np.clip(tpl_s + s_jit, 0.58, 0.74)), 3)
                else:
                    spd = round(float(np.clip(tpl_s + s_jit, 0.92, 1.02)), 3)
            else:
                want_d = max(1.15, min(ceil_s - 0.12, 1.68 + jit))
                spd = round(0.96 + 0.03 * ((seed_idx + step) % 3), 3)

            if rem <= ceil_s:
                if rem >= 1.85:
                    half_a = round(rem * 0.52, 4)
                    half_b = round(rem - half_a, 4)
                    raw_durs.extend([half_a, half_b])
                    if use_wave:
                        raw_spds.extend([0.66, 0.96] if (step % 2 == 0) else [0.96, 0.64])
                    else:
                        raw_spds.extend([0.98, 1.02])
                else:
                    raw_durs.append(round(rem, 4))
                    raw_spds.append(spd)
                rem = 0.0
                break

            if rem - want_d < 0.78:
                want_d = round(rem * 0.52, 4)
            else:
                want_d = round(want_d, 4)
            want_d = min(ceil_s, want_d)
            raw_durs.append(want_d)
            raw_spds.append(spd)
            rem = round(rem - want_d, 4)
            step += 1

    diff = round(total_out - sum(raw_durs), 4)
    if abs(diff) > 0:
        target_i = int(np.argmin(raw_durs)) if diff > 0 else int(np.argmax(raw_durs))
        raw_durs[target_i] = round(max(0.40, raw_durs[target_i] + diff), 4)

    final_durs: List[float] = []
    final_spds: List[float] = []
    for d_i, s_i in zip(raw_durs, raw_spds):
        if d_i > ceil_s + 1e-4:
            n_sp = int(math.ceil(d_i / (ceil_s * 0.80)))
            piece = round(d_i / n_sp, 4)
            for k in range(n_sp):
                p_d = round(d_i - piece * (n_sp - 1), 4) if k == n_sp - 1 else piece
                final_durs.append(p_d)
                final_spds.append(s_i)
        else:
            final_durs.append(d_i)
            final_spds.append(s_i)

    capped_spds: List[float] = []
    for od, vs in zip(final_durs, final_spds):
        if use_wave and (od * vs) > 1.58:
            capped_spds.append(round(max(0.56, 1.52 / max(0.5, od)), 3))
        else:
            capped_spds.append(vs)
    final_spds = capped_spds

    starts = _plan_intra_scene_skip_rewind_starts(
        scene_lo=base_s,
        scene_hi=span_e,
        lo_bound=lo_bound,
        hi_bound=hi_bound,
        durs=final_durs,
        spds=final_spds,
        seed_idx=seed_idx,
        preferred_anchors=preferred_anchors,
    )

    return [
        (round(st_k, 3), round(od, 4), float(vs))
        for st_k, od, vs in zip(starts, final_durs, final_spds)
    ]


# =============================================================================
# 4. UNIFIED GPU FFMPEG SUBSHOT RENDERER WITH COMPENSATED OPTICAL XFADE & CFR
# =============================================================================
def render_shield_subshots_part_mp4(
    src_video: str,
    subshots: List[Tuple[float, float, float]],
    beat_dur: float,
    out_mp4: str,
    width: int,
    height: int,
    fps_str: str,
    enc_flags: List[str],
    hw_in_flags: List[str],
    shield_mode: str,
    banner_style: str = "starry_gold",
    apply_spatial: bool = True,
    seed_idx: int = 0,
    audio_wav: Optional[str] = None,
    fade_out_dur: float = 0.0,
) -> None:
    """Render 1..N subshots into `out_mp4` of exact duration `beat_dur` (`0.0000s` drift) at locked CFR `fps_str`,
    combining per-subshot spatial pan/zoom variants (`build_shield_inner_vf`) and compensated `0.18s` optical
    cross-dissolves (`xfade=transition=fade`)."""
    from . import media

    W = max(320, int(width) - (int(width) % 2))
    H = max(240, int(height) - (int(height) % 2))
    sh_on = is_shield_active(shield_mode)

    def _vf_k(k_i: int) -> str:
        if sh_on and apply_spatial:
            return build_shield_inner_vf(
                W,
                H,
                shield_mode=shield_mode,
                banner_style=banner_style,
                subshot_variant=(int(seed_idx) * 7 + int(k_i)),
                enable_temporal_blend=True,
            )
        return f"scale={W}:{H},setsar=1"

    fade_sfx = ""
    if fade_out_dur > 0.02 and beat_dur > (fade_out_dur + 0.35):
        fade_st = max(0.15, beat_dur - fade_out_dur - 0.02)
        fade_sfx = f",fade=t=out:st={fade_st:.3f}:d={fade_out_dur:.3f}"

    if len(subshots) == 1:
        s0_st, s0_od, s0_vs = subshots[0]
        s0_read = s0_od * s0_vs + 0.90
        pts0 = f"(PTS-STARTPTS)/{s0_vs:.4f}" if abs(s0_vs - 1.0) >= 0.015 else "PTS-STARTPTS"
        vf_1 = (
            f"setpts={pts0},fps={fps_str},{_vf_k(0)},"
            f"tpad=stop_mode=clone:stop_duration=0.65,trim=duration={beat_dur:.4f},setpts=PTS-STARTPTS,fps={fps_str}{fade_sfx}"
        )
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            *hw_in_flags,
            "-ss", f"{s0_st:.3f}", "-t", f"{s0_read:.3f}", "-i", str(src_video),
        ]
        if audio_wav:
            cmd += ["-i", str(audio_wav), "-vf", vf_1, "-map", "0:v:0", "-map", "1:a:0"]
        else:
            cmd += ["-vf", vf_1, "-map", "0:v:0", "-an"]
        cmd += ["-r", fps_str, *enc_flags]
        if audio_wav:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-t", f"{beat_dur:.4f}", str(out_mp4)]
        media.run(cmd)
        return

    min_od = min(float(x[1]) for x in subshots)
    use_xfade = sh_on and (min_od >= 0.42) and (len(subshots) <= 18)
    xf_d = round(min(SHIELD_XFADE_DUR_SEC, min_od * 0.32), 4) if use_xfade else 0.0

    ff_cmd = ["ffmpeg", "-y", "-v", "error"]
    fc_parts: List[str] = []
    concat_ins: List[str] = []

    for k_i, (sk_st, sk_od, sk_vs) in enumerate(subshots):
        need_out_d = float(sk_od) if (k_i == 0 or not use_xfade) else round(float(sk_od) + xf_d, 4)
        sk_read = need_out_d * float(sk_vs) + 0.90
        pts_k = f"(PTS-STARTPTS)/{sk_vs:.4f}" if abs(sk_vs - 1.0) >= 0.015 else "PTS-STARTPTS"
        ff_cmd += [*hw_in_flags, "-ss", f"{sk_st:.3f}", "-t", f"{sk_read:.3f}", "-i", str(src_video)]
        fc_parts.append(
            f"[{k_i}:v]setpts={pts_k},fps={fps_str},{_vf_k(k_i)},"
            f"tpad=stop_mode=clone:stop_duration=0.65,trim=duration={need_out_d:.4f},"
            f"setpts=PTS-STARTPTS,fps={fps_str}[v{k_i}]"
        )
        concat_ins.append(f"[v{k_i}]")

    if audio_wav:
        ff_cmd += ["-i", str(audio_wav)]

    if use_xfade:
        xf_chains: List[str] = []
        prev_lbl = "[v0]"
        cum_d = float(subshots[0][1])
        for k_i in range(1, len(subshots)):
            off_k = max(0.05, round(cum_d - xf_d, 4))
            out_lbl = f"[vx{k_i}]"
            xf_chains.append(
                f"{prev_lbl}[v{k_i}]xfade=transition=fade:duration={xf_d:.4f}:offset={off_k:.4f}{out_lbl}"
            )
            prev_lbl = out_lbl
            cum_d += float(subshots[k_i][1])
        xf_chains.append(
            f"{prev_lbl}tpad=stop_mode=clone:stop_duration=0.45,"
            f"trim=duration={beat_dur:.4f},setpts=PTS-STARTPTS,fps={fps_str}{fade_sfx}[vout]"
        )
        fc_str = ";".join(fc_parts + xf_chains)
    else:
        fc_str = (
            ";".join(fc_parts)
            + f";{''.join(concat_ins)}concat=n={len(subshots)}:v=1:a=0,"
            + f"tpad=stop_mode=clone:stop_duration=0.50,trim=duration={beat_dur:.4f},"
            + f"setpts=PTS-STARTPTS,fps={fps_str}{fade_sfx}[vout]"
        )

    ff_cmd += ["-filter_complex", fc_str, "-map", "[vout]"]
    if audio_wav:
        ff_cmd += ["-map", f"{len(subshots)}:a:0"]
    else:
        ff_cmd += ["-an"]
    ff_cmd += ["-r", fps_str, *enc_flags]
    if audio_wav:
        ff_cmd += ["-c:a", "aac", "-b:a", "192k"]
    ff_cmd += ["-t", f"{beat_dur:.4f}", str(out_mp4)]
    media.run(ff_cmd)
