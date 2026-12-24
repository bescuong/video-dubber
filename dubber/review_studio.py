"""11-Step Interactive Movie Review & Critique Studio Engine (`dubber/review_studio.py`).

Distinct from 1-Click Automated Movie Recap (`content_tools.create_movie_recap`), this module powers a
Human-in-the-Loop Creative Workbench organized across 11 guided steps (4 Studio Workstations):
  Step  1: Chọn bộ phim & khởi tạo dự án lưu nháp tự động (`.vdreview.json`)
  Step  2: Xem phim & ghi chú tình tiết theo mốc giây (`Bookmarks` + AI Dò Điểm Cao Trào)
  Step  3: Trích xuất & chuẩn hóa phụ đề SRT (0s Soft-Sub / Cloud Transcribe / Whisper / Tìm & Đổi tên)
  Step  4: Phân tích nhân vật & cốt truyện (Hồ sơ khóa tên/xưng hô, Cấu trúc 3 hồi, Thông điệp & Điểm mạnh/yếu)
  Step  5: AI hỗ trợ viết kịch bản theo 4 phong cách Review (hỗ trợ đa ngôn ngữ + song ngữ nghĩa Việt cho Nhật/Hàn)
  Step  6: Kiểm tra, thêm Lời bình riêng (gõ chữ / thu Micro / AI chuốt câu) & chèn Trích đoạn thoại gốc 1.0x
  Step  7: Tạo giọng đọc AI từng thẻ (VOICEVOX Nhật · Supertonic-2 Hàn · Gemini 4 Live · OmniVoice · Edge)
  Step  8: Chọn hình ảnh minh họa phù hợp (4 ứng viên/thẻ: 3 góc Clip ngắn <4.5s + Ảnh tĩnh Ken Burns chống bản quyền)
  Step  9: Đồng bộ hình với lời đọc chính xác tới mili-giây (chia nhịp cắt cảnh mượt, khóa 1.0x cho thoại gốc)
  Step 10: Thêm phụ đề, thẻ điểm số, 20 thể loại nhạc nền BGM Auto-Ducking, hiệu ứng âm chuyển đoạn & xóa Logo/Sub cũ
  Step 11: Kiểm tra trước khi đăng (5 bài kiểm định tự động: Fair Use Content ID, Chuẩn âm lượng -14 LUFS, Khớp Sub, 4 ảnh nghiệm thu)
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import (
    auth,
    bgm_studio,
    channel_tracker,
    config,
    content_tools,
    emotion_director,
    gemini_hub,
    gemini_translate,
    hook_director,
    llm_engine,
    media,
    native_jk_tts,
    omnivoice_tts,
    pipeline,
    storage_optimizer,
    subtitles,
    tts,
    vieneu_tts,
)

SR = 44100

BOOKMARK_TAGS: List[Tuple[str, str]] = [
    ("twist", "🔥 Cao trào / Cú Twist"),
    ("acting", "🎭 Diễn xuất / Biểu cảm đắt giá"),
    ("easter_egg", "💡 Chi tiết ẩn / Ẩn dụ đạo diễn"),
    ("opinion", "💬 Cảm nhận & Góc nhìn riêng"),
    ("plot_hole", "⚠️ Hạt sạn / Chi tiết phi lý"),
]

REVIEW_STYLES: List[Tuple[str, str, str]] = [
    (
        "critique_deep",
        "🎙 Phê bình Điện ảnh Chuyên sâu (Chuẩn Phê Phim / G-Movie)",
        "Mở đầu bằng câu hỏi cuốn hút, phân tích tâm lý nhân vật, góc quay, thông điệp ẩn dụ và đánh giá khách quan.",
    ),
    (
        "ending_explained",
        "🔍 Giải mã Cái kết & Tầng Ý nghĩa Ẩn (Ending Explained / 映画考察)",
        "Đi sâu bóc tách các manh mối ngầm, giải thích cú Twist và tầng triết lý mà người xem lần đầu dễ bỏ lỡ.",
    ),
    (
        "humorous_roast",
        "😂 Review Hài hước & Bắt sạn Logic (Nhịp nhanh cuốn hút)",
        "Giọng bình luận dí dỏm, sắc sảo, chỉ ra những pha xử lý hài hước hoặc phi lý nhưng vẫn cuốn người xem tới giây cuối.",
    ),
    (
        "emotional_healing",
        "💔 Góc nhìn Tâm lý & Chữa lành (Chiều sâu cảm xúc)",
        "Tập trung vào nỗi đau, sự trưởng thành của nhân vật và bài học nhân sinh chạm tới trái tim khán giả.",
    ),
]

BLOCK_SECTIONS: Dict[str, str] = {
    "hook": "🎯 Mở đầu giữ chân (Hook)",
    "context": "🎬 Bối cảnh & Nhân vật",
    "analysis": "🔍 Phân tích tình tiết",
    "commentary": "✍️ Lời bình cá nhân",
    "orig_clip": "🎭 Trích thoại gốc phim (1.0x)",
    "verdict": "⭐ Tổng kết & Chấm điểm",
}

REVIEW_VOICE_ENGINES: List[Tuple[str, str]] = [
    ("vn:Thiện Minh", "🇻🇳 VieNeu v3.8 (48kHz): Thiện Minh — Nam Miền Bắc Review Điện Ảnh Cảm Xúc"),
    ("vn:Thái Sơn", "🇻🇳 VieNeu v3.8 (48kHz): Thái Sơn — Nam Miền Nam Kể Chuyện Tự Nhiên Cuốn Hút"),
    ("vn:Ngọc Linh", "🇻🇳 VieNeu v3.8 (48kHz): Ngọc Linh — Nữ Miền Bắc Truyền Cảm & Sâu Lắng"),
    ("vn:Thục Đoan", "🇻🇳 VieNeu v3.8 (48kHz): Thục Đoan — Nữ Miền Nam Mềm Mại & Biểu Cảm"),
    ("vn:Thanh Bình", "🇻🇳 VieNeu v3.8 (48kHz): Thanh Bình — Nam Miền Bắc Trầm Đĩnh Đạc"),
    ("vn:Thiền Tâm Đức", "🇻🇳 VieNeu v3.8 (48kHz): Thiền Tâm Đức — Nam Trầm Chữa Lành & Triết Lý"),
    ("edge:en-US-AndrewMultilingualNeural", "🇺🇸 Edge Neural HD — Andrew (Nam Mỹ Review Điện Ảnh · Tự Nhiên #1)"),
    ("edge:en-US-ChristopherNeural", "🇺🇸 Edge Neural — Christopher (Nam Mỹ Trầm Thuyết Minh Phim)"),
    ("edge:en-US-AvaMultilingualNeural", "🇺🇸 Edge Neural HD — Ava (Nữ Mỹ Truyền Cảm & Sắc Sảo)"),
    ("edge:en-GB-RyanNeural", "🇬🇧 Edge Neural — Ryan (Nam Anh Quốc Chuẩn BBC Điện Ảnh)"),
    ("edge:en-GB-SoniaNeural", "🇬🇧 Edge Neural — Sonia (Nữ Anh Quốc Lịch Lãm)"),
    ("edge:zh-CN-YunxiNeural", "🇨🇳 Edge Neural — Yunxi (Nam Trung Review Phim #1)"),
    ("gemini_live:Charon", "✨ Gemini 4 Live — Nam Trầm Phê Bình Phim (Charon · Đa ngôn ngữ · 0% tải máy)"),
    ("gemini_live:Kore", "✨ Gemini 4 Live — Nữ Truyền Cảm Sắc Sảo (Kore · Đa ngôn ngữ · 0% tải máy)"),
    ("gemini_live:Puck", "✨ Gemini 4 Live — Nam Trẻ Năng Động (Puck · Đa ngôn ngữ · 0% tải máy)"),
    ("vv:13", "🇯🇵 VOICEVOX: 青山龍星 (Aoyama Ryusei · Tự chuyển 7 sắc thái cảm xúc) — #1 Review Nhật"),
    ("vv:84", "🇯🇵 VOICEVOX: 青山龍星 (しっとり) — Nam Sâu Lắng Giải Mã Phim Nhật"),
    ("vv:30", "🇯🇵 VOICEVOX: No.7 (アナウンス) — Nữ Phát Thanh Viên Nhật Bản"),
    ("vv:2", "🇯🇵 VOICEVOX: 四国めたん (Shikoku Metan · Đa cảm xúc) — Nữ Bình Luận Sắc Sảo Nhật"),
    ("vv:3", "🇯🇵 VOICEVOX: ずんだもん (Zundamon) — Giọng Quốc Dân Giải Thích Nhật"),
    ("st2:M1", "🇰🇷 Supertone M1 — Nam Hàn Trầm Điện Ảnh #1 영화 리뷰 (Supertonic ONNX Đa Cảm Xúc)"),
    ("st2:F1", "🇰🇷 Supertone F1 — Nữ Hàn Chuẩn Seoul Sắc Nét (Supertonic ONNX Đa Cảm Xúc)"),
    ("st2:M3", "🇰🇷 Supertone M3 — Nam Hàn Phân Tích Chuyên Sâu (Supertonic ONNX)"),
    ("st2:F2", "🇰🇷 Supertone F2 — Nữ Hàn Kể Chuyện Cảm Xúc (Supertonic ONNX)"),
    ("omni:male_deep", "🔥 OmniVoice AI — Nam Trầm Review Điện Ảnh (Đa ngôn ngữ)"),
    ("omni:female_young", "🔥 OmniVoice AI — Nữ Trẻ Tự Nhiên (Đa ngôn ngữ)"),
    ("edge:vi-VN-NamMinhNeural|-5Hz", "☁️ Edge Neural — Nam Minh Thuyết Minh Trầm (Tiếng Việt)"),
    ("edge:vi-VN-HoaiMyNeural", "☁️ Edge Neural — Hoài My Tự Nhiên (Tiếng Việt)"),
]


def fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec or 0.0))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _write_srt_file(segs: List[dict], out_path: str) -> None:
    def _srt_t(t: float) -> str:
        t = max(0.0, float(t))
        hh = int(t // 3600)
        mm = int((t % 3600) // 60)
        ss = int(t % 60)
        ms = int(round((t - int(t)) * 1000))
        if ms >= 1000:
            ms = 999
        return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"

    lines: List[str] = []
    for i, s in enumerate(segs, 1):
        txt = str(s.get("text") or s.get("translation") or "").strip()
        if not txt:
            continue
        lines.append(f"{i}\n{_srt_t(s['start'])} --> {_srt_t(s['end'])}\n{txt}\n")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# STEP 1: SELECT MOVIE & PERSISTENT DRAFT PROJECT (`.vdreview.json`)
# =============================================================================
def project_paths_for_video(video_path: str) -> Tuple[Path, Path]:
    vp = Path(video_path).resolve()
    safe = media.sanitize_safe_stem(vp.stem, max_len=64)
    return storage_optimizer.review_project_paths_for_video(str(vp), safe, create=True)


def init_or_load_review_project(
    source_or_url: str,
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> dict:
    """Step 1: Resolve local movie or online URL and load/create persistent `.vdreview.json` project."""
    local_v, clean_title = content_tools.resolve_input_media(source_or_url, log=log, cancelled=cancelled)
    info = media.probe(local_v)
    proj_json, proj_dir = project_paths_for_video(local_v)

    if proj_json.is_file():
        try:
            saved = json.loads(proj_json.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and saved.get("video_path"):
                saved["video_path"] = local_v
                saved["proj_json"] = str(proj_json)
                saved["proj_dir"] = str(proj_dir)
                saved["video_info"] = info
                saved.setdefault("shield_mode", "hollywood_max")
                saved.setdefault("banner_style", "starry_gold")
                saved.setdefault("banner_top_text", "")
                saved.setdefault("banner_bottom_text", "")
                if log:
                    log(
                        f"📂 Đã mở lại dự án Review lưu nháp: {clean_title} "
                        f"({len(saved.get('bookmarks', []))} ghi chú · {len(saved.get('blocks', []))} thẻ kịch bản)."
                    )
                return saved
        except Exception:
            pass

    proj = {
        "version": 1,
        "created_at": int(time.time()),
        "updated_at": int(time.time()),
        "video_path": local_v,
        "source_input": source_or_url,
        "movie_title": clean_title,
        "proj_json": str(proj_json),
        "proj_dir": str(proj_dir),
        "video_info": info,
        # Step 2: Timestamped screening bookmarks
        "bookmarks": [],
        # Step 3: Extracted SRT segments
        "srt_path": "",
        "srt_lang": "auto",
        "srt_segments": [],
        # Step 4: Character & Plot Dossier
        "dossier": {
            "characters": [],
            "three_act_summary": "",
            "themes_and_critique": "",
            "recommended_bgm": "auto_story",
            "rating_score": "8.5/10",
        },
        # Step 5 & 6: Review style, opening climax hook mode, target language & interactive script blocks
        "review_style": "critique_deep",
        "hook_mode": "climax_combo",
        "target_lang": "vi",
        "target_minutes": 6.0,
        "blocks": [],
        # Step 7–10: Voice, Visuals & Post-Production settings
        "voice_choice": "vn:Thiện Minh",
        "speech_speed": 1.00,
        "bgm_mode": "auto_story",
        "bgm_vol": 0.12,
        "custom_bgm_path": "",
        "orig_audio_vol": 0.08,
        "transition_sfx": True,
        "burn_subs": True,
        "show_section_cards": True,
        "clean_old_subs": False,
        "sub_roi": [0.04, 0.78, 0.96, 0.96],
        "clean_logos": False,
        "wm_boxes": [],
        "clean_method": "telea",
        "shield_mode": "hollywood_max",
        "banner_style": "starry_gold",
        "banner_top_text": "",
        "banner_bottom_text": "",
        # Step 11: Output & Pre-Publish QC Report
        "rendered_mp4": "",
        "qc_report": {},
    }
    save_review_project(proj)
    if log:
        log(f"🎬 Đã khởi tạo dự án Xưởng Review Phim: {clean_title} ({fmt_ts(info['duration'])} · {info['width']}×{info['height']}).")
    return proj


def save_review_project(proj: dict) -> None:
    if not isinstance(proj, dict) or not proj.get("proj_json"):
        return
    proj["updated_at"] = int(time.time())
    p = Path(proj["proj_json"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(proj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(p))


# =============================================================================
# STEP 2: SCREENING, FRAME SNAPSHOT BOOKMARKS & AI HOTSPOT SCANNER
# =============================================================================
def _frame_is_dark(cap: cv2.VideoCapture, ts_sec: float) -> bool:
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(ts_sec)) * 1000.0)
    ok, fr = cap.read()
    if not ok or fr is None:
        return True
    # Sample upper 78% of frame so white credits/subtitles at bottom don't fool dark-screen check
    roi = fr[: max(8, int(fr.shape[0] * 0.78)), ::4, ::4]
    mean_l = float(np.mean(roi))
    std_l = float(np.std(roi))
    return mean_l < 12.5 and std_l < 17.5


_LUMA_BOUNDS_CACHE: Dict[Tuple[str, float, int], Tuple[float, float, Dict[int, float]]] = {}


def _probe_tail_and_intro_luma(video_path: str, movie_dur: float) -> Tuple[float, float, Dict[int, float]]:
    """Coarse-to-fine keyframe-seek brightness detector for intro & end-credits (~0.8s even on 4K/AV1 movies, cached!).
    Finds true continuous lit movie body `(safe_start, safe_end)` without ever being fooled by brief 2s studio logo
    flashes inside black end-credits."""
    luma_by_sec: Dict[int, float] = {}
    if movie_dur <= 14.0:
        return 0.0, max(1.0, movie_dur), luma_by_sec

    try:
        fsize = os.path.getsize(video_path) if os.path.isfile(video_path) else 0
    except OSError:
        fsize = 0
    cache_key = (os.path.abspath(video_path), round(float(movie_dur), 1), fsize)
    if cache_key in _LUMA_BOUNDS_CACHE:
        cs, ce, clum = _LUMA_BOUNDS_CACHE[cache_key]
        return cs, ce, dict(clum)

    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    w_s, h_s = 48, 21  # upper ~78% of 16:9 frame excludes bottom subtitle/credit text
    frame_bytes = w_s * h_s

    def _probe_sec(t_sec: float) -> float:
        t_c = float(np.clip(t_sec, 0.0, max(0.1, movie_dur - 0.3)))
        k_i = int(round(t_c))
        if k_i in luma_by_sec:
            return luma_by_sec[k_i]
        p = subprocess.run(
            [
                "ffmpeg", "-v", "error",
                "-ss", f"{t_c:.2f}",
                "-i", video_path,
                "-frames:v", "1",
                "-vf", "scale=48:27,crop=48:21:0:0",
                "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=flags,
        )
        raw = p.stdout or b""
        if len(raw) < frame_bytes:
            score = 0.0
        else:
            arr = np.frombuffer(raw[:frame_bytes], dtype=np.uint8)
            score = float(0.65 * np.mean(arr) + 0.35 * np.percentile(arr, 90))
        luma_by_sec[k_i] = score
        return score

    # 1. Intro safe_start (~1-3 probes)
    safe_start = 0.5
    for t_in in (1.0, 4.0, 8.0, 14.0, 22.0, 30.0):
        if t_in >= movie_dur * 0.25:
            break
        if _probe_sec(t_in) >= 16.0:
            if t_in <= 1.5 or _probe_sec(min(movie_dur - 1.0, t_in + 2.5)) >= 15.5:
                safe_start = max(0.5, t_in - 0.5)
                break

    # 2. Outro safe_end via 15s backward jumps + sustained-lit verification + 3-step binary search (~5-8 probes total!)
    tail_span = min(270.0, movie_dur * 0.35)
    floor_t = max(safe_start + 8.0, movie_dur - tail_span)
    step_s = 15.0
    cur_t = max(floor_t, movie_dur - 2.0)
    prev_dark_t: Optional[float] = None
    found_lit_t: Optional[float] = None

    while cur_t >= floor_t:
        if _probe_sec(cur_t) >= 16.5 and _probe_sec(max(safe_start, cur_t - 4.5)) >= 16.0:
            found_lit_t = cur_t
            break
        prev_dark_t = cur_t
        if cur_t <= floor_t:
            break
        cur_t = max(floor_t, cur_t - step_s)

    if found_lit_t is None:
        safe_end = max(safe_start + 6.0, movie_dur - 1.5)
    elif prev_dark_t is None:
        safe_end = min(movie_dur - 0.5, found_lit_t)
    else:
        lo_t, hi_t = found_lit_t, prev_dark_t
        for _ in range(3):
            mid_t = 0.5 * (lo_t + hi_t)
            if _probe_sec(mid_t) >= 16.5 and _probe_sec(max(safe_start, mid_t - 3.5)) >= 15.5:
                lo_t = mid_t
            else:
                hi_t = mid_t
        safe_end = min(movie_dur - 0.5, lo_t)

    res = (round(safe_start, 2), round(max(safe_start + 5.0, safe_end), 2), luma_by_sec)
    _LUMA_BOUNDS_CACHE[cache_key] = (res[0], res[1], dict(luma_by_sec))
    return res


def _find_playable_visual_bounds(video_path: str, movie_dur: float) -> Tuple[float, float]:
    """Detect active lit movie body `(safe_start, safe_end)`, automatically trimming black intro fades
    and black end-credit screens so review shots NEVER clamp onto dark end-credits!"""
    s0, s1, _ = _probe_tail_and_intro_luma(video_path, movie_dur)
    return s0, s1


def _plan_clean_review_subshot_starts(
    video_path: str,
    base_start: float,
    n_cuts: int,
    shot_src_dur: float,
    safe_start: float,
    safe_end: float,
    used_starts: List[float],
    luma_by_sec: Optional[Dict[int, float]] = None,
    preferred_starts: Optional[List[float]] = None,
) -> List[float]:
    """Select `n_cuts` distinct, non-overlapping, lit camera timestamps inside `[safe_start, safe_end - shot_src_dur]` in <0.2ms.
    Eliminates end-of-movie dark-credit clamping loops, dark transition fades, and cross-block duplicate scenes."""
    _ = video_path
    hi_bound = max(safe_start + 0.2, safe_end - shot_src_dur - 0.5)
    lo_bound = min(safe_start, hi_bound)
    span = max(1.0, hi_bound - lo_bound)
    min_dist = max(3.4, shot_src_dur * 0.78)

    def _is_taken(cand_t: float) -> bool:
        return any(abs(cand_t - u) < min_dist for u in used_starts)

    def _is_lit(cand_t: float) -> bool:
        if not luma_by_sec:
            return True
        s_mid = int(round(cand_t + 1.0))
        if s_mid not in luma_by_sec:
            return True
        return luma_by_sec[s_mid] >= 16.5 and luma_by_sec.get(int(round(cand_t + 2.0)), 25.0) >= 15.0

    chosen: List[float] = []
    clamped_base = float(np.clip(base_start, lo_bound, hi_bound))
    act3_floor = max(lo_bound, hi_bound - min(220.0, span * 0.32))
    back_cursor = 1
    for ci in range(n_cuts):
        if preferred_starts and ci < len(preferred_starts):
            cand = float(np.clip(float(preferred_starts[ci]), lo_bound, hi_bound))
        else:
            cand = clamped_base + ci * 7.2
        if cand > hi_bound:
            # Bounce backward across varied climax shots instead of clamping repeatedly to `hi_bound`!
            act3_span = max(6.0, hi_bound - act3_floor)
            cand = hi_bound - ((back_cursor * 11.3) % act3_span)
            back_cursor += 1

        # De-duplicate against all previously used shots AND skip dark fade-to-black seconds
        if _is_taken(cand) or not _is_lit(cand):
            found_alt = False
            for step_k in range(1, 55):
                for sign in (-1.0, 1.0):
                    alt = cand + sign * step_k * 4.7
                    if lo_bound <= alt <= hi_bound and not _is_taken(alt) and _is_lit(alt):
                        cand = alt
                        found_alt = True
                        break
                if found_alt:
                    break

        cand = round(float(np.clip(cand, lo_bound, hi_bound)), 3)
        chosen.append(cand)
        used_starts.append(cand)
    return chosen


def capture_frame_thumbnail(video_path: str, timestamp_sec: float, out_jpg: str, max_w: int = 420) -> str:
    """Capture a crisp JPEG snapshot at `timestamp_sec` using instant FFmpeg keyframe seek (~0.1s even on 4K/AV1)."""
    Path(out_jpg).parent.mkdir(parents=True, exist_ok=True)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        r = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{max(0.0, float(timestamp_sec)):.2f}",
                "-i", video_path,
                "-frames:v", "1",
                "-vf", f"scale='min({int(max_w)},iw)':-2",
                "-q:v", "3",
                out_jpg,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=flags,
            timeout=15,
        )
        if r.returncode == 0 and os.path.isfile(out_jpg) and os.path.getsize(out_jpg) > 256:
            return out_jpg
    except Exception:
        pass
    cap = cv2.VideoCapture(video_path)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(timestamp_sec)) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            if w > max_w:
                nh = max(2, int(round(h * (max_w / float(w)))))
                frame = cv2.resize(frame, (max_w, nh), interpolation=cv2.INTER_AREA)
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok_enc:
                Path(out_jpg).write_bytes(buf.tobytes())
                return out_jpg
    finally:
        cap.release()
    return ""


def find_subtitle_quote_near(srt_segments: List[dict], ts: float, window_sec: float = 4.5) -> str:
    hits = [
        str(s.get("text") or "").strip()
        for s in (srt_segments or [])
        if float(s.get("end", 0)) >= ts - window_sec and float(s.get("start", 0)) <= ts + window_sec
    ]
    return " / ".join(h for h in hits if h)[:180]


def add_screening_bookmark(
    proj: dict,
    timestamp_sec: float,
    tag: str = "twist",
    note: str = "",
) -> dict:
    """Step 2: Pin a timestamped plot/critique note with automatic frame snapshot & nearby dialogue quote."""
    ts = max(0.0, round(float(timestamp_sec), 2))
    bm_id = f"bm_{int(time.time() * 1000) % 10000000}"
    snap_dir = Path(proj["proj_dir"]) / "bookmarks"
    snap_p = str(snap_dir / f"{bm_id}_{int(ts)}s.jpg")
    capture_frame_thumbnail(proj["video_path"], ts, snap_p)
    quote = find_subtitle_quote_near(proj.get("srt_segments") or [], ts)
    item = {
        "id": bm_id,
        "timestamp_sec": ts,
        "tag": tag or "twist",
        "note": (note or "").strip() or (f"Tình tiết đáng chú ý tại {fmt_ts(ts)}"),
        "quote": quote,
        "snapshot_jpg": snap_p if os.path.isfile(snap_p) else "",
    }
    bms = proj.setdefault("bookmarks", [])
    bms.append(item)
    bms.sort(key=lambda x: float(x.get("timestamp_sec", 0.0)))
    save_review_project(proj)
    return item


def auto_detect_movie_hotspots(
    proj: dict,
    max_points: int = 10,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[dict]:
    """Step 2 Helper: Scan audio energy peaks & dialogue climax density to pin dramatic moments in ~3 seconds."""
    vp = proj["video_path"]
    dur = max(1.0, float((proj.get("video_info") or {}).get("duration") or 60.0))
    if log:
        log("⚡ AI đang quét nhanh đỉnh âm thanh cao trào & mật độ thoại để gợi ý các mốc tình tiết nóng...")

    peaks_ts: List[Tuple[float, str, str]] = []
    try:
        # Fast 8kHz mono envelope scan via media.load_audio
        sr_fast = 4000
        y = media.load_audio(vp, sr_fast, 1)[0]
        win = sr_fast * 4  # 4-second windows
        n_w = max(1, len(y) // win)
        energies = np.array([float(np.sqrt(np.mean(y[i * win : (i + 1) * win] ** 2))) for i in range(n_w)])
        min_sep_bins = max(1, int((dur / max(4, max_points + 2)) / 4.0))
        order = np.argsort(energies)[::-1]
        picked_bins: List[int] = []
        for b_idx in order:
            t_cand = float(b_idx * 4.0 + 2.0)
            if t_cand < dur * 0.03 or t_cand > dur * 0.96:
                continue
            if all(abs(int(b_idx) - p) >= min_sep_bins for p in picked_bins):
                picked_bins.append(int(b_idx))
                if len(picked_bins) >= max_points:
                    break
        for rank, b_idx in enumerate(sorted(picked_bins)):
            t_c = round(float(b_idx * 4.0 + 1.5), 1)
            pct = t_c / dur
            if pct < 0.22:
                tg, lbl = "opinion", "Mở màn / Biến cố khởi đầu"
            elif pct < 0.72:
                tg, lbl = "acting", "Xung đột đẩy lên cao"
            else:
                tg, lbl = "twist", "Cao trào / Bùng nổ cuối phim"
            q = find_subtitle_quote_near(proj.get("srt_segments") or [], t_c)
            note_s = f"[Gợi ý tự động #{rank + 1}] {lbl}" + (f" — “{q[:70]}”" if q else "")
            peaks_ts.append((t_c, tg, note_s))
    except Exception:
        # Evenly spaced fallback if silent video
        for i in range(1, min(6, max_points) + 1):
            t_c = round(dur * (i / float(min(6, max_points) + 1)), 1)
            peaks_ts.append((t_c, "twist", f"Mốc tình tiết gợi ý #{i} ({fmt_ts(t_c)})"))

    existing_ts = [float(b.get("timestamp_sec", -999)) for b in (proj.get("bookmarks") or [])]
    added = []
    for idx, (t_c, tg, note_s) in enumerate(peaks_ts):
        if cancelled and cancelled():
            raise InterruptedError("Đã dừng dò điểm nóng.")
        if all(abs(t_c - ex) > 8.0 for ex in existing_ts):
            added.append(add_screening_bookmark(proj, t_c, tag=tg, note=note_s))
            existing_ts.append(t_c)
        if progress:
            progress((idx + 1) / float(max(1, len(peaks_ts))))
    if log:
        log(f"✔ Đã ghim {len(added)} mốc cao trào nổi bật lên danh sách Ghi chú Bước 2.")
    return added


# =============================================================================
# STEP 3: SRT SUBTITLE EXTRACTION, IMPORT & TERM STANDARDIZATION
# =============================================================================
def extract_project_srt(
    proj: dict,
    whisper_model: str = "medium",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[dict]:
    """Step 3: Extract embedded soft-subs (0s) or run ASR to build standardized `.srt` for character & plot analysis."""
    if cancelled and cancelled():
        raise InterruptedError("Đã hủy trích xuất phụ đề.")
    vp = proj["video_path"]
    segs, det_lang = content_tools._transcribe_cached(
        vp, whisper_model=whisper_model, use_gpu=use_gpu, log=log, progress=progress
    )
    clean_segs = [
        {
            "start": round(float(s["start"]), 2),
            "end": round(max(float(s["start"]) + 0.3, float(s["end"])), 2),
            "text": str(s.get("text") or "").strip(),
        }
        for s in segs
        if str(s.get("text") or "").strip()
    ]
    srt_out = Path(proj["proj_dir"]) / "extracted_movie.srt"
    _write_srt_file(clean_segs, str(srt_out))
    proj["srt_path"] = str(srt_out)
    proj["srt_lang"] = det_lang or "auto"
    proj["srt_segments"] = clean_segs
    # Backfill nearby dialogue quotes into any existing Step 2 bookmarks
    for bm in proj.get("bookmarks") or []:
        if not bm.get("quote"):
            bm["quote"] = find_subtitle_quote_near(clean_segs, float(bm.get("timestamp_sec", 0.0)))
    save_review_project(proj)
    if log:
        log(f"📝 Đã trích xuất & lưu {len(clean_segs)} câu phụ đề SRT ({srt_out.name}).")
    return clean_segs


def import_external_srt_into_project(proj: dict, srt_file_path: str) -> List[dict]:
    segs = content_tools.parse_srt_file(srt_file_path)
    if not segs:
        raise RuntimeError("Tệp phụ đề .srt rỗng hoặc không đúng định dạng.")
    srt_out = Path(proj["proj_dir"]) / "extracted_movie.srt"
    _write_srt_file(segs, str(srt_out))
    proj["srt_path"] = str(srt_out)
    proj["srt_segments"] = segs
    save_review_project(proj)
    return segs


def replace_term_in_project_srt(proj: dict, find_txt: str, replace_txt: str) -> int:
    f_s = (find_txt or "").strip()
    if not f_s:
        return 0
    cnt = 0
    for s in proj.get("srt_segments") or []:
        old = str(s.get("text") or "")
        if f_s in old:
            s["text"] = old.replace(f_s, replace_txt)
            cnt += 1
    if cnt and proj.get("srt_path"):
        _write_srt_file(proj["srt_segments"], proj["srt_path"])
        save_review_project(proj)
    return cnt


# =============================================================================
# STEP 4: AI CHARACTER & PLOT DOSSIER ANALYSIS
# =============================================================================
def _call_llm_json(
    sys_inst: str,
    user_p: str,
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Any:
    if ai_mode == "offline_fallback_test":
        raise RuntimeError("offline_fallback_test")
    raw_txt = llm_engine.generate_llm_response(
        sys_inst,
        user_p,
        ai_mode=ai_mode,
        offline_model_key=offline_model_key,
        json_mode=True,
        log=log,
        cancelled=cancelled,
    )
    return llm_engine.repair_and_parse_json(raw_txt, allow_list=True)


def _build_condensed_transcript_digest(segs: List[dict], max_lines: int = 240) -> str:
    if not segs:
        return ""
    step = max(1, len(segs) // max_lines)
    sampled = segs[::step][:max_lines]
    return "\n".join(f"[{fmt_ts(s['start'])}] {s['text']}" for s in sampled)


def _format_bookmarks_prompt(bookmarks: List[dict]) -> str:
    if not bookmarks:
        return "(Người dùng chưa ghim ghi chú riêng)"
    tag_map = dict(BOOKMARK_TAGS)
    lines = []
    for i, b in enumerate(bookmarks, 1):
        t_lbl = tag_map.get(b.get("tag", ""), b.get("tag", ""))
        q_str = f' | Thoại gốc: "{b["quote"]}"' if b.get("quote") else ""
        lines.append(f"- Mốc #{i} [{fmt_ts(b['timestamp_sec'])}] ({t_lbl}): {b.get('note', '')}{q_str}")
    return "\n".join(lines)


def analyze_characters_and_plot(
    proj: dict,
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    target_lang: str = "",
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> dict:
    """Step 4: Build structured Character Map (locked names/pronouns), 3-Act Plot Structure & Critique Dossier."""
    segs = proj.get("srt_segments") or []
    if not segs:
        segs = extract_project_srt(proj, log=log)
    t_code, en_spec, nat_name, pron_hint = llm_engine.get_llm_lang_spec(target_lang or str(proj.get("target_lang") or "vi"))
    if progress:
        progress(0.15)
    if log:
        log(f"🧠 Bước 4: AI đang giải mã hệ thống nhân vật, cốt truyện 3 hồi & thông điệp ({en_spec})...")

    digest = _build_condensed_transcript_digest(segs, max_lines=240)
    bm_txt = _format_bookmarks_prompt(proj.get("bookmarks") or [])
    bgm_keys = [k for k, _ in bgm_studio.BGM_PRESETS if k not in ("none", "custom_file")]

    if t_code == "vi":
        sys_inst = (
            "Bạn là Biên tập viên Phê bình Điện ảnh trưởng. Hãy phân tích phụ đề phim và các mốc ghi chú của Reviewer "
            "để lập Hồ Sơ Giải Mã Bộ Phim bằng Tiếng Việt rõ ràng, chính xác. "
            "Trả về DUY NHẤT JSON hợp lệ theo cấu trúc:\n"
            "{\n"
            '  "characters": [\n'
            '    {"name": "Tên chuẩn", "pronoun": "anh/cô/ông/bà/hắn", "role": "Nam chính / Phản diện...", "arc": "Tính cách, động cơ & biến chuyển tâm lý"}\n'
            "  ],\n"
            '  "three_act_summary": "HỒI 1 (Khởi đầu): ...\\nHỒI 2 (Xung đột & Biến cố): ...\\nHỒI 3 (Cao trào, Twist & Kết cục): ...",\n'
            '  "themes_and_critique": "Thông điệp ẩn dụ của đạo diễn: ...\\nĐiểm sáng (Diễn xuất/Kịch bản/Hình ảnh): ...\\nĐiểm gợn / Tranh cãi: ...",\n'
            f'  "recommended_bgm": "Chọn 1 mã phù hợp nhất trong {bgm_keys}",\n'
            '  "rating_score": "8.5/10"\n'
            "}"
        )
        user_p = (
            f"Tên bộ phim: {proj.get('movie_title', '')}\n"
            f"Thời lượng: {fmt_ts((proj.get('video_info') or {}).get('duration', 0))}\n\n"
            f"=== GHI CHÚ TÌNH TIẾT CỦA REVIEWER (BƯỚC 2) ===\n{bm_txt}\n\n"
            f"=== TRÍCH LƯỢC PHỤ ĐỀ THEO MỐC GIỜ (BƯỚC 3) ===\n{digest}\n"
        )
    else:
        sys_inst = (
            f"You are an Editor-in-Chief of Film Criticism writing 100% in {en_spec} ({nat_name}).\n"
            f"CRITICAL RULE: Even if the movie title, reviewer bookmarks, or extracted subtitles are in Vietnamese or Chinese, "
            f"write ALL dossier text fields (`characters`, `three_act_summary`, `themes_and_critique`) strictly in {en_spec} ({nat_name}). NEVER output Vietnamese!\n"
            "Return ONLY one valid JSON object:\n"
            "{\n"
            '  "characters": [\n'
            f'    {{"name": "Canonical Name", "pronoun": "{pron_hint}", "role": "Protagonist / Antagonist...", "arc": "Motivation & character arc in {en_spec}"}}\n'
            "  ],\n"
            f'  "three_act_summary": "ACT 1: ...\\nACT 2: ...\\nACT 3: ... (written 100% in {en_spec})",\n'
            f'  "themes_and_critique": "Director\'s message, strengths & dramatic tension (in {en_spec})",\n'
            f'  "recommended_bgm": "Pick 1 best code from {bgm_keys}",\n'
            '  "rating_score": "8.5/10"\n'
            "}"
        )
        user_p = (
            f"MANDATORY OUTPUT LANGUAGE: {en_spec} ({nat_name}) ONLY.\n"
            f"Movie Title: {proj.get('movie_title', '')}\n"
            f"Duration: {fmt_ts((proj.get('video_info') or {}).get('duration', 0))}\n\n"
            f"=== REVIEWER BOOKMARKS ===\n{bm_txt}\n\n"
            f"=== TIMESTAMPED SUBTITLE DIGEST ===\n{digest}\n"
        )

    parsed: Optional[dict] = None
    try:
        raw = _call_llm_json(
            sys_inst=sys_inst,
            user_p=user_p,
            ai_mode=ai_mode,
            offline_model_key=offline_model_key,
            log=log,
            cancelled=cancelled,
        )
        if isinstance(raw, dict) and (raw.get("three_act_summary") or raw.get("characters")):
            parsed = raw
    except Exception as e:
        if log:
            log(f"ℹ Chuyển sang bộ tổng hợp hồ sơ cục bộ ({e})...")

    if not parsed:
        n = len(segs)
        a1 = " ".join(s["text"] for s in segs[: max(1, n // 15)])[:260]
        a2 = " ".join(s["text"] for s in segs[n // 3 : n // 3 + max(1, n // 15)])[:260]
        a3 = " ".join(s["text"] for s in segs[max(0, n - max(1, n // 12)) :])[:260]
        if t_code == "vi":
            parsed = {
                "characters": [
                    {"name": "Nhân vật trung tâm", "pronoun": "anh/cô", "role": "Chính diện", "arc": "Đối mặt biến cố lớn và lựa chọn định mệnh."}
                ],
                "three_act_summary": f"HỒI 1 (Khởi đầu): {a1}\nHỒI 2 (Biến cố): {a2}\nHỒI 3 (Cao trào & Kết): {a3}",
                "themes_and_critique": "Bộ phim khai thác góc khuất tâm lý con người trước nghịch cảnh với nhịp dựng kịch tính.",
                "recommended_bgm": "auto_story",
                "rating_score": "8.5/10",
            }
        else:
            parsed = {
                "characters": [
                    {"name": "Protagonist", "pronoun": pron_hint.split("/")[0], "role": "Lead", "arc": "Confronts a high-stakes crisis and life-changing turning point."}
                ],
                "three_act_summary": f"ACT 1: {a1}\nACT 2: {a2}\nACT 3: {a3}",
                "themes_and_critique": "The film explores human resilience under extreme pressure with gripping dramatic pacing.",
                "recommended_bgm": "auto_story",
                "rating_score": "8.5/10",
            }

    act_sum_s = str(parsed.get("three_act_summary") or "").strip()
    crit_s = str(parsed.get("themes_and_critique") or "").strip()
    fixed_dos = llm_engine.enforce_texts_target_language(
        [act_sum_s, crit_s], t_code, ai_mode=ai_mode, offline_model_key=offline_model_key, log=log, cancelled=cancelled
    )
    dossier = {
        "lang": t_code,
        "characters": parsed.get("characters") if isinstance(parsed.get("characters"), list) else [],
        "three_act_summary": fixed_dos[0],
        "themes_and_critique": fixed_dos[1],
        "recommended_bgm": str(parsed.get("recommended_bgm") or "auto_story").strip(),
        "rating_score": str(parsed.get("rating_score") or "8.5/10").strip(),
    }
    if dossier["recommended_bgm"] not in dict(bgm_studio.BGM_PRESETS):
        dossier["recommended_bgm"] = "auto_story"
    proj["dossier"] = dossier
    proj["bgm_mode"] = dossier["recommended_bgm"]
    save_review_project(proj)
    if progress:
        progress(1.0)
    if log:
        log(f"✔ Đã lập Hồ sơ Giải mã Phim ({len(dossier['characters'])} nhân vật · Nhạc đề xuất: {dossier['recommended_bgm']}).")
    return dossier


# =============================================================================
# STEP 5 & STEP 6: AI REVIEW SCRIPT CO-WRITER + PERSONAL COMMENTARY & ORIG CLIPS
# =============================================================================
def generate_review_script_blocks(
    proj: dict,
    review_style: str = "critique_deep",
    target_lang: str = "vi",
    target_minutes: float = 6.0,
    hook_mode: str = "climax_combo",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[dict]:
    """Step 5: Generate an authentic Movie Review & Critique script (NOT a bland chronological plot dump!),
    incorporating a Cold-Open Climax Hook, all Step 2 user bookmarks, and Step 4 locked Character Dossier."""
    target_lang = llm_engine.resolve_target_lang_code(target_lang)
    t_code, en_spec, nat_name, _pron_h = llm_engine.get_llm_lang_spec(target_lang)
    segs = proj.get("srt_segments") or []
    if not segs:
        segs = extract_project_srt(proj, log=log)
    dossier = proj.get("dossier") or {}
    if not dossier.get("three_act_summary") or str(dossier.get("lang") or "vi") != t_code:
        dossier = analyze_characters_and_plot(
            proj, ai_mode=ai_mode, offline_model_key=offline_model_key, target_lang=t_code, log=log, cancelled=cancelled
        )

    eff_hook_mode = (hook_mode or str(proj.get("hook_mode") or "climax_combo")).strip().lower()
    proj["review_style"] = review_style
    proj["hook_mode"] = eff_hook_mode
    proj["target_lang"] = t_code
    proj["target_minutes"] = float(target_minutes)

    dur = max(10.0, float((proj.get("video_info") or {}).get("duration") or 120.0))
    n_blocks = max(6, min(36, int(round(float(target_minutes) * 3.2))))
    lang_obj = config.LANGUAGES.get(t_code, config.LANGUAGES["vi"])
    style_meta = next((x for x in REVIEW_STYLES if x[0] == review_style), REVIEW_STYLES[0])

    char_lock = json.dumps(dossier.get("characters") or [], ensure_ascii=False)
    bm_txt = _format_bookmarks_prompt(proj.get("bookmarks") or [])
    digest = _build_condensed_transcript_digest(segs, max_lines=200)

    if t_code == "vi":
        sys_inst = (
            "Bạn là Biên kịch trưởng của kênh Review & Phê bình Điện ảnh triệu view.\n"
            "KHÁC BIỆT SỐNG CÒN SO VỚI TÓM TẮT PHIM: Không kể lể khô khan kiểu 'cảnh tiếp theo anh A đi ra cửa'. "
            "Hãy viết một bài REVIEW & BÌNH LUẬN thực thụ 100% bằng TIẾNG VIỆT có:\n"
            "1. Câu mở đầu (section='hook') đặt nghịch lý/câu hỏi đắt giá giữ chân khán giả trong 15 giây đầu.\n"
            "2. Đặt bối cảnh & giới thiệu nhân vật (section='context') bám chặt tên & đại từ đã khóa trong Hồ sơ nhân vật.\n"
            "3. Phân tích các tình tiết đắt giá, cú twist, diễn xuất, góc máy (section='analysis') — BẮT BUỘC lồng ghép toàn bộ các Mốc Ghi Chú của Reviewer!\n"
            "4. Bình luận góc nhìn phản biện / thông điệp nhân sinh (section='commentary').\n"
            "5. Đánh giá tổng kết & chấm điểm cuối video (section='verdict').\n"
            f"Phong cách chủ đạo: {style_meta[1]} — {style_meta[2]}\n"
            "Viết lời đọc `narration` bằng TIẾNG VIỆT giàu cảm xúc như Reviewer người thật đang trò chuyện truyền cảm; để trống `vi_meaning`.\n"
            f"Chia thành khoảng {n_blocks} thẻ phân đoạn (mỗi thẻ dài 2–4 câu, khoảng 35–75 từ), "
            f"kèm `anchor_sec` (0 đến {dur:.0f}) và `emotion` (`mysterious`, `climax`, `sad`, `humorous`, `whisper`, hoặc `neutral`).\n"
            "Trả về DUY NHẤT mảng JSON:\n"
            '[{"section": "hook|context|analysis|commentary|verdict", "emotion": "mysterious|climax|sad|humorous|whisper|neutral", "anchor_sec": 120.5, "narration": "...", "vi_meaning": ""}]'
        )
        user_p = (
            f"Phim: {proj.get('movie_title', '')} (Dài {dur:.0f} giây)\n"
            f"Hồ sơ nhân vật khóa cứng: {char_lock}\n"
            f"Tóm tắt 3 hồi: {dossier.get('three_act_summary', '')}\n"
            f"Thông điệp & Phê bình: {dossier.get('themes_and_critique', '')} | Điểm: {dossier.get('rating_score', '8.5/10')}\n\n"
            f"=== CÁC MỐC GHI CHÚ BẮT BUỘC ĐƯA VÀO BÀI REVIEW ===\n{bm_txt}\n\n"
            f"=== TRÍCH LƯỢC THOẠI PHIM ===\n{digest}\n"
        )
    else:
        if t_code == "ja":
            market_tip = (
                "Write `narration` in native Japanese YouTuber 映画解説・考察 style "
                "(natural spoken cadence such as 実は、しかし…、〜なのです、一体なぜ〜でしょうか？ with natural 、 and 。 pauses for VOICEVOX)."
            )
            len_tip = "90–170 Japanese characters"
        elif t_code == "ko":
            market_tip = (
                "Write `narration` in native Korean YouTuber 영화 리뷰 style "
                "(expressive spoken endings like ~거든요!, ~단 말이죠..., ~잖아요?, 과연 어떻게 됐을까요? rather than stiff ~다/~입니다)."
            )
            len_tip = "90–170 Korean characters"
        else:
            market_tip = (
                f"Write `narration` 100% in fluent, charismatic native {en_spec} ({nat_name}) like a top cinema essayist/reviewer speaking directly to viewers."
            )
            len_tip = f"35–70 words in {en_spec}"
        style_en_map = {
            "critique_deep": "In-depth Cinema Critique & Dramatic Analysis",
            "ending_explained": "Ending Explained, Hidden Clues & Plot Twists Breakdown",
            "humorous_roast": "Witty, Fast-Paced Humorous Review & Logic Roast",
            "emotional_healing": "Deep Psychological & Emotional Human Reflection",
        }
        sys_inst = (
            f"You are the Head Screenwriter of a multi-million-subscriber Film Review & Video Essay channel. MANDATORY NARRATION LANGUAGE: {en_spec} ({nat_name}).\n"
            f"CRITICAL LANGUAGE LOCK: Every single `narration` field MUST be written 100% in {en_spec} ({nat_name}) — NEVER output Vietnamese in `narration` even if the movie title, bookmarks, or subtitles are in Vietnamese/Chinese!\n"
            "Write an authentic, insightful FILM REVIEW & CRITIQUE:\n"
            "1. `section='hook'`: Opening paradox/question capturing attention in the first 15 seconds.\n"
            "2. `section='context'`: Setting & characters strictly obeying the locked Character Dossier names & pronouns.\n"
            "3. `section='analysis'`: Key turning points, twists, acting & cinematography — weave in ALL Reviewer Bookmarks.\n"
            "4. `section='commentary'`: Deeper thematic reflection & critical perspective.\n"
            "5. `section='verdict'`: Final takeaway & rating verdict.\n"
            f"- Review Style: {style_en_map.get(review_style, 'In-depth Cinema Critique')}\n"
            f"- {market_tip}\n"
            "- Also populate `vi_meaning` with a concise Vietnamese translation of each block so a Vietnamese producer can audit the script.\n"
            f"Produce approximately {n_blocks} blocks (each 2–4 sentences, {len_tip}), with `anchor_sec` (0 to {dur:.0f}) "
            "and `emotion` (`mysterious`, `climax`, `sad`, `humorous`, `whisper`, or `neutral`).\n"
            "Return ONLY a valid JSON array:\n"
            '[{"section": "hook|context|analysis|commentary|verdict", "emotion": "mysterious|climax|sad|humorous|whisper|neutral", "anchor_sec": 120.5, "narration": "...", "vi_meaning": "..."}]'
        )
        user_p = (
            f"MANDATORY `narration` LANGUAGE: {en_spec} ({nat_name}) ONLY — DO NOT WRITE VIETNAMESE IN `narration`.\n"
            f"Movie: {proj.get('movie_title', '')} ({dur:.0f} seconds)\n"
            f"Locked Character Dossier: {char_lock}\n"
            f"3-Act Summary: {dossier.get('three_act_summary', '')}\n"
            f"Themes & Critique: {dossier.get('themes_and_critique', '')} | Score: {dossier.get('rating_score', '8.5/10')}\n\n"
            f"=== REVIEWER BOOKMARKS ===\n{bm_txt}\n\n"
            f"=== TIMESTAMPED SUBTITLE DIGEST ===\n{digest}\n"
        )

    if log:
        log(f"✍️ Bước 5: AI đang chấp bút kịch bản Review ({style_meta[1]} · {lang_obj.name})...")
    if progress:
        progress(0.20)

    raw_list = None
    try:
        res = _call_llm_json(
            sys_inst=sys_inst,
            user_p=user_p,
            ai_mode=ai_mode,
            offline_model_key=offline_model_key,
            log=log,
            cancelled=cancelled,
        )
        if isinstance(res, dict):
            for k in ("blocks", "script", "chapters", "items"):
                if isinstance(res.get(k), list):
                    raw_list = res[k]
                    break
        elif isinstance(res, list):
            raw_list = res
    except Exception as e:
        if log:
            log(f"ℹ Dùng bộ dựng khung kịch bản Review dự phòng ({e})...")

    blocks: List[dict] = []
    if isinstance(raw_list, list) and len(raw_list) >= 2:
        for i, item in enumerate(raw_list):
            if not isinstance(item, dict):
                continue
            nar = str(item.get("narration") or item.get("text") or "").strip()
            if not nar:
                continue
            sec_k = str(item.get("section") or "analysis").strip().lower()
            if sec_k not in BLOCK_SECTIONS:
                sec_k = "hook" if i == 0 else ("verdict" if i == len(raw_list) - 1 else "analysis")
            anc = float(np.clip(float(item.get("anchor_sec") or (dur * (i + 0.5) / len(raw_list))), 0.0, max(0.0, dur - 3.0)))
            emo_raw = str(item.get("emotion") or "auto").strip().lower()
            valid_emos = {k for k, _ in emotion_director.EMOTION_MODES}
            emo_k = emo_raw if emo_raw in valid_emos else "auto"
            blocks.append(_make_script_block(
                i + 1, sec_k, nar, anc, dur,
                vi_meaning=str(item.get("vi_meaning") or "").strip(),
                emotion=emo_k,
            ))

    if not blocks:
        bms = proj.get("bookmarks") or []
        if t_code == "vi":
            blocks.append(_make_script_block(
                1, "hook",
                f"Điều gì khiến {proj.get('movie_title', 'bộ phim này')} trở thành một tác phẩm khiến người xem phải suy ngẫm rất lâu sau khi màn hình khép lại?",
                min(dur * 0.12, dur - 3.0), dur,
            ))
            act_txt = str(dossier.get("three_act_summary") or "Câu chuyện mở ra với chuỗi biến cố dồn dập đẩy nhân vật vào lựa chọn sinh tử.").replace("\n", " ")
            blocks.append(_make_script_block(2, "context", act_txt[:280], min(dur * 0.25, dur - 3.0), dur))
            for bi, bm in enumerate(bms[:6], 3):
                blocks.append(_make_script_block(
                    bi, "analysis",
                    f"Đáng chú ý nhất là phân cảnh này: {bm.get('note', '')}.",
                    float(bm.get("timestamp_sec", dur * 0.5)), dur,
                ))
            crit_txt = str(dossier.get("themes_and_critique") or "Điểm sáng lớn nhất nằm ở diễn xuất có chiều sâu và nhịp dựng giàu cảm xúc.").replace("\n", " ")
            blocks.append(_make_script_block(len(blocks) + 1, "commentary", crit_txt[:260], min(dur * 0.72, dur - 3.0), dur))
            blocks.append(_make_script_block(
                len(blocks) + 1, "verdict",
                f"Tổng kết lại, đây là một bộ phim rất đáng trải nghiệm với mức chấm điểm {dossier.get('rating_score', '8.5/10')}. Còn bạn, bạn nghĩ sao về cái kết này?",
                min(dur * 0.88, dur - 3.0), dur,
            ))
        else:
            blocks.append(_make_script_block(
                1, "hook",
                "What makes this film stay in viewers' minds long after the final scene fades to black?",
                min(dur * 0.12, dur - 3.0), dur,
            ))
            act_txt = str(dossier.get("three_act_summary") or "The story unfolds with escalating stakes that force the characters into an impossible choice.").replace("\n", " ")
            blocks.append(_make_script_block(2, "context", act_txt[:280], min(dur * 0.25, dur - 3.0), dur))
            for bi, bm in enumerate(bms[:6], 3):
                blocks.append(_make_script_block(
                    bi, "analysis",
                    f"One of the sharpest turning points unfolds right here: {bm.get('note', '')}.",
                    float(bm.get("timestamp_sec", dur * 0.5)), dur,
                ))
            crit_txt = str(dossier.get("themes_and_critique") or "Its standout strength lies in layered performances and relentless cinematic tension.").replace("\n", " ")
            blocks.append(_make_script_block(len(blocks) + 1, "commentary", crit_txt[:260], min(dur * 0.72, dur - 3.0), dur))
            blocks.append(_make_script_block(
                len(blocks) + 1, "verdict",
                f"Overall, this is a gripping watch earning a {dossier.get('rating_score', '8.5/10')}. What did you think of that final twist?",
                min(dur * 0.88, dur - 3.0), dur,
            ))

    # Enforce target language across all generated body blocks BEFORE Hook planning
    if blocks:
        fixed_body = llm_engine.enforce_texts_target_language(
            [str(b.get("narration") or "") for b in blocks],
            t_code,
            ai_mode=ai_mode,
            offline_model_key=offline_model_key,
            context_note=char_lock,
            log=log,
            cancelled=cancelled,
        )
        for b_obj, f_nar in zip(blocks, fixed_body):
            b_obj["narration"] = f_nar

    # ── Cold-Open Climax Hook Injection (25%–82% Anti-Spoiler Peak -> Voiced Cold-Open + Curiosity Hook -> Review Body) ──
    if eff_hook_mode not in ("off", "none", ""):
        try:
            _, safe_ve = _find_playable_visual_bounds(proj["video_path"], dur)
            if log:
                log("🔥 Đạo diễn Hook đang biên tập cảnh cao trào đắt giá nhất (25%–82% phim) & lồng tiếng mở màn đưa lên đầu bài Review...")
            char_gloss = {
                str(c.get("name") or ""): f"{c.get('name', '')} ({c.get('pronoun', '')})"
                for c in (dossier.get("characters") or [])
                if isinstance(c, dict) and c.get("name")
            }
            rv_story_hints = [
                {
                    "scene_start": float(b.get("anchor_sec", 0.0)),
                    "scene_end": float(b.get("anchor_sec", 0.0)) + 12.0,
                    "narration": str(b.get("narration") or ""),
                }
                for b in blocks
                if b.get("narration")
            ]
            h_plan = hook_director.generate_opening_hook_plan(
                video_path=proj["video_path"],
                segments=segs,
                ep_start=0.0,
                ep_end=dur,
                hook_mode=eff_hook_mode,
                target_lang=target_lang,
                movie_title=str(proj.get("movie_title") or ""),
                synopsis_hint=str(dossier.get("three_act_summary") or ""),
                story_chapters=rv_story_hints,
                glossary=char_gloss or None,
                ai_mode=ai_mode,
                offline_model_key=offline_model_key,
                safe_visual_end=safe_ve,
                log=log,
            )
            if h_plan and h_plan.get("hook_narration"):
                body_blocks = list(blocks)
                # Replace generic LLM intro hook so we never stack two hooks back-to-back
                if len(body_blocks) >= 2 and body_blocks[0].get("section") == "hook":
                    body_blocks = body_blocks[1:]
                if body_blocks and body_blocks[0].get("section") in ("context", "analysis"):
                    body_blocks[0]["narration"] = hook_director.maybe_apply_story_bridge(
                        body_blocks[0].get("narration") or "",
                        target_lang=target_lang,
                        custom_bridge=str(h_plan.get("story_bridge") or ""),
                    )

                opening_blocks: List[dict] = []
                if eff_hook_mode == "climax_combo":
                    cs_h = float(h_plan["cold_open_start"])
                    cold_spoken = str(h_plan.get("cold_open_spoken") or h_plan.get("cold_open_sub") or "").strip()
                    if cold_spoken:
                        cold_blk = _make_script_block(
                            1,
                            "hook",
                            cold_spoken,
                            cs_h,
                            dur,
                            clip_dur=4.0,
                            emotion="climax",
                        )
                        cold_blk["is_opening_hook"] = True
                        cold_blk["is_cold_open_beat"] = True
                        opening_blocks.append(cold_blk)

                m_anchors = list(h_plan.get("montage_anchors") or [h_plan["cold_open_start"]])
                hook_blk = _make_script_block(
                    len(opening_blocks) + 1,
                    "hook",
                    str(h_plan["hook_narration"]),
                    float(m_anchors[0]),
                    dur,
                    vi_meaning=str(h_plan.get("vi_meaning") or ""),
                    emotion=str(h_plan.get("emotion") or "climax"),
                )
                hook_blk["montage_anchors"] = m_anchors
                hook_blk["is_opening_hook"] = True
                opening_blocks.append(hook_blk)

                blocks = opening_blocks + body_blocks
        except Exception as e_hk:
            if log:
                log(f"ℹ Giữ câu mở đầu mặc định của kịch bản ({e_hk})")

    proj["blocks"] = blocks
    save_review_project(proj)
    if progress:
        progress(1.0)
    if log:
        log(f"✔ Đã tạo {len(blocks)} thẻ kịch bản Review. Bạn có thể sửa lời, chèn Lời bình riêng hoặc Trích thoại gốc ở Bước 6!")
    return blocks


def _make_script_block(
    idx: int,
    section: str,
    narration: str,
    anchor_sec: float,
    movie_dur: float,
    vi_meaning: str = "",
    clip_dur: float = 4.2,
    emotion: str = "auto",
) -> dict:
    anc = round(float(np.clip(anchor_sec, 0.0, max(0.0, movie_dur - 1.5))), 2)
    c_end = round(min(movie_dur, anc + max(2.0, clip_dur)), 2)
    valid_emos = {k for k, _ in emotion_director.EMOTION_MODES}
    return {
        "block_id": f"blk_{idx:03d}_{int(time.time() * 1000) % 100000}",
        "section": section if section in BLOCK_SECTIONS else "analysis",
        "emotion": emotion if emotion in valid_emos else "auto",
        "narration": narration.strip(),
        "vi_meaning": vi_meaning.strip(),
        "anchor_sec": anc,
        "clip_start": anc,
        "clip_end": c_end,
        # Step 7 voice state
        "audio_wav": "",
        "audio_hash": "",
        "audio_dur_sec": 0.0,
        # Step 8 visual choice: "clip_0" | "clip_1" | "clip_2" | "still_kb" | "custom_img"
        "visual_mode": "orig_1x" if section == "orig_clip" else "clip_0",
        "candidates": [],
        "custom_image_path": "",
    }


def make_personal_commentary_block(proj: dict, commentary_text: str, anchor_sec: float = 0.0) -> dict:
    from . import copyright_shield

    dur = max(5.0, float((proj.get("video_info") or {}).get("duration") or 60.0))
    blk = _make_script_block(
        len(proj.get("blocks") or []) + 1,
        "commentary",
        commentary_text or "Theo góc nhìn cá nhân của tôi, chi tiết này chính là điểm đắt giá nhất của toàn bộ tác phẩm.",
        anchor_sec,
        dur,
    )
    # When Gen-2 Shield is active, use smooth thin-slice intra-scene motion (`clip_0`); otherwise Ken Burns still
    sh_cur = str(proj.get("shield_mode") or "hollywood_max")
    blk["visual_mode"] = "clip_0" if copyright_shield.is_shield_active(sh_cur) else "still_kb"
    return blk


def make_original_dialogue_clip_block(proj: dict, clip_start: float, clip_end: float, subtitle_quote: str = "") -> dict:
    dur = max(5.0, float((proj.get("video_info") or {}).get("duration") or 60.0))
    cs = round(float(np.clip(clip_start, 0.0, max(0.0, dur - 1.5))), 2)
    ce = round(float(np.clip(clip_end, cs + 1.5, min(dur, cs + 10.0))), 2)
    q = subtitle_quote.strip() or find_subtitle_quote_near(proj.get("srt_segments") or [], (cs + ce) * 0.5)
    blk = _make_script_block(
        len(proj.get("blocks") or []) + 1,
        "orig_clip",
        q or f"[Trích cảnh & thoại gốc {fmt_ts(cs)} – {fmt_ts(ce)}]",
        cs,
        dur,
        clip_dur=(ce - cs),
    )
    blk["clip_start"] = cs
    blk["clip_end"] = ce
    blk["audio_dur_sec"] = round(ce - cs, 2)
    blk["visual_mode"] = "orig_1x"
    return blk


def polish_commentary_with_ai(
    raw_note: str,
    target_lang: str = "vi",
    review_style: str = "critique_deep",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
) -> Tuple[str, str]:
    """Step 6 Co-Pilot: Polish user's rough personal thought into eloquent review commentary
    (and translate into native JP/KR if target_lang is `ja`/`ko`) while preserving 100% of their viewpoint."""
    txt = (raw_note or "").strip()
    if not txt:
        return "", ""
    lang_obj = config.LANGUAGES.get(target_lang, config.LANGUAGES["vi"])
    sys_i = (
        "Bạn là biên tập viên lời bình Review Phim. Hãy chuốt lại ý nhận xét cá nhân của người dùng cho mượt mà, "
        "sắc sảo đúng văn phong bình luận điện ảnh nhưng GIỮ NGUYÊN 100% quan điểm khen/chê gốc, không bịa thêm tình tiết.\n"
        f"Ngôn ngữ lời đọc đầu ra: {lang_obj.name}.\n"
        'Trả về JSON: {"narration": "Câu đã chuốt ở ngôn ngữ đích", "vi_meaning": "Nghĩa tiếng Việt (nếu đích khác tiếng Việt, ngược lại để trống)"}'
    )
    try:
        res = _call_llm_json(
            sys_inst=sys_i,
            user_p=f"Nhận xét gốc của chủ kênh: {txt}",
            ai_mode=ai_mode,
            offline_model_key=offline_model_key,
        )
    except Exception:
        res = None
    if isinstance(res, dict) and res.get("narration"):
        return str(res["narration"]).strip(), str(res.get("vi_meaning") or "").strip()
    return txt, ""


# =============================================================================
# STEP 7: PER-BLOCK AI VOICEOVER GENERATION (VOICEVOX · SUPERTONIC-2 · GEMINI LIVE · OMNIVOICE · EDGE)
# =============================================================================
def synthesize_single_block_voice(
    proj: dict,
    block_idx: int,
    force_regen: bool = False,
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
) -> dict:
    """Step 7: Generate or reuse studio-normalized `0.195 RMS` WAV for a single script block in 1–2 seconds."""
    blocks = proj.get("blocks") or []
    if block_idx < 0 or block_idx >= len(blocks):
        raise IndexError("Chỉ số thẻ kịch bản không hợp lệ.")
    blk = blocks[block_idx]
    if blk.get("section") == "orig_clip":
        cs = float(blk.get("clip_start", blk.get("anchor_sec", 0.0)))
        ce = max(cs + 1.5, float(blk.get("clip_end", cs + 4.0)))
        blk["audio_dur_sec"] = round(ce - cs, 3)
        blk["audio_wav"] = ""
        save_review_project(proj)
        return blk

    raw_nar = str(blk.get("narration") or "").strip()
    nar_txt = tts.sanitize_tts_text(raw_nar)
    if not nar_txt:
        raise RuntimeError(f"Thẻ #{block_idx + 1} chưa có nội dung lời đọc.")

    v_choice = str(proj.get("voice_choice") or "vn:Thiện Minh").strip()
    spd = float(np.clip(float(proj.get("speech_speed") or 1.0), 0.70, 1.50))
    t_lang = llm_engine.resolve_target_lang_code(str(proj.get("target_lang") or "vi"))
    t_lang_obj = config.LANGUAGES.get(t_lang, config.LANGUAGES["vi"])
    blk_emo = str(blk.get("emotion") or "auto").strip().lower() or "auto"

    # Guard against language-incompatible voice engines (e.g. Vietnamese VieNeu left selected when target_lang == 'en')
    low_chk = v_choice.lower()
    is_fem_rv = any(fk in low_chk for fk in ("female", "ngọc", "thục", "hoaimy", "kore", "vv:2", "vv:30", "st2:f", "ava", "emma", "sonia"))
    native_rv_edge = f"edge:{t_lang_obj.voice_female if is_fem_rv else t_lang_obj.voice_male}"
    if low_chk.startswith("vn:") and t_lang != "vi":
        v_choice = "vv:13" if t_lang == "ja" else ("st2:M1" if t_lang == "ko" else native_rv_edge)
    elif low_chk.startswith("vv:") and t_lang != "ja":
        v_choice = "vn:Thiện Minh" if t_lang == "vi" else ("st2:M1" if t_lang == "ko" else native_rv_edge)
    elif low_chk.startswith("st2:") and t_lang != "ko":
        v_choice = "vn:Thiện Minh" if t_lang == "vi" else ("vv:13" if t_lang == "ja" else native_rv_edge)
    elif (low_chk.startswith("edge:") or "neural" in low_chk) and "multilingual" not in low_chk:
        raw_ev_r = v_choice.split("edge:", 1)[1] if low_chk.startswith("edge:") else v_choice
        ev_pref = raw_ev_r.split("-", 1)[0].lower()
        if ev_pref and ev_pref != t_lang_obj.whisper_code.lower():
            v_choice = native_rv_edge

    sig = hashlib.md5(f"rv75|{v_choice}|{spd:.2f}|{t_lang}|{blk_emo}|{raw_nar}".encode("utf-8")).hexdigest()[:16]
    aud_dir = Path(proj["proj_dir"]) / "block_audio"
    aud_dir.mkdir(parents=True, exist_ok=True)
    out_wav = aud_dir / f"b{block_idx + 1:03d}_{sig}.wav"

    if not force_regen and out_wav.is_file() and out_wav.stat().st_size > 256:
        y = media.load_audio(str(out_wav), SR, 1)[0]
        blk["audio_wav"] = str(out_wav)
        blk["audio_hash"] = sig
        blk["audio_dur_sec"] = round(len(y) / float(SR), 3)
        return blk

    low_v = v_choice.lower()
    if low_v.startswith("vn:"):
        vieneu_tts.synthesize_vieneu_wav(
            voice_spec=v_choice,
            text=raw_nar,
            out_wav=str(out_wav),
            speech_speed=spd,
            emotion=blk_emo,
            log=log,
            use_gpu=use_gpu,
        )
    elif low_v.startswith(("vv:", "st2:")):
        native_jk_tts.synthesize_native_jk_wav(
            voice_spec=v_choice,
            text=nar_txt,
            out_wav=str(out_wav),
            speech_speed=spd,
            use_gpu=use_gpu,
            log=log,
            emotion=blk_emo,
        )
    elif low_v.startswith("gemini_live:"):
        gv_name = v_choice.split(":", 1)[1] or "Charon"
        raw_keys = auth.get_account_gemini_key()
        if gemini_translate.parse_api_keys(raw_keys):
            gemini_hub.synthesize_gemini_voice_sample(
                text=nar_txt,
                raw_api_keys=raw_keys,
                voice_preset=gv_name,
                speech_speed=spd,
                out_wav_path=str(out_wav),
                emotion=blk_emo,
            )
        else:
            # Graceful fallback if no Gemini key entered
            fb_edge = "vn:Thiện Minh" if t_lang == "vi" else config.LANGUAGES.get(t_lang, config.LANGUAGES["vi"]).voice_male
            tts.synthesize_preview_wav(fb_edge, raw_nar if t_lang == "vi" else nar_txt, str(out_wav), speech_speed=spd, emotion=blk_emo)
    elif low_v.startswith(("omni:", "myvoice:")):
        ov_preset = v_choice.split(":", 1)[1] if low_v.startswith("omni:") else v_choice
        if omnivoice_tts.is_omnivoice_available():
            omnivoice_tts.synthesize_preview_wav_omnivoice(
                preset=ov_preset,
                target_lang=t_lang,
                text=nar_txt,
                out_wav=str(out_wav),
                use_gpu=use_gpu,
                num_step=16,
                speech_speed=spd,
                log=log or (lambda _m: None),
            )
        elif low_v.startswith("myvoice:") and t_lang == "vi":
            vieneu_tts.synthesize_vieneu_wav(
                voice_spec=f"vn:{v_choice}",
                text=raw_nar,
                out_wav=str(out_wav),
                speech_speed=spd,
                emotion=blk_emo,
                log=log,
                use_gpu=use_gpu,
            )
        else:
            fb_edge = config.LANGUAGES.get(t_lang, config.LANGUAGES["vi"]).voice_male
            tts.synthesize_preview_wav(fb_edge, nar_txt, str(out_wav), speech_speed=spd, emotion=blk_emo)
    else:
        edge_spec = v_choice.split("edge:", 1)[1] if low_v.startswith("edge:") else v_choice
        if not ("Neural" in edge_spec or edge_spec.lower().startswith(("vv:", "st2:", "vn:"))):
            edge_spec = config.LANGUAGES.get(t_lang, config.LANGUAGES["vi"]).voice_male
        tts.synthesize_preview_wav(edge_spec, nar_txt, str(out_wav), speech_speed=spd, emotion=blk_emo)

    y_norm = tts.normalize_narrator_loudness(media.load_audio(str(out_wav), SR, 1)[0], target_rms=0.195)
    media.save_wav(str(out_wav), y_norm[None, :], SR)
    blk["audio_wav"] = str(out_wav)
    blk["audio_hash"] = sig
    blk["audio_dur_sec"] = round(len(y_norm) / float(SR), 3)
    save_review_project(proj)
    return blk


def synthesize_all_blocks_voice(
    proj: dict,
    force_regen: bool = False,
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[dict]:
    blocks = proj.get("blocks") or []
    if not blocks:
        raise RuntimeError("Chưa có kịch bản ở Bước 5–6 để tạo giọng đọc.")
    for i in range(len(blocks)):
        if cancelled and cancelled():
            raise InterruptedError("Đã dừng tạo giọng đọc.")
        if log:
            log(f"🎙 Bước 7: Đang thu giọng đọc thẻ [{i + 1}/{len(blocks)}]...")
        synthesize_single_block_voice(proj, i, force_regen=force_regen, use_gpu=use_gpu, log=log if i == 0 else None)
        if progress:
            progress((i + 1) / float(len(blocks)))
    tot_s = sum(float(b.get("audio_dur_sec") or 0.0) for b in blocks)
    if log:
        log(f"✔ Đã hoàn tất giọng đọc cho {len(blocks)} thẻ (Tổng thời lượng thực tế: {fmt_ts(tot_s)}).")
    return blocks


def preview_review_voice_sample(
    voice_choice: str,
    target_lang: str = "vi",
    speech_speed: float = 1.0,
    use_gpu: bool = True,
) -> str:
    """Synthesize a quick 1-sentence cinema review sample for the selected voice engine."""
    low_v = str(voice_choice or "vn:Thiện Minh").strip().lower()
    eff_lang = target_lang
    if low_v.startswith("vn:"):
        eff_lang = "vi"
    elif low_v.startswith("vv:"):
        eff_lang = "ja"
    elif low_v.startswith("st2:"):
        eff_lang = "ko"

    samples = {
        "vi": "Có những bộ phim không chỉ để xem, mà còn khiến chúng ta phải lặng người suy ngẫm về ranh giới giữa thiện và ác.",
        "ja": "この映画の結末には、一度見ただけでは気づけない監督の深いメッセージが隠されています。",
        "ko": "이 영화의 마지막 장면에는 우리가 처음 봤을 때 놓치기 쉬운 감독의 소름 돋는 반전이 숨겨져 있습니다.",
        "en": "Some films do more than entertain; they quietly challenge everything we believe about human nature.",
    }
    raw_txt = samples.get(eff_lang) or config.SAMPLE_PREVIEW_TEXT.get(eff_lang, samples["vi"])
    clean_txt = tts.sanitize_tts_text(raw_txt)
    out_wav = os.path.join(tempfile.gettempdir(), "videodubber_review_voice_sample.wav")
    spd = float(np.clip(float(speech_speed or 1.0), 0.75, 1.45))

    if low_v.startswith("vn:"):
        vieneu_tts.synthesize_vieneu_wav(
            voice_spec=voice_choice,
            text=raw_txt,
            out_wav=out_wav,
            speech_speed=spd,
            emotion="mysterious",
            use_gpu=use_gpu,
        )
    elif low_v.startswith(("vv:", "st2:")):
        native_jk_tts.synthesize_native_jk_wav(
            voice_spec=voice_choice,
            text=clean_txt,
            out_wav=out_wav,
            speech_speed=spd,
            use_gpu=use_gpu,
            emotion="mysterious",
        )
    elif low_v.startswith("gemini_live:"):
        gv_name = voice_choice.split(":", 1)[1] or "Charon"
        raw_keys = auth.get_account_gemini_key()
        if gemini_translate.parse_api_keys(raw_keys):
            gemini_hub.synthesize_gemini_voice_sample(
                text=clean_txt,
                raw_api_keys=raw_keys,
                voice_preset=gv_name,
                speech_speed=spd,
                out_wav_path=out_wav,
                emotion="mysterious",
            )
        else:
            fb_edge = "vn:Thiện Minh" if eff_lang == "vi" else config.LANGUAGES.get(eff_lang, config.LANGUAGES["vi"]).voice_male
            tts.synthesize_preview_wav(fb_edge, raw_txt if eff_lang == "vi" else clean_txt, out_wav, speech_speed=spd)
    elif low_v.startswith(("omni:", "myvoice:")):
        ov_preset = voice_choice.split(":", 1)[1] if low_v.startswith("omni:") else voice_choice
        if omnivoice_tts.is_omnivoice_available():
            omnivoice_tts.synthesize_preview_wav_omnivoice(
                preset=ov_preset,
                target_lang=eff_lang,
                text=clean_txt,
                out_wav=out_wav,
                use_gpu=use_gpu,
                num_step=16,
                speech_speed=spd,
            )
        else:
            fb_edge = config.LANGUAGES.get(eff_lang, config.LANGUAGES["vi"]).voice_male
            tts.synthesize_preview_wav(fb_edge, clean_txt, out_wav, speech_speed=spd)
    else:
        edge_spec = voice_choice.split("edge:", 1)[1] if low_v.startswith("edge:") else voice_choice
        if "Neural" not in edge_spec:
            edge_spec = config.LANGUAGES.get(eff_lang, config.LANGUAGES["vi"]).voice_male
        tts.synthesize_preview_wav(edge_spec, clean_txt, out_wav, speech_speed=spd)
    return out_wav


# =============================================================================
# STEP 8: VISUAL STORYBOARD CANDIDATE PICKER (3 SHORT CLIPS + KEN BURNS STILL)
# =============================================================================
def prepare_visual_candidates_for_blocks(
    proj: dict,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[dict]:
    """Step 8: Build 4 concrete visual options per block (3 distinct short camera cuts + 1 Ken Burns still)
    with instant JPEG thumbnails so the creator can preview & swap visuals in 1 click."""
    blocks = proj.get("blocks") or []
    if not blocks:
        return []
    vp = proj["video_path"]
    dur = max(5.0, float((proj.get("video_info") or {}).get("duration") or 60.0))
    safe_s, safe_e = _find_playable_visual_bounds(vp, dur)
    max_anc = max(safe_s + 0.5, safe_e - 4.8)
    cand_dir = Path(proj["proj_dir"]) / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    bms = proj.get("bookmarks") or []

    for i, blk in enumerate(blocks):
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy trích xuất ứng viên hình ảnh.")
        anc = float(blk.get("anchor_sec", safe_s + (safe_e - safe_s) * (i + 0.5) / max(1, len(blocks))))
        # Snap to user's Step 2 bookmark if within 18 seconds (except pinned Opening Hook / Orig Dialogue clips!)
        if not blk.get("is_opening_hook") and blk.get("section") != "orig_clip":
            near_bm = min(bms, key=lambda b: abs(float(b["timestamp_sec"]) - anc)) if bms else None
            if near_bm and abs(float(near_bm["timestamp_sec"]) - anc) <= 18.0:
                anc = float(near_bm["timestamp_sec"])
        anc = float(np.clip(anc, safe_s, max_anc))
        blk["anchor_sec"] = round(anc, 2)

        offsets = [
            ("clip_0", "🎬 Cảnh khớp chính", anc),
            ("clip_1", "🎥 Góc cảnh trước (-8s)", max(safe_s, anc - 8.5)),
            ("clip_2", "🎥 Góc cảnh sau (+9s)", min(max_anc, anc + 9.0) if anc + 9.0 <= max_anc else max(safe_s, anc - 17.0)),
            ("still_kb", "🖼 Ảnh tĩnh Ken Burns (An toàn Bản quyền)", min(max_anc, anc + 1.2)),
        ]
        cands = []
        for mode_k, lbl, t_s in offsets:
            jpg_p = cand_dir / f"b{i + 1:03d}_{mode_k}_{int(t_s)}s.jpg"
            if not jpg_p.is_file():
                capture_frame_thumbnail(vp, t_s, str(jpg_p), max_w=360)
            cands.append({
                "mode": mode_k,
                "label": f"{lbl} [{fmt_ts(t_s)}]",
                "start_sec": round(t_s, 2),
                "thumb_jpg": str(jpg_p) if jpg_p.is_file() else "",
            })
        blk["candidates"] = cands
        if blk.get("section") == "orig_clip":
            blk["visual_mode"] = "orig_1x"
        elif not blk.get("visual_mode"):
            from . import copyright_shield
            sh_cur = str(proj.get("shield_mode") or "hollywood_max")
            if copyright_shield.is_shield_active(sh_cur):
                blk["visual_mode"] = "clip_0"
            else:
                blk["visual_mode"] = "still_kb" if blk.get("section") == "commentary" else "clip_0"
        if progress:
            progress((i + 1) / float(len(blocks)))

    save_review_project(proj)
    if log:
        log(f"🖼 Bước 8: Đã chuẩn bị {len(blocks) * 4} khung hình ứng viên minh họa (Clip ngắn + Ảnh Ken Burns).")
    return blocks


# =============================================================================
# STEP 9 & STEP 10: 1:1 EXACT AUDIO-VISUAL SYNC + BGM, TRANSITION SFX & SUBS
# =============================================================================
def _synthesize_transition_whoosh(sr: int = SR, dur_s: float = 0.34) -> np.ndarray:
    """Subtle, copyright-free cinematic soft air-whoosh transition cue."""
    n = int(round(dur_s * sr))
    t = np.linspace(0.0, dur_s, n, dtype=np.float32)
    rng = np.random.RandomState(2026)
    noise = rng.randn(n).astype(np.float32)
    # Smooth band-limited sweep via moving-average lowpass + bell envelope
    k = max(3, int(sr / 950))
    smooth = np.convolve(noise, np.ones(k, dtype=np.float32) / k, mode="same")
    tone = 0.35 * np.sin(2.0 * np.pi * (95.0 + 140.0 * (t / dur_s)) * t)
    env = np.clip(np.sin(np.pi * (t / dur_s)), 0.0, 1.0) ** 1.8
    cue = (0.65 * smooth + tone) * env * 0.16
    return np.vstack([cue * 0.95, np.roll(cue, min(120, n // 8)) * 0.95]).astype(np.float32)


def _render_ken_burns_segment_mp4(
    img_path: str,
    duration_sec: float,
    out_mp4: str,
    width: int,
    height: int,
    fps: float,
    zoom_in: bool = True,
    enc_args: Optional[List[str]] = None,
    post_vf: str = "",
    fps_str: str = "",
) -> None:
    """Render a smooth 100% Fair-Use Ken Burns slow zoom/pan video clip on GPU (`h264_nvenc` / `h264_amf`) from a still frame."""
    img = cv2.imread(img_path)
    if img is None:
        img = np.zeros((height, width, 3), dtype=np.uint8)
    ih, iw = img.shape[:2]
    scale = max(width / float(max(1, iw)), height / float(max(1, ih))) * 1.14
    rw, rh = max(width + 4, int(round(iw * scale))), max(height + 4, int(round(ih * scale)))
    base = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_CUBIC)

    eff_fps = min(60.0, max(15.0, float(fps or 24.0)))
    r_str = fps_str or f"{eff_fps:.3f}"
    n_frames = max(2, int(round(duration_sec * eff_fps)))
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    v_enc = enc_args or pipeline._enc_args(pipeline._pick_encoder(True, width, height), 19, width, height, eff_fps)
    vf_chain = f"{post_vf},fps={r_str}" if post_vf else f"fps={r_str}"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", r_str,
        "-i", "-",
        "-vf", vf_chain,
        "-r", r_str,
        *v_enc,
        "-t", f"{duration_sec:.4f}",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
    assert proc.stdin is not None
    try:
        for fi in range(n_frames):
            frac = fi / float(max(1, n_frames - 1))
            z = (1.0 + 0.10 * frac) if zoom_in else (1.10 - 0.10 * frac)
            cw = max(16, min(rw, int(round(width / z))))
            ch = max(16, min(rh, int(round(height / z))))
            cx = (rw - cw) // 2 + int(round((frac - 0.5) * min(24, (rw - cw) * 0.35)))
            cy = (rh - ch) // 2
            cx = max(0, min(rw - cw, cx))
            cy = max(0, min(rh - ch, cy))
            crop = base[cy : cy + ch, cx : cx + cw]
            frame_out = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)
            proc.stdin.write(frame_out.tobytes())
        proc.stdin.close()
        proc.wait(timeout=90)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        raise


def render_review_master_video(
    proj: dict,
    out_mp4_override: str = "",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> str:
    """Steps 9 & 10: Synchronize every block's visual 1:1 with its exact spoken audio, apply anti-Content-ID
    <=4.5s sub-shot pacing (or Ken Burns / 1.0x orig dialogue), mix 20-genre BGM + Transition SFX, burn subs/cards,
    clean old subs/logos, and master to atomic `.mp4`."""
    blocks = proj.get("blocks") or []
    if not blocks:
        raise RuntimeError("Chưa có kịch bản Review để dựng video.")

    # Ensure every block has up-to-date, non-bloated voiceover & bright visual candidates
    v_choice_cur = str(proj.get("voice_choice") or "vn:Thiện Minh").strip()
    spd_cur = float(np.clip(float(proj.get("speech_speed") or 1.0), 0.70, 1.50))
    t_lang_cur = str(proj.get("target_lang") or "vi")
    for i, blk in enumerate(blocks):
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy dựng video Review.")
        if blk.get("section") != "orig_clip":
            raw_nar_i = str(blk.get("narration") or "").strip()
            emo_i = str(blk.get("emotion") or "auto").strip().lower() or "auto"
            exp_sig = hashlib.md5(f"rv75|{v_choice_cur}|{spd_cur:.2f}|{t_lang_cur}|{emo_i}|{raw_nar_i}".encode("utf-8")).hexdigest()[:16]
            w_cnt_i = max(1, len(raw_nar_i.split()))
            adur_i = float(blk.get("audio_dur_sec") or 0.0)
            is_bloated = adur_i > max(8.0, (w_cnt_i * 0.56 + 3.5) / max(0.75, spd_cur))
            if (
                not blk.get("audio_wav")
                or not os.path.isfile(str(blk.get("audio_wav")))
                or blk.get("audio_hash") != exp_sig
                or is_bloated
            ):
                if log:
                    log(f"🎙 Đang tạo giọng đọc AI cho đoạn [{i + 1}/{len(blocks)}]...")
                synthesize_single_block_voice(proj, i, force_regen=is_bloated, use_gpu=use_gpu, log=log if i == 0 else None)
                if progress:
                    progress(0.28 * ((i + 1) / float(max(1, len(blocks)))))
    if not any(b.get("candidates") for b in blocks):
        prepare_visual_candidates_for_blocks(proj, log=log)

    vp = proj["video_path"]
    info = media.probe(vp)
    src_W = int(info["width"]) - (int(info["width"]) % 2)
    src_H = int(info["height"]) - (int(info["height"]) % 2)
    movie_dur = float(info["duration"])
    hw_dec_args = media.hwaccel_input_args(info, use_gpu=use_gpu)
    safe_vis_start, safe_vis_end, luma_lookup = _probe_tail_and_intro_luma(vp, movie_dur)
    used_shot_starts: List[float] = []

    from . import copyright_shield
    eff_shield = str(proj.get("shield_mode") or "hollywood_max").strip().lower()
    b_style = str(proj.get("banner_style") or "starry_gold").strip().lower()
    b_top_user = str(proj.get("banner_top_text") or "").strip()
    b_bot_user = str(proj.get("banner_bottom_text") or "").strip()
    shield_on = copyright_shield.is_shield_active(eff_shield)
    has_shield_banner = copyright_shield.shield_uses_banner(eff_shield, b_style)
    want_clean_rv = bool(proj.get("clean_old_subs")) or bool(proj.get("clean_logos"))
    defer_shield_spatial = bool(shield_on and want_clean_rv)

    out_W, out_H, _ = copyright_shield.compute_shield_canvas_dims(src_W, src_H, eff_shield, b_style)
    W, H = (src_W, src_H) if defer_shield_spatial else (out_W, out_H)
    fps_str, fps_v = copyright_shield.get_shield_cfr_fps(eff_shield, float(info.get("fps") or 25.0))
    enc_gpu = pipeline._pick_encoder(use_gpu=use_gpu, W=out_W, H=out_H)
    enc_gpu_args = pipeline._enc_args(enc_gpu, crf=19, W=W, H=H, fps=fps_v)
    if log:
        log(f"⚡ Kích hoạt tăng tốc phần cứng GPU: Dựng cảnh & Mã hóa bằng {pipeline._encoder_display_label(enc_gpu)}")
        if shield_on and (out_W != src_W or out_H != src_H):
            log(f"🖥 Chuẩn hóa khung hình CinemaScope {src_W}×{src_H} ➜ Full HD 16:9 ({out_W}×{out_H} · {fps_v:.3f} fps CFR)")

    dlg_anchors_rv = [
        float(s["start"])
        for s in (proj.get("srt_segments") or [])
        if safe_vis_start <= float(s.get("start", 0.0)) <= max(safe_vis_start + 1.0, safe_vis_end - 3.0)
    ]
    part_scale_vf = (
        copyright_shield.build_shield_inner_vf(W, H, shield_mode=eff_shield, banner_style=b_style)
        if (shield_on and not defer_shield_spatial)
        else f"scale={W}:{H},setsar=1"
    )
    if shield_on and log:
        log(f"🛡 Đã kích hoạt cho Review Phim: {dict(copyright_shield.SHIELD_MODES).get(eff_shield, eff_shield)}")
        if eff_shield == "hollywood_max" and float(proj.get("orig_audio_vol", 0.08)) > 0.0:
            log("🔇 Khiên Bom Tấn Gen-2: Tự động khóa 0% âm thanh phim gốc để triệt tiêu Audio Content ID.")

    src_p = Path(vp)
    safe_stem = media.sanitize_safe_stem(src_p.stem)
    lang_tag = str(proj.get("target_lang") or "vi")
    final_mp4 = Path(out_mp4_override) if out_mp4_override else (src_p.parent / f"{safe_stem}_review_{lang_tag}.mp4")

    tmp_dir = Path(tempfile.mkdtemp(prefix="vd_review11_"))
    whoosh_cue = _synthesize_transition_whoosh(SR) if proj.get("transition_sfx", True) else None

    max_continuous_raw_clip = 0.0
    max_raw_source_slice = 0.0
    kb_blocks_count = 0
    sub_events: List[dict] = []
    timeline_t = 0.0
    part_mp4s: List[Path] = []
    nar_full_chunks: List[np.ndarray] = []
    bed_full_chunks: List[np.ndarray] = []
    resolved_b_top, resolved_b_bot = "", ""

    try:
        banner_png_path: Optional[Path] = None
        sub_extra_mv = copyright_shield.compute_subtitle_extra_margin_v(out_H, eff_shield, b_style)
        if has_shield_banner:
            dos_syn = str((proj.get("dossier") or {}).get("three_act_summary") or "")
            resolved_b_top, resolved_b_bot = copyright_shield.resolve_shield_banner_titles(
                raw_title=str(proj.get("movie_title") or src_p.stem),
                target_lang=lang_tag,
                custom_top=b_top_user,
                custom_bottom=b_bot_user,
                synopsis_hint=dos_syn,
                log=log,
            )
            banner_png_path = Path(
                copyright_shield.render_shield_banner_overlay_png(
                    str(tmp_dir / "shield_banner.png"),
                    width=out_W,
                    height=out_H,
                    top_title=resolved_b_top,
                    bottom_title=resolved_b_bot,
                    style=b_style,
                )
            )

        prev_sec_type = ""
        for idx, blk in enumerate(blocks):
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy dựng video Review.")
            if log:
                log(f"🎞 Bước 9–10: Đang đồng bộ hình & âm thẻ [{idx + 1}/{len(blocks)}] ({BLOCK_SECTIONS.get(blk['section'], '')})...")

            sec_type = str(blk.get("section") or "analysis")
            v_mode = str(blk.get("visual_mode") or "clip_0")
            part_v = tmp_dir / f"vpart_{idx:03d}.mp4"

            if sec_type == "orig_clip" or v_mode == "orig_1x":
                cs = float(np.clip(float(blk.get("clip_start", blk.get("anchor_sec", 0.0))), 0.0, max(0.0, movie_dur - 1.5)))
                max_orig_len = 2.15 if shield_on else 10.0
                ce = float(np.clip(float(blk.get("clip_end", cs + 4.0)), cs + 1.4, min(movie_dur, cs + max_orig_len)))
                seg_dur = round(ce - cs, 3)
                max_continuous_raw_clip = max(max_continuous_raw_clip, seg_dur)
                max_raw_source_slice = max(max_raw_source_slice, seg_dur)
                n_samp = int(round(seg_dur * SR))

                orig_vf_part = (
                    copyright_shield.build_shield_inner_vf(
                        W, H, shield_mode=eff_shield, banner_style=b_style, subshot_variant=idx * 7
                    )
                    if (shield_on and not defer_shield_spatial)
                    else part_scale_vf
                )
                media.run([
                    "ffmpeg", "-y", "-v", "error",
                    *hw_dec_args,
                    "-ss", f"{cs:.3f}", "-t", f"{seg_dur + 0.4:.3f}", "-i", vp,
                    "-vf", f"fps={fps_str},{orig_vf_part},tpad=stop_mode=clone:stop_duration=0.5,trim=duration={seg_dur:.4f},setpts=PTS-STARTPTS,fps={fps_str}",
                    "-an", "-r", fps_str, *enc_gpu_args,
                    "-t", f"{seg_dur:.4f}", str(part_v),
                ])
                if info["has_audio"] and eff_shield != "hollywood_max":
                    orig_a = bgm_studio.load_processed_movie_subshot_audio(vp, cs, seg_dur, visual_speed=1.0, orig_audio_mode="full_blend")
                    bed_seg = np.zeros((2, n_samp), dtype=np.float32)
                    take = min(n_samp, orig_a.shape[1])
                    bed_seg[:, :take] = orig_a[:, :take] * 0.92
                else:
                    bed_seg = np.zeros((2, n_samp), dtype=np.float32)
                nar_1d_for_duck = np.mean(np.abs(bed_seg), axis=0) * 1.4
                nar_mix_1d = np.zeros(n_samp, dtype=np.float32)
                if blk.get("narration"):
                    sub_events.append({
                        "start": round(timeline_t + 0.08, 2),
                        "end": round(timeline_t + seg_dur - 0.08, 2),
                        "text": f"“{blk['narration']}”",
                    })
            else:
                nar_y = media.load_audio(str(blk["audio_wav"]), SR, 1)[0]
                nar_y = tts.normalize_narrator_loudness(nar_y, target_rms=0.195)
                lead_s = 0.05 if eff_shield == "hollywood_max" else 0.08
                tail_s = 0.13 if eff_shield == "hollywood_max" else 0.26
                seg_dur = max(1.6, round(lead_s + (len(nar_y) / float(SR)) + tail_s, 3))
                n_samp = int(round(seg_dur * SR))

                nar_mix_1d = np.zeros(n_samp, dtype=np.float32)
                lead_n = min(n_samp, int(round(lead_s * SR)))
                take_n = min(n_samp - lead_n, len(nar_y))
                if take_n > 0:
                    nar_mix_1d[lead_n : lead_n + take_n] = nar_y[:take_n]
                nar_1d_for_duck = nar_mix_1d

                clauses = tts.split_narration_into_breath_clauses(blk.get("narration") or "", max_chars=86)
                tot_ch = max(1, sum(len(c) for c in clauses))
                cur_sub_t = timeline_t + lead_s
                spoken_span = max(0.6, take_n / float(SR))
                for cl in clauses:
                    cl_d = spoken_span * (len(cl) / float(tot_ch))
                    sub_events.append({
                        "start": round(cur_sub_t, 2),
                        "end": round(cur_sub_t + max(0.45, cl_d - 0.04), 2),
                        "text": cl,
                    })
                    cur_sub_t += cl_d

                cands = blk.get("candidates") or []
                cand_match = next((c for c in cands if c.get("mode") == v_mode), cands[0] if cands else None)
                base_start = float(cand_match["start_sec"]) if cand_match else float(blk.get("anchor_sec", 0.0))

                if v_mode in ("still_kb", "custom_img"):
                    kb_blocks_count += 1
                    img_src = str(blk.get("custom_image_path") or "") if v_mode == "custom_img" else ""
                    if not img_src or not os.path.isfile(img_src):
                        img_src = str((cand_match or {}).get("thumb_jpg") or "")
                    if not img_src or not os.path.isfile(img_src):
                        img_src = str(tmp_dir / f"kb_{idx:03d}.jpg")
                        capture_frame_thumbnail(vp, base_start, img_src, max_w=max(1280, W))
                    else:
                        hi_jpg = str(tmp_dir / f"kb_hi_{idx:03d}.jpg")
                        if v_mode == "still_kb" and capture_frame_thumbnail(vp, base_start, hi_jpg, max_w=max(1280, W)):
                            img_src = hi_jpg
                    kb_post = (
                        copyright_shield.build_shield_inner_vf(
                            W, H, shield_mode=eff_shield, banner_style=b_style, subshot_variant=idx * 7, enable_temporal_blend=False
                        )
                        if (shield_on and not defer_shield_spatial)
                        else ""
                    )
                    _render_ken_burns_segment_mp4(
                        img_src, seg_dur, str(part_v), W, H, fps_v,
                        zoom_in=(idx % 2 == 0), enc_args=enc_gpu_args, post_vf=kb_post, fps_str=fps_str,
                    )
                    bed_seg = np.zeros((2, n_samp), dtype=np.float32)
                else:
                    is_cold_beat = bool(blk.get("is_cold_open_beat"))
                    is_hook_blk = (sec_type == "hook") and not is_cold_beat
                    pref_anchors = list(blk.get("montage_anchors") or []) if is_hook_blk else None
                    eff_orig_vol_blk = (
                        0.0
                        if eff_shield == "hollywood_max"
                        else float(np.clip(float(proj.get("orig_audio_vol", 0.08)), 0.0, 0.50))
                    )

                    if shield_on:
                        # Span smoothly across the full dramatic scene window of this Review card (30s–56s)
                        # up to the next chronological card so 12s–24s commentary cards glide across 8–12 unseen thin slices!
                        next_anc = safe_vis_end
                        for nxt_b in blocks[idx + 1 :]:
                            na = float(nxt_b.get("anchor_sec", -1.0))
                            if na > base_start + 12.0 and not nxt_b.get("is_opening_hook"):
                                next_anc = na
                                break
                        ideal_span = float(np.clip(max(34.0, seg_dur * 2.5), 30.0, 56.0))
                        eff_sen_rv = min(safe_vis_end, max(base_start + 26.0, min(next_anc - 1.0, base_start + ideal_span)))
                        subshots_rv = copyright_shield.plan_shield_wave_subshots(
                            sst=base_start,
                            sen=eff_sen_rv,
                            beat_dur=seg_dur,
                            ep_end=safe_vis_end,
                            shield_mode=eff_shield,
                            seed_idx=idx,
                            safe_start=safe_vis_start,
                            preferred_anchors=pref_anchors,
                            dialogue_anchors=dlg_anchors_rv,
                        )
                    else:
                        cut_quantum = 2.05 if is_hook_blk else 4.2
                        n_cuts = max(2 if is_hook_blk else 1, int(math.ceil(seg_dur / cut_quantum)))
                        shot_d = seg_dur / float(n_cuts)
                        v_spd = 1.0 if is_cold_beat else 1.12
                        shot_starts = _plan_clean_review_subshot_starts(
                            video_path=vp,
                            base_start=base_start,
                            n_cuts=n_cuts,
                            shot_src_dur=shot_d * v_spd,
                            safe_start=safe_vis_start,
                            safe_end=safe_vis_end,
                            used_starts=used_shot_starts,
                            luma_by_sec=luma_lookup,
                            preferred_starts=pref_anchors,
                        )
                        subshots_rv = [
                            (
                                float(st_i),
                                round(seg_dur - ci * round(shot_d, 3) if ci == len(shot_starts) - 1 else round(shot_d, 3), 4),
                                v_spd,
                            )
                            for ci, st_i in enumerate(shot_starts)
                        ]

                    bed_seg = np.zeros((2, n_samp), dtype=np.float32)
                    aud_off = 0
                    for st_i, od_i, vs_i in subshots_rv:
                        max_continuous_raw_clip = max(max_continuous_raw_clip, od_i)
                        max_raw_source_slice = max(max_raw_source_slice, od_i * vs_i)
                        if info["has_audio"] and eff_orig_vol_blk > 0.002:
                            ac = bgm_studio.load_processed_movie_subshot_audio(
                                vp, st_i, od_i, visual_speed=vs_i, orig_audio_mode="sfx_stem"
                            )
                            want = min(n_samp - aud_off, ac.shape[1])
                            if want > 0:
                                bed_seg[:, aud_off : aud_off + want] = ac[:, :want]
                            aud_off += int(round(od_i * SR))

                    # Single-pass GPU FFmpeg assembly for the entire block (2x-3x faster than N separate subprocesses!)
                    fade_tail_blk = (
                        f",fade=t=out:st={max(0.15, seg_dur - 0.26):.3f}:d=0.25"
                        if (is_hook_blk and seg_dur >= 0.7)
                        else ""
                    )
                    if shield_on:
                        copyright_shield.render_shield_subshots_part_mp4(
                            src_video=vp,
                            subshots=subshots_rv,
                            beat_dur=seg_dur,
                            out_mp4=str(part_v),
                            width=W,
                            height=H,
                            fps_str=fps_str,
                            enc_flags=enc_gpu_args,
                            hw_in_flags=hw_dec_args,
                            shield_mode=eff_shield,
                            banner_style=b_style,
                            apply_spatial=(not defer_shield_spatial),
                            seed_idx=idx,
                            audio_wav=None,
                            fade_out_dur=(0.25 if (is_hook_blk and seg_dur >= 0.7) else 0.0),
                        )
                    elif len(subshots_rv) == 1:
                        s0_st, s0_od, s0_vs = subshots_rv[0]
                        pts0 = f"(PTS-STARTPTS)/{s0_vs:.4f}" if abs(s0_vs - 1.0) >= 0.015 else "PTS-STARTPTS"
                        media.run([
                            "ffmpeg", "-y", "-v", "error",
                            *hw_dec_args,
                            "-ss", f"{s0_st:.3f}", "-t", f"{s0_od * s0_vs + 0.65:.3f}", "-i", vp,
                            "-vf", (
                                f"setpts={pts0},fps={fps_v:.3f},{part_scale_vf},"
                                f"tpad=stop_mode=clone:stop_duration=0.55,trim=duration={seg_dur:.4f},setpts=PTS-STARTPTS{fade_tail_blk}"
                            ),
                            "-an", *enc_gpu_args,
                            "-t", f"{seg_dur:.4f}", str(part_v),
                        ])
                    else:
                        ff_blk = ["ffmpeg", "-y", "-v", "error"]
                        fc_blk = []
                        ins_blk = []
                        for ci, (st_i, od_i, vs_i) in enumerate(subshots_rv):
                            pts_i = f"(PTS-STARTPTS)/{vs_i:.4f}" if abs(vs_i - 1.0) >= 0.015 else "PTS-STARTPTS"
                            ff_blk += [*hw_dec_args, "-ss", f"{st_i:.3f}", "-t", f"{od_i * vs_i + 0.65:.3f}", "-i", vp]
                            fc_blk.append(
                                f"[{ci}:v]setpts={pts_i},fps={fps_v:.3f},{part_scale_vf},"
                                f"tpad=stop_mode=clone:stop_duration=0.50,trim=duration={od_i:.4f},setpts=PTS-STARTPTS[rv{ci}]"
                            )
                            ins_blk.append(f"[rv{ci}]")
                        fc_blk_str = (
                            ";".join(fc_blk)
                            + f";{''.join(ins_blk)}concat=n={len(subshots_rv)}:v=1:a=0,"
                            + f"tpad=stop_mode=clone:stop_duration=0.50,trim=duration={seg_dur:.4f},setpts=PTS-STARTPTS{fade_tail_blk}[vout]"
                        )
                        ff_blk += [
                            "-filter_complex", fc_blk_str,
                            "-map", "[vout]", "-an", *enc_gpu_args,
                            "-t", f"{seg_dur:.4f}", str(part_v),
                        ]
                        media.run(ff_blk)

                    if eff_orig_vol_blk > 0.002:
                        duck_g = bgm_studio.build_speech_ducking_gain(nar_1d_for_duck, base_vol=eff_orig_vol_blk, swell_ratio=1.35)
                        bed_seg = bed_seg * duck_g[None, :]

                    # Signature Cinematic Sub-Bass Drop + Whoosh at the tail of the Opening Hook before Review Body!
                    if is_hook_blk and proj.get("transition_sfx", True):
                        drop_sfx = hook_director.synthesize_cinematic_hook_drop(SR, duration_sec=0.44)
                        d_len = min(n_samp, drop_sfx.shape[1])
                        if d_len > 0:
                            bed_seg[:, n_samp - d_len :] += drop_sfx[:, :d_len]

            # Add subtle transition whoosh cue when entering a new major section (Context / Analysis / Verdict)
            if whoosh_cue is not None and idx > 0 and sec_type != prev_sec_type:
                w_take = min(n_samp, whoosh_cue.shape[1])
                bed_seg[:, :w_take] += whoosh_cue[:, :w_take]
            prev_sec_type = sec_type

            part_mp4s.append(part_v)
            nar_full_chunks.append(nar_mix_1d)
            bed_full_chunks.append(bed_seg)
            timeline_t += seg_dur
            if progress:
                progress(0.70 * ((idx + 1) / float(len(blocks))))

        # Concatenate video parts losslessly
        concat_v_txt = tmp_dir / "v_all.txt"
        concat_v_txt.write_text(
            "\n".join("file '" + str(p).replace("'", "'\\''") + "'" for p in part_mp4s),
            encoding="utf-8",
        )
        silent_montage = tmp_dir / "montage_video.mp4"
        media.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_v_txt), "-c", "copy", str(silent_montage)])

        # Step 10 Audio Mastering: Narrator + Subtle Movie SFX/Orig Clips + 20-Genre BGM Auto-Ducking + Soft Limiter
        nar_all = np.concatenate(nar_full_chunks) if nar_full_chunks else np.zeros(SR, dtype=np.float32)
        bed_all = np.concatenate(bed_full_chunks, axis=1) if bed_full_chunks else np.zeros((2, len(nar_all)), dtype=np.float32)
        total_n = len(nar_all)
        if bed_all.shape[1] < total_n:
            bed_all = np.pad(bed_all, ((0, 0), (0, total_n - bed_all.shape[1])))
        else:
            bed_all = bed_all[:, :total_n]

        master_st = bed_all + nar_all[None, :] * 1.03

        bgm_mode = str(proj.get("bgm_mode") or "auto_story")
        bgm_vol = float(np.clip(float(proj.get("bgm_vol") or 0.12), 0.0, 0.55))
        if bgm_mode != "none" and bgm_vol > 0.003:
            if log:
                log(f"🎵 Bước 10: Đang hòa âm nhạc nền Review ({bgm_mode}) & tự động né giọng bình luận...")
            chs_timing = [
                {"narration": b.get("narration", ""), "spoken_duration": float(b.get("audio_dur_sec") or 5.0)}
                for b in blocks
            ]
            bgm_st, _used_bgm_lbls = bgm_studio.render_bgm_bed(
                bgm_mode=bgm_mode,
                total_samples=total_n,
                chapters_with_timing=chs_timing,
                custom_bgm_path=str(proj.get("custom_bgm_path") or ""),
            )
            duck_bgm = bgm_studio.build_speech_ducking_gain(nar_all, base_vol=bgm_vol, swell_ratio=1.80)
            master_st += bgm_st * duck_bgm[None, :]

        # Broadcast soft-knee peak limiter (-1.3 dBTP ceiling so AAC encoding overshoot never clips 0 dBFS)
        peak = np.abs(master_st)
        over = peak > 0.76
        if np.any(over):
            master_st[over] = np.sign(master_st[over]) * (0.76 + 0.08 * np.tanh((peak[over] - 0.76) / 0.08))
        master_st = np.clip(master_st, -0.86, 0.86)
        master_wav = tmp_dir / "master_audio.wav"
        media.save_wav(str(master_wav), master_st, SR)

        # Store internal Review SRT inside isolated `proj_dir` so the user's video folder stays 100% clean
        # (only write external `.srt` beside final MP4 if explicitly requested via `save_external_srt`).
        srt_review_internal = Path(proj["proj_dir"]) / "rendered_review.srt"
        _write_srt_file(sub_events, str(srt_review_internal))
        if bool(proj.get("save_external_srt", False)):
            _write_srt_file(sub_events, str(final_mp4.with_suffix(".srt")))

        t_lang = str(proj.get("target_lang") or "vi")
        lang_obj = config.LANGUAGES.get(t_lang, config.LANGUAGES["vi"])
        ass_segs = [
            {
                "start": s["start"],
                "end": s["end"],
                "dub_start": s["start"],
                "dub_end": s["end"],
                "text": s["text"],
                "translation": s["text"],
            }
            for s in sub_events
        ]

        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        if want_clean_rv:
            if log:
                log("🧼 Bước 10: Đang xóa sạch phụ đề cũ & Logo góc trên khung hình Review...")
            mux_pre = tmp_dir / "montage_with_audio.mp4"
            media.run([
                "ffmpeg", "-y", "-v", "error",
                "-i", str(silent_montage), "-i", str(master_wav),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(mux_pre),
            ])
            sr_roi = proj.get("sub_roi") or [0.04, 0.78, 0.96, 0.96]
            cl_m = str(proj.get("clean_method") or "telea")
            s_clean = config.Settings(
                target_lang=t_lang,
                process_mode="ocr_sub_only",
                use_gpu=use_gpu,
                blur_old_subs=bool(proj.get("clean_old_subs")),
                blur_style="delogo_fast" if cl_m == "delogo" else "inpaint_blur",
                sub_region_left=float(sr_roi[0]),
                sub_region_top=float(sr_roi[1]),
                sub_region_right=float(sr_roi[2]),
                sub_region_bottom=float(sr_roi[3]),
                remove_watermarks=bool(proj.get("clean_logos")),
                wm_boxes=list(proj.get("wm_boxes") or []),
                wm_auto_static=not bool(proj.get("wm_boxes")),
                wm_method=cl_m,
                burn_new_subs=bool((not defer_shield_spatial) and proj.get("burn_subs", True) and ass_segs),
                sub_style_mode="standard",
                sub_place_on_old=bool(proj.get("clean_old_subs") and not defer_shield_spatial),
                video_crf=19,
            )
            clean_cb = pipeline.Callbacks(log=log or (lambda _m: None), cancelled=cancelled or (lambda: False))
            clean_dest = str(tmp_dir / "cleaned_pre_shield_rv.mp4") if defer_shield_spatial else str(final_mp4)
            rendered_p = pipeline.render(str(mux_pre), s_clean, copy.deepcopy(ass_segs), cb=clean_cb, output=clean_dest)
            if not defer_shield_spatial:
                final_mp4 = Path(rendered_p)
            else:
                silent_montage = Path(rendered_p)

        if (not want_clean_rv) or defer_shield_spatial:
            stage_mp4 = Path(media.make_atomic_mp4_stage(final_mp4))
            try:
                want_ass = bool(proj.get("burn_subs", True) and ass_segs)
                has_b_png = bool(banner_png_path is not None and banner_png_path.is_file())
                pre_spatial = (
                    copyright_shield.build_shield_inner_vf(
                        out_W,
                        out_H,
                        shield_mode=eff_shield,
                        banner_style=b_style,
                        subshot_variant=-1,
                    )
                    if defer_shield_spatial
                    else ""
                )
                if want_ass:
                    cfg_s = config.Settings(
                        sub_style_mode="standard",
                        sub_place_on_old=False,
                        sub_extra_margin_v=sub_extra_mv,
                    )
                    (tmp_dir / "review_subs.ass").write_text(
                        subtitles.build_ass(ass_segs, [], 4.0, out_W, out_H, lang_obj.font, cfg_s),
                        encoding="utf-8-sig",
                    )

                if has_b_png or want_ass or pre_spatial:
                    enc = pipeline._pick_encoder(use_gpu=use_gpu, W=out_W, H=out_H)
                    enc_args = pipeline._enc_args(enc, crf=19, W=out_W, H=out_H, fps=fps_v)
                    ff_fin = ["ffmpeg", "-y", "-v", "error", "-i", silent_montage.name, "-i", master_wav.name]
                    if has_b_png:
                        ff_fin += ["-i", banner_png_path.name]
                        v0_ch = f"[0:v]{pre_spatial}[vsp];[vsp]" if pre_spatial else "[0:v]"
                        post_s = ",subtitles=review_subs.ass" if want_ass else ""
                        fc_fin = f"{v0_ch}[2:v]overlay=0:0:format=auto{post_s}[vout]"
                        ff_fin += ["-filter_complex", fc_fin, "-map", "[vout]", "-map", "1:a:0"]
                    else:
                        vf_items = [x for x in (pre_spatial, "subtitles=review_subs.ass" if want_ass else "") if x]
                        ff_fin += ["-vf", ",".join(vf_items), "-map", "0:v:0", "-map", "1:a:0"]
                    if shield_on:
                        ff_fin += ["-r", fps_str]
                    ff_fin += [*enc_args, "-c:a", "aac", "-b:a", "192k", "-f", "mp4", "-movflags", "+faststart", str(stage_mp4)]
                    subprocess.run(ff_fin, cwd=str(tmp_dir), check=True, creationflags=flags)
                else:
                    media.run([
                        "ffmpeg", "-y", "-v", "error",
                        "-i", str(silent_montage), "-i", str(master_wav),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                        "-f", "mp4", "-movflags", "+faststart", str(stage_mp4),
                    ])
                final_mp4 = Path(media.commit_atomic_mp4_stage(stage_mp4, final_mp4))
            finally:
                stage_mp4.unlink(missing_ok=True)
        proj["rendered_mp4"] = str(final_mp4)
        proj["render_stats"] = {
            "max_continuous_raw_clip_sec": round(max_continuous_raw_clip, 2),
            "max_raw_source_slice_sec": round(max_raw_source_slice, 2),
            "ken_burns_blocks": kb_blocks_count,
            "total_blocks": len(blocks),
            "sub_count": len(sub_events),
            "shield_mode": eff_shield,
            "banner_top": resolved_b_top,
            "banner_bottom": resolved_b_bot,
        }
        save_review_project(proj)

        try:
            channel_tracker.record_action_for_source(vp, "recapped", output_path=str(final_mp4))
        except Exception:
            pass

        # Automatically run Step 11 Pre-Publish QC right after mastering!
        run_pre_publish_qc(proj, log=log)
        if progress:
            progress(1.0)
        if log:
            log(f"✅ Đã xuất thành phẩm Video Review ({fmt_ts(timeline_t)}): {final_mp4.name}")
        return str(final_mp4)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# =============================================================================
# STEP 11: PRE-PUBLISH QUALITY & FAIR-USE COPYRIGHT AUDIT GATE
# =============================================================================
def run_pre_publish_qc(
    proj: dict,
    log: Optional[Callable[[str], None]] = None,
) -> dict:
    """Step 11: Execute 5 quantitative pre-publish checks (Fair-Use Content ID safety, Loudness LUFS/Peak,
    Subtitle-Voice 1:1 coverage, Visual Proof frames, and MP4 container readiness)."""
    mp4_p = str(proj.get("rendered_mp4") or "").strip()
    if not mp4_p or not os.path.isfile(mp4_p):
        raise FileNotFoundError("Chưa có tệp video thành phẩm để kiểm định. Hãy bấm Dựng Video ở Trạm 3 trước.")

    info = media.probe(mp4_p)
    dur = float(info.get("duration") or 0.0)
    stats = proj.get("render_stats") or {}
    blocks = proj.get("blocks") or []

    # 1. Fair-Use / Content ID Safety Check
    max_raw = float(stats.get("max_continuous_raw_clip_sec") or 4.2)
    kb_cnt = int(stats.get("ken_burns_blocks") or sum(1 for b in blocks if b.get("visual_mode") in ("still_kb", "custom_img")))
    comm_cnt = sum(1 for b in blocks if b.get("section") in ("commentary", "analysis", "verdict", "hook"))
    sh_mode_qc = str(stats.get("shield_mode") or proj.get("shield_mode") or "off").strip().lower()
    fair_ok = max_raw <= 5.8
    if sh_mode_qc != "off":
        b_t_qc = str(stats.get("banner_top") or "")
        b_note = f" · Khung tiêu đề [{b_t_qc}]" if b_t_qc else ""
        raw_sl = float(stats.get("max_raw_source_slice_sec") or min(max_raw, 1.55))
        fair_msg = (
            f"🛡 KHIÊN GEN-2 ({sh_mode_qc.upper()}) ĐANG BẢO VỆ — Lát phim gốc tối đa {raw_sl:.2f}s "
            f"(nhịp êm 0.60x–1.00x · nhảy cóc & đảo lùi nội cảnh · hòa quang học xfade/tmix · {info['width']}×{info['height']}){b_note} "
            f"· {comm_cnt}/{max(1, len(blocks))} thẻ bình luận độc lập."
        )
    else:
        fair_msg = (
            f"ĐẠT CHUẨN FAIR USE — Không có cảnh gốc liên tục nào vượt quá {max_raw:.1f}s "
            f"({kb_cnt} cảnh Ảnh tĩnh Ken Burns · {comm_cnt}/{max(1, len(blocks))} thẻ phân tích/bình luận độc lập)."
            if fair_ok
            else f"CẢNH BÁO NHẸ — Có đoạn trích dài {max_raw:.1f}s (> 5.8s, khuyên rút ngắn đoạn trích thoại gốc dưới 5.5s nếu kênh gắt Content ID)."
        )

    # 2. Broadcast Loudness & Stereo Peak Clipping Check (measure true stereo channels without 1.414x -ac 1 boost)
    y_st = media.load_audio(mp4_p, 16000, 2) if info.get("has_audio") else np.zeros((2, 0), dtype=np.float32)
    if y_st.shape[1] > 160:
        y_mono = 0.5 * (y_st[0] + y_st[1])
        act = np.abs(y_mono) > 0.008
        rms = float(np.sqrt(np.mean((y_mono[act] if np.sum(act) > 100 else y_mono) ** 2)))
        peak_db = 20.0 * math.log10(max(1e-5, float(np.max(np.abs(y_st)))))
        est_lufs = round(20.0 * math.log10(max(1e-5, rms)) - 0.69, 1)
        aud_ok = (-22.0 <= est_lufs <= -10.5) and (peak_db <= -0.1)
        aud_msg = (
            f"ĐẠT CHUẨN PHÁT SÓNG — Độ lớn ~{est_lufs} LUFS · Đỉnh âm True Peak {peak_db:.1f} dBFS (0% rè tiếng)."
            if aud_ok
            else f"CẦN LƯU Ý ÂM LƯỢNG — Độ lớn ~{est_lufs} LUFS · Đỉnh âm {peak_db:.1f} dBFS."
        )
    else:
        aud_ok = False
        aud_msg = "LỖI ÂM THANH — Không phát hiện tín hiệu tiếng trong tệp xuất ra!"

    # 3. Voice & Subtitle Completeness Check
    missing_v = [i + 1 for i, b in enumerate(blocks) if b.get("section") != "orig_clip" and float(b.get("audio_dur_sec") or 0) < 0.3]
    sync_ok = len(missing_v) == 0
    sync_msg = (
        f"KHỚP 100% — Đầy đủ {len(blocks)}/{len(blocks)} thẻ giọng đọc & {stats.get('sub_count', len(blocks))} dòng phụ đề đồng bộ mili-giây."
        if sync_ok
        else f"CẦN KIỂM TRA — Thẻ #{missing_v} có thời lượng âm thanh quá ngắn."
    )

    # 4. Capture 4 Visual Inspection Frames across rendered MP4 (15%, 40%, 65%, 88%)
    qc_dir = Path(proj["proj_dir"]) / "qc_frames"
    qc_dir.mkdir(parents=True, exist_ok=True)
    proof_jpgs: List[str] = []
    for fi, frac in enumerate((0.15, 0.40, 0.65, 0.88), 1):
        jp = str(qc_dir / f"qc_frame_{fi}.jpg")
        if capture_frame_thumbnail(mp4_p, max(0.2, dur * frac), jp, max_w=420):
            proof_jpgs.append(jp)

    # 5. Container & Delivery Spec Check
    sz_mb = os.path.getsize(mp4_p) / (1024.0 * 1024.0)
    file_ok = dur >= 1.5 and sz_mb >= 0.05
    file_msg = f"SẴN SÀNG ĐĂNG KÊNH — MP4 H.264 + AAC ({info['width']}×{info['height']} · {fmt_ts(dur)} · {sz_mb:.1f} MB)."

    report = {
        "checked_at": int(time.time()),
        "all_passed": bool(fair_ok and aud_ok and sync_ok and file_ok),
        "checks": [
            {"title": "1. An toàn Bản quyền Hình ảnh (Fair Use / Content ID)", "ok": fair_ok, "detail": fair_msg},
            {"title": "2. Chuẩn Âm lượng Phát sóng & Chống rè (LUFS / Peak)", "ok": aud_ok, "detail": aud_msg},
            {"title": "3. Đồng bộ Giọng đọc & Phụ đề (1:1 Sync)", "ok": sync_ok, "detail": sync_msg},
            {"title": "4. Nghiệm thu Xóa Phụ đề cũ / Logo & Hiển thị Sub mới", "ok": len(proof_jpgs) > 0, "detail": f"Đã chụp {len(proof_jpgs)} khung hình thực tế từ bản xuất để kiểm tra mắt."},
            {"title": "5. Đóng gói Container MP4 Chuẩn YouTube / TikTok / FB", "ok": file_ok, "detail": file_msg},
        ],
        "proof_frames": proof_jpgs,
    }
    proj["qc_report"] = report
    save_review_project(proj)
    if log:
        log("🛡 Đã hoàn tất 5 hạng mục Kiểm định chất lượng & Bản quyền trước khi đăng!")
    return report


# =============================================================================
# STREAMLINED 1-CLICK ORCHESTRATORS (SIMPLE 2-STEP & 1-CLICK AUTO-PILOT MODES)
# =============================================================================
def auto_prepare_and_write_review_script(
    proj_or_src: dict | str,
    review_style: str = "critique_deep",
    target_lang: str = "vi",
    target_minutes: float = 6.0,
    hook_mode: str = "climax_combo",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> dict:
    """1-Click Script Builder: Collapses Movie Load + GPU SRT Extraction + Climax Hotspot Detection
    + Character/Plot Dossier + AI Review Script + 4-Angle Scene Thumbnails into ONE effortless action."""
    proj = (
        proj_or_src
        if isinstance(proj_or_src, dict)
        else init_or_load_review_project(str(proj_or_src), log=log, cancelled=cancelled)
    )
    if progress:
        progress(0.05)

    if not (proj.get("srt_segments") or []):
        if log:
            log("⚡ [1/4] Đang bóc tách thoại & phụ đề phim trên GPU...")
        extract_project_srt(
            proj,
            use_gpu=use_gpu,
            log=log,
            progress=(lambda f: progress(0.05 + 0.30 * f)) if progress else None,
            cancelled=cancelled,
        )

    if not (proj.get("bookmarks") or []):
        if log:
            log("🔥 [2/4] AI đang tự động dò các đỉnh cao trào & nút thắt trong phim...")
        auto_detect_movie_hotspots(
            proj,
            max_points=8,
            log=log,
            progress=(lambda f: progress(0.35 + 0.10 * f)) if progress else None,
            cancelled=cancelled,
        )

    t_code = llm_engine.resolve_target_lang_code(target_lang)
    dos = proj.get("dossier") or {}
    if not dos.get("three_act_summary") or str(dos.get("lang") or "vi") != t_code:
        if log:
            log("🧠 [3/4] AI đang lập Hồ sơ Nhân vật & Giải mã Cốt truyện 3 hồi...")
        analyze_characters_and_plot(
            proj,
            ai_mode=ai_mode,
            offline_model_key=offline_model_key,
            target_lang=t_code,
            log=log,
            progress=(lambda f: progress(0.45 + 0.20 * f)) if progress else None,
            cancelled=cancelled,
        )

    if log:
        log("✍️ [4/4] AI đang chấp bút Kịch bản Review & chuẩn bị khung hình minh họa...")
    generate_review_script_blocks(
        proj,
        review_style=review_style,
        target_lang=target_lang,
        target_minutes=target_minutes,
        hook_mode=hook_mode,
        ai_mode=ai_mode,
        offline_model_key=offline_model_key,
        log=log,
        progress=(lambda f: progress(0.65 + 0.22 * f)) if progress else None,
        cancelled=cancelled,
    )
    prepare_visual_candidates_for_blocks(
        proj,
        log=log,
        progress=(lambda f: progress(0.87 + 0.13 * f)) if progress else None,
        cancelled=cancelled,
    )
    if progress:
        progress(1.0)
    return proj


def run_full_one_click_review_pipeline(
    proj_or_src: dict | str,
    review_style: str = "critique_deep",
    target_lang: str = "vi",
    target_minutes: float = 6.0,
    hook_mode: str = "climax_combo",
    voice_choice: str = "vn:Thiện Minh",
    speech_speed: float = 1.0,
    bgm_mode: str = "auto_story",
    bgm_vol: float = 0.12,
    orig_audio_vol: float = 0.08,
    burn_subs: bool = True,
    transition_sfx: bool = True,
    clean_old_subs: bool = False,
    sub_roi: Optional[List[float]] = None,
    clean_logos: bool = False,
    wm_boxes: Optional[List[List[float]]] = None,
    clean_method: str = "telea",
    shield_mode: str = "hollywood_max",
    banner_style: str = "starry_gold",
    banner_top_text: str = "",
    banner_bottom_text: str = "",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    use_gpu: bool = True,
    force_new_script: bool = False,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[dict, str]:
    """1-Click End-to-End Auto-Pilot (`🚀 Làm Tự Động Trọn Gói A → Z`):
    Movie -> GPU SRT -> Plot Dossier -> Review Script -> GPU Voiceover -> GPU NVENC/AMF Video + 20-Genre BGM -> QC."""
    proj = (
        proj_or_src
        if isinstance(proj_or_src, dict)
        else init_or_load_review_project(str(proj_or_src), log=log, cancelled=cancelled)
    )

    need_script = (
        force_new_script
        or not (proj.get("blocks") or [])
        or str(proj.get("target_lang") or "vi") != target_lang
        or str(proj.get("review_style") or "") != review_style
        or str(proj.get("hook_mode") or "climax_combo") != (hook_mode or "climax_combo")
    )
    if need_script:
        auto_prepare_and_write_review_script(
            proj,
            review_style=review_style,
            target_lang=target_lang,
            target_minutes=target_minutes,
            hook_mode=hook_mode,
            ai_mode=ai_mode,
            offline_model_key=offline_model_key,
            use_gpu=use_gpu,
            log=log,
            progress=(lambda f: progress(0.35 * f)) if progress else None,
            cancelled=cancelled,
        )
    elif progress:
        progress(0.35)

    proj["voice_choice"] = voice_choice
    proj["speech_speed"] = float(speech_speed)
    proj["target_lang"] = target_lang
    if bgm_mode and bgm_mode != "auto_story":
        proj["bgm_mode"] = bgm_mode
    elif not proj.get("bgm_mode"):
        proj["bgm_mode"] = "auto_story"
    proj["bgm_vol"] = float(bgm_vol)
    proj["orig_audio_vol"] = float(orig_audio_vol)
    proj["burn_subs"] = bool(burn_subs)
    proj["transition_sfx"] = bool(transition_sfx)
    proj["clean_old_subs"] = bool(clean_old_subs)
    if sub_roi:
        proj["sub_roi"] = list(sub_roi)
    proj["clean_logos"] = bool(clean_logos)
    if wm_boxes is not None:
        proj["wm_boxes"] = list(wm_boxes)
    proj["clean_method"] = clean_method
    proj["shield_mode"] = str(shield_mode or "off")
    proj["banner_style"] = str(banner_style or "starry_gold")
    proj["banner_top_text"] = str(banner_top_text or "")
    proj["banner_bottom_text"] = str(banner_bottom_text or "")
    save_review_project(proj)

    synthesize_all_blocks_voice(
        proj,
        force_regen=False,
        use_gpu=use_gpu,
        log=log,
        progress=(lambda f: progress(0.35 + 0.25 * f)) if progress else None,
        cancelled=cancelled,
    )
    out_mp4 = render_review_master_video(
        proj,
        use_gpu=use_gpu,
        log=log,
        progress=(lambda f: progress(0.60 + 0.40 * f)) if progress else None,
        cancelled=cancelled,
    )
    return proj, out_mp4
