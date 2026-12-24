"""Multi-Modal Viral Cold-Open Climax Hook Director (`dubber/hook_director.py`).

Builds high-retention 11–17s 3-Beat Opening Hooks for both Automated Movie Recaps (`content_tools.py`)
and Interactive Movie Reviews (`review_studio.py`):
  • Beat 1 (00:00 – ~04.0s, `climax_combo`):
      1.0x Mid-Movie Climax Turning-Point Shot (`25%..82%` anti-spoiler zone, <4.3s Fair-Use safe)
      with **100% Translated & AI-Dubbed Dramatic Punchline** (`cold_open_spoken`) + ducked original
      movie SFX/ambience + 1:1 synchronized target-language subtitles (NEVER leaves untranslated foreign audio!).
  • Beat 2 (~04.0s – ~14.5s):
      Fast-cut climax montage (4–5 distinct high-motion peaks) with a plot-specific **Curiosity & Open-Loop
      Cliffhanger Narration** (`hook_narration`) naming the real protagonist & central twist without spoiling the end.
  • Beat 3 (Transition into Film):
      Cinematic Sub-Bass Boom + Stereo Air Whoosh (`0.28s` fade dip) ➔ Custom contextual flashback lead-in
      (`story_bridge`) guiding the viewer smoothly into Chapter 1 of the film.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import bgm_studio, config, media

SR = 44100

HOOK_MODES: List[Tuple[str, str]] = [
    ("climax_combo", "🔥 Hook Kép: Thoại Cao Trào Đã Lồng Tiếng + Lời Dẫn Gây Tò Mò (Đề xuất)"),
    ("flash_narrator", "⚡ Hook Thuyết Minh Kịch Tính Nhịp Nhanh (100% Lời Dẫn AI)"),
    ("paradox_question", "🎙 Hook Câu Hỏi Nghịch Lý & Tâm Lý Điện Ảnh"),
    ("off", "⏭ Tắt Hook Mở Đầu (Kể tuần tự từ đầu phim)"),
]

# Multi-genre dramatic turning-point keywords (Action, Survival, System/Wealth/Revenge, Crime/Mystery, Fantasy)
_CURIOSITY_CLIMAX_RE = re.compile(
    r"(không thể|bí mật|phản bội|lật mặt|vạch trần|bất ngờ|chấn động|kinh hoàng|ngỡ ngàng|sốc|"
    r"quỹ đen|độc đắc|vé số|hệ thống|tình báo|tỷ|triệu|phá sản|đuổi việc|trả thù|báo thù|bẫy|sinh tử|tuyệt cảnh|"
    r"cứu|giết|chết|máu|quái vật|hủy diệt|thần|cấm kỵ|nguy hiểm|tại sao|làm sao|điên rồ|lội ngược dòng|"
    r"impossible|secret|betray|shock|million|billion|lottery|system|revenge|trap|survive|kill|dead|truth|monster|"
    r"不可能|秘密|背叛|震惊|逆袭|打脸|彩票|黑金|千万|百万|亿|系统|真相|陷阱|绝境|杀|死|救|怪物|"
    r"まさか|秘密|裏切り|衝撃|逆転|真実|絶体絶命|"
    r"불가능|비밀|배신|충격|반전|역전|복수|진실)",
    re.I,
)

_DEFAULT_BRIDGE_BY_LANG: Dict[str, str] = {
    "vi": "Và để biết cú ngoặt chấn động ấy bắt đầu từ đâu, hãy quay lại điểm khởi đầu của câu chuyện.",
    "en": "And to see how this shocking turn began, let's rewind to where it all started.",
    "ja": "この衝撃の展開がどう始まったのか、物語の原点へ遡りましょう。",
    "ko": "이 충격적인 반전이 어떻게 시작되었는지, 모든 사건의 출발점으로 돌아가 보겠습니다.",
    "zh": "想要知道这一切惊天逆转是如何开始的，让我们回到故事的起点。",
    "fr": "Pour comprendre comment tout a basculé, revenons au tout début de l'histoire.",
    "es": "Y para descubrir cómo empezó este giro inesperado, volvamos al principio de la historia.",
}

_ALREADY_HAS_BRIDGE_RE = re.compile(
    r"^(mọi chuyện bắt đầu|để biết|muốn biết|hãy quay|quay ngược|quay lại|trước đó|câu chuyện mở ra|tất cả bắt đầu|"
    r"it all started|to understand|to see how|let's rewind|rewind|earlier|すべては|この衝撃|物語は|모든|이 충격적인|이야기는)",
    re.I,
)


def synthesize_cinematic_hook_drop(sr: int = SR, duration_sec: float = 0.46) -> np.ndarray:
    """Synthesize a crisp stereo Netflix/Trailer Sub-Bass Boom + Air Whoosh transition (`2 x N` float32)."""
    n = max(64, int(round(duration_sec * sr)))
    t = np.linspace(0.0, duration_sec, n, dtype=np.float32)

    # 1. Sub-bass impact drop (105 Hz -> 34 Hz exponential pitch drop)
    f_inst = 34.0 + 72.0 * np.exp(-t * 9.5)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)
    boom_env = np.exp(-t * 6.2) * np.minimum(1.0, t / 0.012)
    sub_boom = np.sin(phase) * boom_env * 0.34 + np.sin(phase * 2.0) * boom_env * 0.10

    # 2. Filtered stereo air whoosh peaking just before the impact
    rng = np.random.default_rng(202604)
    noise_l = rng.standard_normal(n).astype(np.float32)
    noise_r = rng.standard_normal(n).astype(np.float32)
    k_win = max(5, int(sr * 0.0022))
    ker = np.ones(k_win, dtype=np.float32) / float(k_win)
    whoosh_l = np.convolve(noise_l, ker, mode="same")
    whoosh_r = np.convolve(noise_r, ker, mode="same")
    w_env = np.clip(np.sin(np.pi * np.clip(t / max(0.05, duration_sec), 0.0, 1.0)), 0.0, 1.0) ** 2.1
    sweep = 0.55 + 0.45 * np.sin(2.0 * np.pi * (85.0 + 180.0 * (t / max(0.05, duration_sec))) * t)

    ch_l = sub_boom + whoosh_l * w_env * sweep * 0.20
    ch_r = sub_boom + whoosh_r * w_env * sweep * 0.20
    stereo = np.nan_to_num(np.vstack([ch_l, ch_r]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(stereo, -0.55, 0.55)


def _probe_slice_audio_impact(video_path: str, start_sec: float, dur_sec: float = 4.0) -> float:
    """Fast 8 kHz mono FFmpeg slice probe (~0.05s) measuring RMS + dynamic transient punch."""
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        p = subprocess.run(
            [
                "ffmpeg", "-v", "error",
                "-ss", f"{max(0.0, start_sec):.2f}",
                "-t", f"{max(1.0, dur_sec):.2f}",
                "-i", video_path,
                "-vn", "-ac", "1", "-ar", "8000",
                "-f", "f32le", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=flags,
            timeout=8,
        )
        raw = p.stdout or b""
        n = len(raw) // 4
        if n < 400:
            return 0.0
        arr = np.frombuffer(raw[: n * 4], dtype=np.float32)
        rms = float(np.sqrt(np.mean(arr * arr)))
        p95 = float(np.percentile(np.abs(arr), 95))
        return min(1.0, rms * 2.4 + p95 * 0.65)
    except Exception:
        return 0.15


def _probe_clip_visual_action(video_path: str, ts_sec: float) -> Tuple[float, bool]:
    """Probe TWO 96x54 grayscale frames 1.2s apart in ONE fast FFmpeg call (~0.08s) to reward
    dynamic action/expression motion + crisp contrast while rejecting dark fades and static talk benches."""
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    w_s, h_s = 96, 54
    need = w_s * h_s
    try:
        p = subprocess.run(
            [
                "ffmpeg", "-v", "error",
                "-ss", f"{max(0.0, ts_sec):.2f}",
                "-t", "1.8",
                "-i", video_path,
                "-vf", f"fps=1.2,scale={w_s}:{h_s}",
                "-frames:v", "2",
                "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=flags,
            timeout=8,
        )
        raw = p.stdout or b""
        if len(raw) < need:
            return 0.3, True
        img1 = np.frombuffer(raw[:need], dtype=np.uint8).reshape(h_s, w_s).astype(np.float32)
        top1 = img1[: int(h_s * 0.78), :]
        luma = 0.65 * float(np.mean(top1)) + 0.35 * float(np.percentile(top1, 90))
        if luma < 17.5:
            return 0.0, False
        gx = float(np.mean(np.abs(np.diff(top1, axis=1))))
        gy = float(np.mean(np.abs(np.diff(top1, axis=0))))
        edge_score = min(1.0, (gx + gy) / 25.0)
        luma_score = min(1.0, max(0.1, (luma - 17.0) / 95.0))

        motion_score = 0.22
        if len(raw) >= need * 2:
            img2 = np.frombuffer(raw[need : need * 2], dtype=np.uint8).reshape(h_s, w_s).astype(np.float32)
            top2 = img2[: int(h_s * 0.78), :]
            if float(np.mean(top2)) < 15.0:
                return 0.0, False
            mad = float(np.mean(np.abs(top2 - top1)))
            motion_score = min(1.0, mad / 22.0)

        return (0.42 * motion_score + 0.35 * edge_score + 0.23 * luma_score), True
    except Exception:
        return 0.35, True


def _find_quotes_near(segments: List[dict], center_sec: float, radius_sec: float = 12.0) -> Tuple[str, float]:
    """Find the most dramatic dialogue quote and its exact start timestamp near `center_sec`."""
    best_q = ""
    best_st = center_sec
    best_sc = -1.0
    for s in segments or []:
        st = float(s.get("start", 0.0))
        if abs(st - center_sec) > radius_sec:
            continue
        txt = str(s.get("translation") or s.get("text") or "").strip()
        if not txt:
            continue
        sc = 0.1 + 0.25 * len(_CURIOSITY_CLIMAX_RE.findall(txt))
        if "!" in txt or "！" in txt or "?" in txt or "？" in txt:
            sc += 0.25
        if 8 <= len(txt) <= 85:
            sc += 0.15
        sc -= abs(st - center_sec) * 0.01
        if sc > best_sc:
            best_sc = sc
            best_q = txt[:150]
            best_st = st
    return best_q, best_st


def select_climax_hook_candidates(
    video_path: str,
    segments: List[dict],
    ep_start: float,
    ep_end: float,
    safe_visual_end: Optional[float] = None,
    story_chapters: Optional[List[dict]] = None,
) -> Dict[str, Any]:
    """Find the top anti-spoiler climax turning points (`25%..82%`) combining analyzed story chapters,
    dialogue conflict signals, audio transient punch, and visual motion."""
    eff_end = min(float(ep_end), float(safe_visual_end)) if safe_visual_end else float(ep_end)
    eff_span = max(8.0, eff_end - ep_start)

    if eff_span >= 45.0:
        win_lo = ep_start + 0.25 * eff_span
        win_hi = min(eff_end - 5.2, ep_start + 0.83 * eff_span)
    else:
        win_lo = ep_start + 0.18 * eff_span
        win_hi = max(win_lo + 2.0, eff_end - 4.5)
    win_hi = max(win_lo + 2.0, win_hi)

    cand_pool: List[dict] = []

    # Layer A: Story-Chapter Turning Points (HIGHEST PRIORITY when AI has already analyzed the movie's plot!)
    for ch in story_chapters or []:
        cs = float(ch.get("scene_start", ch.get("anchor_sec", -1.0)))
        ce = float(ch.get("scene_end", cs + 12.0))
        nar = str(ch.get("narration") or "").strip()
        if cs < win_lo or cs > win_hi or not nar:
            continue
        mid_t = float(np.clip(cs + min(8.0, max(0.5, (ce - cs) * 0.25)), win_lo, win_hi))
        near_q, q_st = _find_quotes_near(segments, mid_t, radius_sec=min(25.0, max(10.0, (ce - cs) * 0.5)))
        pick_t = float(np.clip(q_st if near_q else mid_t, win_lo, win_hi))
        hits = len(_CURIOSITY_CLIMAX_RE.findall(nar)) + len(_CURIOSITY_CLIMAX_RE.findall(near_q))
        t_score = 0.48 + min(0.52, hits * 0.16)
        if "!" in nar or "?" in nar:
            t_score += 0.10
        cand_pool.append({
            "start": round(max(ep_start, pick_t - 0.12), 2),
            "dur": 4.05,
            "quote": near_q,
            "plot_event": nar[:220],
            "text_score": t_score,
        })

    # Layer B: Raw Transcript Conflict Peaks inside `[25%..83%]`
    for s in segments or []:
        st = float(s.get("start", 0.0))
        en = float(s.get("end", st + 2.5))
        txt = str(s.get("translation") or s.get("text") or "").strip()
        if st < win_lo or st > win_hi or not txt:
            continue
        hits = len(_CURIOSITY_CLIMAX_RE.findall(txt))
        t_score = 0.20 + min(0.55, hits * 0.22)
        if "!" in txt or "！" in txt:
            t_score += 0.18
        if "?" in txt or "？" in txt:
            t_score += 0.12
        if 10 <= len(txt) <= 85:
            t_score += 0.12
        clip_dur = float(np.clip(en - st + 0.45, 3.6, 4.25))
        cand_pool.append({
            "start": round(max(ep_start, st - 0.12), 2),
            "dur": round(clip_dur, 2),
            "quote": txt[:150],
            "plot_event": "",
            "text_score": t_score,
        })

    # Layer C: 5 Evenly-spaced visual/action anchors across `[30%..78%]`
    for frac in (0.32, 0.45, 0.57, 0.68, 0.78):
        t_g = round(float(np.clip(ep_start + eff_span * frac, win_lo, win_hi)), 2)
        near_q, _ = _find_quotes_near(segments, t_g, radius_sec=6.0)
        cand_pool.append({
            "start": t_g,
            "dur": 4.0,
            "quote": near_q,
            "plot_event": "",
            "text_score": 0.25 + (0.10 if near_q else 0.0),
        })

    # Deduplicate within 12s buckets (keeping highest text_score)
    cand_pool.sort(key=lambda x: x["text_score"], reverse=True)
    shortlist: List[dict] = []
    min_bucket = max(8.0, min(35.0, (win_hi - win_lo) * 0.05))
    for c in cand_pool:
        if all(abs(c["start"] - prev["start"]) >= min_bucket for prev in shortlist):
            shortlist.append(c)
        if len(shortlist) >= 9:
            break

    # Multi-modal Audio Punch + 2-Frame Visual Motion & Contrast check
    for c in shortlist:
        aud_s = _probe_slice_audio_impact(video_path, c["start"], c["dur"])
        vis_s, is_lit = _probe_clip_visual_action(video_path, c["start"])
        c["is_lit"] = is_lit
        c["total_score"] = (0.48 * c["text_score"] + 0.28 * aud_s + 0.24 * vis_s) if is_lit else -1.0

    lit_cands = [c for c in shortlist if c.get("is_lit", True)] or shortlist
    lit_cands.sort(key=lambda x: x.get("total_score", 0.0), reverse=True)

    best = lit_cands[0]
    min_sep = max(6.0, min(30.0, (win_hi - win_lo) * 0.11))
    montage_pts: List[float] = []
    for c in lit_cands:
        if abs(c["start"] - best["start"]) >= 4.8 and all(abs(c["start"] - m) >= min_sep for m in montage_pts):
            montage_pts.append(c["start"])
        if len(montage_pts) >= 5:
            break

    for frac in (0.35, 0.48, 0.60, 0.72, 0.80):
        if len(montage_pts) >= 5:
            break
        pt = round(float(np.clip(ep_start + eff_span * frac, win_lo, win_hi)), 2)
        if all(abs(pt - m) >= 4.5 for m in montage_pts) and abs(pt - best["start"]) >= 4.2:
            montage_pts.append(pt)
    montage_pts.sort()

    return {
        "cold_open_start": round(float(best["start"]), 2),
        "cold_open_end": round(min(eff_end - 0.4, float(best["start"]) + float(best["dur"])), 2),
        "cold_open_quote": str(best.get("quote") or "").strip(),
        "cold_open_plot": str(best.get("plot_event") or "").strip(),
        "montage_anchors": montage_pts[:5],
        "top_moments": [
            {
                "id": idx,
                "ts": c["start"],
                "dur": c["dur"],
                "quote": c.get("quote", ""),
                "plot_event": c.get("plot_event", ""),
                "score": round(float(c.get("total_score", 0.0)), 3),
            }
            for idx, c in enumerate(lit_cands[:5])
        ],
    }


def maybe_apply_story_bridge(
    first_narration: str,
    target_lang: str = "vi",
    custom_bridge: str = "",
) -> str:
    """Prepend a smooth cinematic flashback lead-in to Chapter 1 after the Cold-Open Climax Hook."""
    txt = (first_narration or "").strip()
    if not txt or _ALREADY_HAS_BRIDGE_RE.search(txt):
        return txt
    br = (custom_bridge or "").strip()
    if br:
        if br[-1] not in ".!?…—。！？":
            br += "."
        return f"{br} {txt}"
    default_br = _DEFAULT_BRIDGE_BY_LANG.get(target_lang, _DEFAULT_BRIDGE_BY_LANG["en"])
    return f"{default_br} {txt}"


def _build_proportional_clause_subs(
    text: str,
    start_sec: float,
    spoken_dur_sec: float,
    max_chars: int = 72,
) -> List[dict]:
    """Split spoken Hook dialogue/narration into crisp 1–2 line breath-clause subtitles aligned 1:1 with voice."""
    from . import tts
    clean = (text or "").strip()
    if not clean:
        return []
    clauses = tts.split_narration_into_breath_clauses(clean, max_chars=max_chars) or [clean]
    tot_ch = max(1, sum(len(c) for c in clauses))
    cur_t = float(start_sec)
    span = max(0.55, float(spoken_dur_sec))
    events: List[dict] = []
    for cl in clauses:
        d_cl = span * (len(cl) / float(tot_ch))
        end_t = cur_t + max(0.42, d_cl - 0.03)
        events.append({
            "start": round(cur_t, 3),
            "end": round(end_t, 3),
            "text": cl,
            "translation": cl,
        })
        cur_t += d_cl
    return events


def generate_opening_hook_plan(
    video_path: str,
    segments: List[dict],
    ep_start: float,
    ep_end: float,
    hook_mode: str = "climax_combo",
    target_lang: str = "vi",
    movie_title: str = "",
    synopsis_hint: str = "",
    story_chapters: Optional[List[dict]] = None,
    glossary: Optional[Dict[str, str]] = None,
    ep_index: int = 1,
    ep_total: int = 1,
    prev_cliffhanger: str = "",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    safe_visual_end: Optional[float] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Optional[dict]:
    """Act as Chief Viral Hook Editor: pick the movie's #1 curiosity-triggering turning point (`25%..82%`),
    translate & voice the opening climax punchline (`cold_open_spoken`), craft a gripping plot-specific
    cliffhanger (`hook_narration`), and write a seamless flashback bridge (`story_bridge`) into Chapter 1."""
    mode = (hook_mode or "climax_combo").strip().lower()
    if mode in ("off", "none", ""):
        return None

    eff_end = min(float(ep_end), float(safe_visual_end)) if safe_visual_end else float(ep_end)
    cands = select_climax_hook_candidates(
        video_path=video_path,
        segments=segments,
        ep_start=ep_start,
        ep_end=ep_end,
        safe_visual_end=safe_visual_end,
        story_chapters=story_chapters,
    )
    from . import llm_engine
    t_code, en_spec, nat_name, _pron = llm_engine.get_llm_lang_spec(target_lang)
    lang_obj = config.LANGUAGES.get(t_code, config.LANGUAGES["vi"])
    lang_name = lang_obj.name
    top_moments: List[dict] = list(cands.get("top_moments") or [])

    ch1_opening = ""
    if story_chapters:
        ch1_opening = str(story_chapters[0].get("narration") or "").strip()[:260]
    elif segments:
        ch1_opening = " | ".join(
            str(s.get("text") or "").strip() for s in segments[:12] if str(s.get("text") or "").strip()
        )[:260]

    char_hint = ""
    if glossary:
        char_hint = ", ".join(f"{k} -> {v}" for k, v in list(glossary.items())[:10])

    if t_code == "vi":
        cands_block = "\n".join(
            f"[{m['id']}] @{m['ts']:.1f}s | Tình tiết: {m.get('plot_event') or '(Cao trào giữa phim)'} | Thoại gốc tại cảnh: \"{m.get('quote') or ''}\""
            for m in top_moments
        )
        ep_ctx = ""
        if ep_total > 1 and ep_index >= 2 and prev_cliffhanger.strip():
            ep_ctx = (
                f"\nLưu ý đây là Tập {ep_index}/{ep_total}. Cuối tập trước đang dừng ở nút thắt: \"{prev_cliffhanger.strip()[:200]}\". "
                "Trong `hook_narration`, hãy nối nhanh biến cố tập trước rồi đẩy thẳng vào cú ngoặt bùng nổ nhất của tập này!"
            )
        mode_guide = {
            "climax_combo": (
                "Chế độ HOOK KÉP 3 NHỊP CHUẨN KÊNH REVIEW TRIỆU VIEW:\n"
                "1. `cold_open_spoken` (12–22 từ): BẮT BUỘC dịch thoát ý hoặc biên tập câu thoại/lời thốt lên kịch tính nhất ngay tại cảnh cao trào đã chọn sang "
                f"{lang_name} để GIỌNG AI LỒNG TIẾNG NGAY GIÂY 00:00. TUYỆT ĐỐI KHÔNG để tiếng nước ngoài hay để trống!\n"
                "2. `hook_narration` (38–56 từ): Lời dẫn cao trào cực cuốn bám sát TÊN NHÂN VẬT & CỐT TRUYỆN THẬT của bộ phim này! "
                "Mở bằng sự đối lập/nghịch lý gây sốc của nhân vật chính ➔ hé lộ bước ngoặt kịch tính nhất giữa phim ➔ kết bằng 1 câu hỏi bỏ lửng (Open Loop) kích thích tò mò tột độ, TUYỆT ĐỐI KHÔNG tiết lộ kết cục cuối phim."
            ),
            "flash_narrator": (
                "Chế độ HOOK THUYẾT MINH DỒN DẬP:\n"
                "1. `cold_open_spoken`: Để chuỗi rỗng \"\".\n"
                f"2. `hook_narration` (42–60 từ bằng {lang_name}): Lao thẳng vào biến cố sốc nhất của nhân vật chính trong phim, nêu rõ tình thế ngàn cân treo sợi tóc hoặc cú lật ngược số phận không tưởng, rồi gài câu hỏi bỏ lửng kích thích tò mò cực mạnh trước khi vào phim."
            ),
            "paradox_question": (
                "Chế độ HOOK NGHỊCH LÝ ĐIỆN ẢNH:\n"
                "1. `cold_open_spoken`: Để chuỗi rỗng \"\".\n"
                f"2. `hook_narration` (36–54 từ bằng {lang_name}): Đặt ngay một giả định hoặc nghịch lý gai góc gắn trực tiếp với lựa chọn của nhân vật chính trong phim, khơi gợi chiều sâu tò mò muốn giải mã toàn bộ câu chuyện."
            ),
        }.get(mode, "")
        sys_prompt = (
            "Bạn là Đạo diễn Biên tập Hook Mở Màn cho kênh Tóm Tắt & Review Phim triệu view. Ngôn ngữ xuất: Tiếng Việt.\n"
            "Nhiệm vụ: Chọn đúng ĐỈNH CAO TRÀO GÂY TÒ MÒ NHẤT ở giữa phim (từ danh sách ứng viên [0]..[4]), dịch & lồng tiếng câu mở màn ngay giây đầu tiên, "
            "viết lời dẫn Hook gài nút thắt cực cuốn bám chặt nhân vật thật của phim (CẤM viết văn mẫu chung chung sáo rỗng!), rồi viết câu dẫn chuyển mượt vào cảnh đầu phim.\n"
            f"{mode_guide}{ep_ctx}\n"
            "3. `story_bridge` (8–16 từ bằng Tiếng Việt): Câu dẫn chuyển mạch tự nhiên sau tiếng Bass Drop để đưa khán giả từ cảnh cao trào vừa xem quay ngược về cảnh mở đầu Chương 1.\n"
            "4. `vi_meaning`: Để chuỗi rỗng \"\".\n"
            "Trả về ĐÚNG 1 JSON object hợp lệ duy nhất:\n"
            '{"chosen_id": 0, "cold_open_spoken": "...", "hook_narration": "...", "story_bridge": "...", "vi_meaning": ""}'
        )
        user_prompt = (
            f"Tên phim: {movie_title or Path(video_path).stem}\n"
            f"Nhân vật & Xưng hô: {char_hint or '(Tự nhận diện từ tóm tắt)'}\n"
            f"Tóm tắt cốt truyện chính: {synopsis_hint[:650]}\n"
            f"Cảnh mở đầu Chương 1 (để bắc cầu `story_bridge` khớp mạch): {ch1_opening}\n\n"
            f"=== 5 ỨNG VIÊN ĐỈNH CAO TRÀO GIỮA PHIM (25%–82% · CHỐNG LỘ KẾT) ===\n{cands_block or '(Chưa có ứng viên)'}"
        )
    else:
        cands_block = "\n".join(
            f"[{m['id']}] @{m['ts']:.1f}s | Plot event: {m.get('plot_event') or '(Mid-movie climax)'} | Source quote: \"{m.get('quote') or ''}\""
            for m in top_moments
        )
        ep_ctx = ""
        if ep_total > 1 and ep_index >= 2 and prev_cliffhanger.strip():
            ep_ctx = (
                f"\nNote: This is Episode {ep_index}/{ep_total}. Previous episode cliffhanger: \"{prev_cliffhanger.strip()[:200]}\". "
                "Bridge quickly from that cliffhanger into this episode's sharpest turning point!"
            )
        mode_guide = {
            "climax_combo": (
                "3-BEAT COLD-OPEN CLIMAX HOOK:\n"
                f"1. `cold_open_spoken` (10–20 words in {en_spec}): Translate/adapt the sharpest dramatic line or exclamation at the chosen climax moment into natural spoken {en_spec} ({nat_name}) for immediate AI voiceover at 00:00. NEVER leave empty or in another language!\n"
                f"2. `hook_narration` (36–55 words in {en_spec}): Plot-specific cliffhanger narration naming the real protagonist & central mid-movie twist, ending with an irresistible Open-Loop curiosity question WITHOUT spoiling the ending."
            ),
            "flash_narrator": (
                "FAST-CUT NARRATOR HOOK:\n"
                "1. `cold_open_spoken`: Set to \"\".\n"
                f"2. `hook_narration` (40–58 words in {en_spec}): Plunge straight into the protagonist's highest-stakes crisis and end on an Open-Loop curiosity question."
            ),
            "paradox_question": (
                "CINEMATIC PARADOX QUESTION HOOK:\n"
                "1. `cold_open_spoken`: Set to \"\".\n"
                f"2. `hook_narration` (35–52 words in {en_spec}): Open with a gripping moral/psychological paradox tied directly to the protagonist's fateful choice."
            ),
        }.get(mode, "")
        sys_prompt = (
            f"You are a Chief Viral Cold-Open Hook Editor for a multi-million-view Movie Recap channel. MANDATORY OUTPUT LANGUAGE: {en_spec} ({nat_name}).\n"
            f"CRITICAL RULE: `cold_open_spoken`, `hook_narration`, and `story_bridge` MUST be written 100% in {en_spec} ({nat_name}) — NEVER output Vietnamese in those fields even if the film title or source quotes are in Vietnamese/Chinese!\n"
            "Pick the #1 curiosity-inducing mid-movie climax candidate [0]..[4] and write specific, non-generic hook lines.\n"
            f"{mode_guide}{ep_ctx}\n"
            f"3. `story_bridge` (8–16 words in {en_spec}): Smooth flashback transition sentence after the Bass Drop guiding viewers back to Chapter 1.\n"
            "4. `vi_meaning`: Vietnamese translation of `hook_narration` for the creator's reference.\n"
            "Return ONLY one valid JSON object:\n"
            '{"chosen_id": 0, "cold_open_spoken": "...", "hook_narration": "...", "story_bridge": "...", "vi_meaning": "..."}'
        )
        user_prompt = (
            f"TARGET LANGUAGE FOR ALL SPOKEN FIELDS: {en_spec} ({nat_name}) ONLY.\n"
            f"Movie Title: {movie_title or Path(video_path).stem}\n"
            f"Characters: {char_hint or '(Infer from synopsis)'}\n"
            f"Main Synopsis: {synopsis_hint[:650]}\n"
            f"Chapter 1 Opening (for `story_bridge` continuity): {ch1_opening}\n\n"
            f"=== 5 MID-MOVIE CLIMAX CANDIDATES (25%–82% · ANTI-SPOILER) ===\n{cands_block or '(None)'}"
        )

    chosen_idx = 0
    cold_spoken = ""
    hook_nar = ""
    story_bridge = ""
    vi_meaning = ""

    try:
        raw_resp = llm_engine.generate_llm_response(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            ai_mode=ai_mode,
            offline_model_key=offline_model_key,
            json_mode=True,
            log=log,
        )
        parsed = llm_engine._extract_json_obj(raw_resp)
        if isinstance(parsed, dict):
            c_id = int(parsed.get("chosen_id", 0) or 0)
            if 0 <= c_id < len(top_moments):
                chosen_idx = c_id
            cold_spoken = str(parsed.get("cold_open_spoken") or parsed.get("cold_open_sub") or "").strip().strip("“”\"'")
            hook_nar = str(parsed.get("hook_narration") or "").strip()
            story_bridge = str(parsed.get("story_bridge") or "").strip()
            vi_meaning = str(parsed.get("vi_meaning") or "").strip()
    except Exception as e:
        if log:
            log(f"ℹ Biên tập Hook dự phòng theo cốt truyện phân đoạn ({e})...")

    picked_m = top_moments[chosen_idx] if (top_moments and 0 <= chosen_idx < len(top_moments)) else {
        "ts": cands["cold_open_start"],
        "dur": max(3.6, float(cands["cold_open_end"]) - float(cands["cold_open_start"])),
        "quote": cands.get("cold_open_quote", ""),
        "plot_event": cands.get("cold_open_plot", ""),
    }
    cs_final = round(float(picked_m["ts"]), 2)
    ce_final = round(min(eff_end - 0.4, cs_final + float(picked_m.get("dur") or 4.0)), 2)

    # Plot-aware deterministic fallback (NEVER generic meaningless boilerplate if story_chapters or synopsis exists!)
    if not hook_nar:
        plot_ev = str(picked_m.get("plot_event") or synopsis_hint or "").strip()
        if t_code == "vi" and plot_ev:
            clean_ev = plot_ev.rstrip(".!?…")
            hook_nar = (
                f"{clean_ev}! Chuyện gì đã thực sự xảy ra để dẫn tới bước ngoặt chấn động không ai lường trước này, "
                "và liệu cuộc đời nhân vật sẽ rẽ sang hướng nào tiếp theo?"
            )
        elif t_code in ("en", "en-GB") and plot_ev and not llm_engine.is_wrong_output_language(plot_ev, t_code):
            clean_ev = plot_ev.rstrip(".!?…")
            hook_nar = (
                f"{clean_ev}! What hidden truth triggered this shocking turning point, "
                "and how could anyone survive what comes next?"
            )
        else:
            fb_map = {
                "vi": (
                    "Không ai ngờ chỉ một bước ngoặt định mệnh lại lật ngược hoàn toàn cục diện tưởng chừng đã an bài! "
                    "Bí mật động trời nào đang ẩn giấu phía sau, và cái giá phải trả sẽ lớn đến nhường nào?"
                ),
                "ja": "誰も予想しなかった運命の転換点が、すべての常識を覆していく！その裏に隠された衝撃の秘密とは一体何なのか？",
                "ko": "아무도 예상치 못한 단 한 번의 결정적 순간이 모든 운명을 뒤집어 놓습니다! 과연 그 뒤에 숨겨진 충격적인 진실은 무엇일까요?",
                "en": "One unthinkable turning point flips everything upside down in an instant! What hidden secret triggered it all?",
                "en-GB": "One unthinkable turning point turns everything upside down in an instant! What hidden secret triggered it all?",
            }
            hook_nar = fb_map.get(t_code, fb_map["en"])

    # Guarantee `cold_open_spoken` is ALWAYS voiced in `t_code` when `mode == "climax_combo"`!
    if mode == "climax_combo" and not cold_spoken:
        raw_q = str(picked_m.get("quote") or "").strip()
        plot_ev = str(picked_m.get("plot_event") or "").strip()
        if t_code == "vi":
            if raw_q and re.search(r"[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]", raw_q.lower()):
                cold_spoken = raw_q[:95]
            elif plot_ev:
                first_clause = re.split(r"[.!?;]", plot_ev)[0].strip()
                cold_spoken = f"Không thể tin nổi! {first_clause}!"[:110]
            else:
                cold_spoken = "Không thể tin nổi! Khoảnh khắc định mệnh này sẽ thay đổi tất cả mãi mãi!"
        elif t_code == "ja":
            cold_spoken = "まさか、こんな衝撃の展開が待ち受けていたとは！"
        elif t_code == "ko":
            cold_spoken = "도대체 어떻게 단 한순간에 모든 판도가 뒤집힌 걸까요?!"
        else:
            cold_spoken = "Wait—how did everything spiral into this exact turning point?!"

    if not story_bridge:
        story_bridge = _DEFAULT_BRIDGE_BY_LANG.get(t_code, _DEFAULT_BRIDGE_BY_LANG["en"])
    if t_code == "vi":
        vi_meaning = ""

    # Final Post-Generation Hard Language Verification on all 3 spoken Hook beats!
    spoken_triplet = llm_engine.enforce_texts_target_language(
        [cold_spoken, hook_nar, story_bridge],
        t_code,
        ai_mode=ai_mode,
        offline_model_key=offline_model_key,
        context_note=char_hint,
        log=log,
    )
    cold_spoken, hook_nar, story_bridge = spoken_triplet[0], spoken_triplet[1], spoken_triplet[2]

    # Ensure montage_anchors excludes cs_final so Beat 2 cuts across fresh distinct climax angles!
    m_anchors = [float(a) for a in (cands.get("montage_anchors") or []) if abs(float(a) - cs_final) >= 4.0]
    for m_it in top_moments:
        t_m = float(m_it["ts"])
        if abs(t_m - cs_final) >= 4.5 and all(abs(t_m - x) >= 4.5 for x in m_anchors):
            m_anchors.append(t_m)
    if not m_anchors:
        m_anchors = [round(min(eff_end - 4.5, cs_final + 6.5), 2)]
    m_anchors = sorted(m_anchors[:5])

    emo = "mysterious" if mode == "paradox_question" else "climax"
    if log:
        log(
            f"🔥 Đạo diễn Hook Mở Màn ({mode}) đã biên tập cao trào @{int(cs_final)//60:02d}:{int(cs_final)%60:02d} "
            f"(đã dịch & lồng tiếng mở màn + gài nút thắt dẫn vào phim)!"
        )

    return {
        "hook_mode": mode,
        "emotion": emo,
        "cold_open_start": cs_final,
        "cold_open_end": ce_final,
        "cold_open_quote": str(picked_m.get("quote") or "").strip(),
        "cold_open_spoken": cold_spoken,
        "cold_open_sub": cold_spoken,
        "hook_narration": hook_nar,
        "story_bridge": story_bridge,
        "vi_meaning": vi_meaning,
        "montage_anchors": m_anchors,
    }


def render_recap_opening_hook_parts(
    hook_plan: dict,
    src_video: str,
    info: dict,
    tmp_dir: Path,
    enc_flags: List[str],
    hw_in_flags: List[str],
    speak_fn: Callable[[str, Path, str], None],
    speech_lead_in_s: float = 0.08,
    orig_audio_mode: str = "smart_duck",
    orig_audio_vol: float = 0.10,
    shield_mode: str = "off",
    banner_style: str = "starry_gold",
    apply_spatial_in_parts: bool = True,
) -> Tuple[List[Path], List[dict], float, List[dict]]:
    """Render 1 or 2 GPU-encoded MP4 segments for the 3-Beat Cold-Open Hook + Sub-Bass Drop Transition.
    Both Beat 1 (`cold_open_spoken`) and Beat 2 (`hook_narration`) are 100% voiced in the target language
    with synchronized breath-clause subtitles, ducked movie SFX, and optional 6-Layer Copyright Shield!"""
    from . import copyright_shield, tts

    raw_W = int(info["width"]) - (int(info["width"]) % 2)
    raw_H = int(info["height"]) - (int(info["height"]) % 2)
    has_aud = bool(info.get("has_audio"))
    full_dur = max(10.0, float(info.get("duration") or 120.0))
    shield_on = copyright_shield.is_shield_active(shield_mode)
    if (shield_mode or "").strip().lower() == "hollywood_max":
        orig_audio_mode = "mute"
        orig_audio_vol = 0.0
    if shield_on and apply_spatial_in_parts:
        W, H, _ = copyright_shield.compute_shield_canvas_dims(raw_W, raw_H, shield_mode, banner_style)
    else:
        W, H = raw_W, raw_H
    fps_str, fps_v = copyright_shield.get_shield_cfr_fps(shield_mode, float(info.get("fps") or 25.0))
    base_scale_vf = f"scale={W}:{H},setsar=1"
    dlg_anchors = hook_plan.get("dialogue_anchors") if isinstance(hook_plan.get("dialogue_anchors"), list) else None

    out_parts: List[Path] = []
    out_subs: List[dict] = []
    out_meta: List[dict] = []
    cursor = 0.0
    mode = str(hook_plan.get("hook_mode") or "climax_combo")
    used_first_voice_call = False

    # ── Nhịp 1 (`climax_combo`): Climax Cold-Open WITH Translated & Voiced Dramatic Line! ──
    cold_txt = str(hook_plan.get("cold_open_spoken") or hook_plan.get("cold_open_sub") or "").strip()
    if mode == "climax_combo" and cold_txt:
        cs = float(hook_plan["cold_open_start"])
        cold_voice_wav = tmp_dir / "hook_00_cold_voice.wav"
        speak_fn(cold_txt, cold_voice_wav, "climax")
        used_first_voice_call = True

        cold_mono = tts.normalize_narrator_loudness(media.load_audio(str(cold_voice_wav), SR, 1)[0], target_rms=0.205)
        cold_spoken_s = len(cold_mono) / float(SR)
        tail_cold = 0.12 if shield_on else 0.20
        cold_beat_dur = max(2.4, round(0.10 + cold_spoken_s + tail_cold, 3))
        n_cold = int(round(cold_beat_dur * SR))

        cold_nar_1d = np.zeros(n_cold, dtype=np.float32)
        c_lead = min(n_cold, int(round(0.10 * SR)))
        c_take = min(n_cold - c_lead, len(cold_mono))
        if c_take > 0:
            cold_nar_1d[c_lead : c_lead + c_take] = cold_mono[:c_take]

        cold_mix = np.zeros((2, n_cold), dtype=np.float32)
        if has_aud and orig_audio_mode != "mute":
            bed_mode = "sfx_stem" if orig_audio_mode in ("sfx_stem", "smart_duck") else orig_audio_mode
            bg_cold = bgm_studio.load_processed_movie_subshot_audio(
                src_video, cs, cold_beat_dur, visual_speed=1.0, orig_audio_mode=bed_mode
            )
            b_take = min(n_cold, bg_cold.shape[1])
            bed_st = np.zeros((2, n_cold), dtype=np.float32)
            if b_take > 0:
                bed_st[:, :b_take] = bg_cold[:, :b_take]
            duck_c = bgm_studio.build_speech_ducking_gain(
                cold_nar_1d,
                base_vol=float(np.clip(max(orig_audio_vol, 0.14), 0.08, 0.32)),
                swell_ratio=1.55,
            )
            cold_mix += bed_st * duck_c[None, :]

        if c_take > 0:
            cold_mix += cold_nar_1d[None, :] * 1.06
        cold_mix = np.clip(np.nan_to_num(cold_mix, nan=0.0, posinf=0.0, neginf=0.0), -0.97, 0.97)
        raw_wav = tmp_dir / "hook_00_cold_mix.wav"
        media.save_wav(str(raw_wav), cold_mix, SR)

        raw_mp4 = tmp_dir / "part_hook_00_raw.mp4"
        if shield_on:
            c_shots = copyright_shield.plan_shield_wave_subshots(
                sst=cs,
                sen=min(full_dur, cs + 24.0),
                beat_dur=cold_beat_dur,
                ep_end=full_dur,
                shield_mode=shield_mode,
                seed_idx=101,
                dialogue_anchors=dlg_anchors,
            )
            copyright_shield.render_shield_subshots_part_mp4(
                src_video=src_video,
                subshots=c_shots,
                beat_dur=cold_beat_dur,
                out_mp4=str(raw_mp4),
                width=W,
                height=H,
                fps_str=fps_str,
                enc_flags=enc_flags,
                hw_in_flags=hw_in_flags,
                shield_mode=shield_mode,
                banner_style=banner_style,
                apply_spatial=apply_spatial_in_parts,
                seed_idx=101,
                audio_wav=str(raw_wav),
            )
        elif cold_beat_dur <= 4.35:
            vf_raw = (
                f"fps={fps_v:.3f},{base_scale_vf},"
                f"tpad=stop_mode=clone:stop_duration=0.45,trim=duration={cold_beat_dur:.4f},setpts=PTS-STARTPTS"
            )
            media.run([
                "ffmpeg", "-y", "-v", "error",
                *hw_in_flags,
                "-ss", f"{cs:.3f}", "-t", f"{cold_beat_dur + 0.65:.3f}", "-i", src_video,
                "-i", str(raw_wav),
                "-vf", vf_raw,
                "-map", "0:v:0", "-map", "1:a:0",
                *enc_flags, "-c:a", "aac", "-b:a", "192k",
                "-t", f"{cold_beat_dur:.4f}", str(raw_mp4),
            ])
        else:
            d1 = round(cold_beat_dur * 0.52, 4)
            d2 = round(cold_beat_dur - d1, 4)
            alt_cs = max(0.0, cs + 4.6) if (cs + 9.0) < full_dur else max(0.0, cs - 4.8)
            fc_c = (
                f"[0:v]fps={fps_v:.3f},{base_scale_vf},tpad=stop_mode=clone:stop_duration=0.4,trim=duration={d1:.4f},setpts=PTS-STARTPTS[cv0];"
                f"[1:v]fps={fps_v:.3f},{base_scale_vf},tpad=stop_mode=clone:stop_duration=0.4,trim=duration={d2:.4f},setpts=PTS-STARTPTS[cv1];"
                f"[cv0][cv1]concat=n=2:v=1:a=0,trim=duration={cold_beat_dur:.4f},setpts=PTS-STARTPTS[vout]"
            )
            media.run([
                "ffmpeg", "-y", "-v", "error",
                *hw_in_flags, "-ss", f"{cs:.3f}", "-t", f"{d1 + 0.6:.3f}", "-i", src_video,
                *hw_in_flags, "-ss", f"{alt_cs:.3f}", "-t", f"{d2 + 0.6:.3f}", "-i", src_video,
                "-i", str(raw_wav),
                "-filter_complex", fc_c,
                "-map", "[vout]", "-map", "2:a:0",
                *enc_flags, "-c:a", "aac", "-b:a", "192k",
                "-t", f"{cold_beat_dur:.4f}", str(raw_mp4),
            ])

        out_parts.append(raw_mp4)
        real_raw_d = float(media.probe(str(raw_mp4)).get("duration") or cold_beat_dur)
        if abs(real_raw_d - cold_beat_dur) > 0.4:
            real_raw_d = cold_beat_dur

        out_subs.extend(
            _build_proportional_clause_subs(
                cold_txt,
                start_sec=cursor + 0.10,
                spoken_dur_sec=min(real_raw_d - 0.15, cold_spoken_s),
                max_chars=68,
            )
        )
        out_meta.append({
            "scene_start": round(cs, 2),
            "scene_end": round(cs + min(4.2, real_raw_d), 2),
            "spoken_duration": round(real_raw_d, 2),
            "visual_speed": 1.0,
            "narration": f"[🔥 CẢNH GỐC HOOK 1.0x] {cold_txt}",
        })
        cursor += real_raw_d

    # ── Nhịp 2 & 3: Fast-Cut Climax Curiosity Narration + Sub-Bass Drop/Whoosh Transition ──
    nar_txt = str(hook_plan["hook_narration"]).strip()
    emo = str(hook_plan.get("emotion") or "climax")
    nar_wav = tmp_dir / "hook_01_nar_voice.wav"
    speak_fn(nar_txt, nar_wav, emo)
    _ = used_first_voice_call

    nar_mono = tts.normalize_narrator_loudness(media.load_audio(str(nar_wav), SR, 1)[0], target_rms=0.20)
    spoken_s = len(nar_mono) / float(SR)
    drop_cue = synthesize_cinematic_hook_drop(SR, duration_sec=0.46)
    drop_s = drop_cue.shape[1] / float(SR)
    beat_dur = max(2.4, round(speech_lead_in_s + spoken_s + drop_s + 0.08, 3))
    n_tot = int(round(beat_dur * SR))

    mix_a = np.zeros((2, n_tot), dtype=np.float32)
    nar_1d = np.zeros(n_tot, dtype=np.float32)
    lead_n = min(n_tot, int(round(speech_lead_in_s * SR)))
    take_n = min(n_tot - lead_n, len(nar_mono))
    if take_n > 0:
        nar_1d[lead_n : lead_n + take_n] = nar_mono[:take_n]

    anchors = list(hook_plan.get("montage_anchors") or [hook_plan["cold_open_start"]])
    if shield_on:
        subshots = copyright_shield.plan_shield_wave_subshots(
            sst=float(anchors[0]),
            sen=min(full_dur, max(float(anchors[-1]) + 16.0, float(anchors[0]) + 26.0)),
            beat_dur=beat_dur,
            ep_end=full_dur,
            shield_mode=shield_mode,
            seed_idx=102,
            preferred_anchors=[float(a) for a in anchors],
            dialogue_anchors=dlg_anchors,
        )
        vis_spd = round(float(np.mean([x[2] for x in subshots])), 2) if subshots else 1.12
        shot_dur = round(float(subshots[-1][1]), 4) if subshots else 1.5
    else:
        n_shots = max(2, min(max(len(anchors), 3), max(3, int(round(beat_dur / 2.05)))))
        shot_dur = round(beat_dur / float(n_shots), 4)
        vis_spd = 1.12 if mode != "paradox_question" else 1.04
        subshots = [(float(anchors[i % len(anchors)]), shot_dur, vis_spd) for i in range(n_shots)]

    eff_orig_v = 0.0 if orig_audio_mode == "mute" else float(np.clip(max(orig_audio_vol, 0.11), 0.0, 0.40))
    if has_aud and eff_orig_v > 0.002:
        bed = np.zeros((2, n_tot), dtype=np.float32)
        off_a = 0
        bed_m = "sfx_stem" if orig_audio_mode in ("sfx_stem", "smart_duck") else orig_audio_mode
        for s_st, s_od, s_vs in subshots:
            if off_a >= n_tot:
                break
            want_n = min(int(round(s_od * SR)), n_tot - off_a)
            if want_n <= 0:
                continue
            ch_a = bgm_studio.load_processed_movie_subshot_audio(
                src_video, s_st, s_od, visual_speed=s_vs, orig_audio_mode=bed_m
            )
            c_l = min(ch_a.shape[1], want_n)
            if c_l > 0:
                bed[:, off_a : off_a + c_l] += ch_a[:, :c_l]
            off_a += want_n
        duck = bgm_studio.build_speech_ducking_gain(nar_1d, base_vol=eff_orig_v, swell_ratio=1.5)
        mix_a += bed * duck[None, :]

    if take_n > 0:
        mix_a += nar_1d[None, :] * 1.05

    drop_start = min(max(0, lead_n + take_n - int(0.06 * SR)), max(0, n_tot - drop_cue.shape[1]))
    d_take = min(drop_cue.shape[1], n_tot - drop_start)
    if d_take > 0:
        mix_a[:, drop_start : drop_start + d_take] += drop_cue[:, :d_take]

    mix_a = np.clip(np.nan_to_num(mix_a, nan=0.0, posinf=0.0, neginf=0.0), -0.97, 0.97)
    mix_wav = tmp_dir / "hook_01_mix.wav"
    media.save_wav(str(mix_wav), mix_a, SR)

    hook_nar_mp4 = tmp_dir / "part_hook_01_nar.mp4"
    if shield_on:
        copyright_shield.render_shield_subshots_part_mp4(
            src_video=src_video,
            subshots=subshots,
            beat_dur=beat_dur,
            out_mp4=str(hook_nar_mp4),
            width=W,
            height=H,
            fps_str=fps_str,
            enc_flags=enc_flags,
            hw_in_flags=hw_in_flags,
            shield_mode=shield_mode,
            banner_style=banner_style,
            apply_spatial=apply_spatial_in_parts,
            seed_idx=102,
            audio_wav=str(mix_wav),
            fade_out_dur=0.28,
        )
    else:
        ff_cmd = ["ffmpeg", "-y", "-v", "error"]
        fc_parts = []
        concat_ins = []
        for k_i, (sk_st, sk_od, sk_vs) in enumerate(subshots):
            sk_read = sk_od * sk_vs + 0.85
            pts_k = f"(PTS-STARTPTS)/{sk_vs:.4f}" if abs(sk_vs - 1.0) >= 0.015 else "PTS-STARTPTS"
            ff_cmd += [*hw_in_flags, "-ss", f"{sk_st:.3f}", "-t", f"{sk_read:.3f}", "-i", src_video]
            fc_parts.append(
                f"[{k_i}:v]setpts={pts_k},fps={fps_v:.3f},{base_scale_vf},"
                f"tpad=stop_mode=clone:stop_duration=0.50,trim=duration={sk_od:.4f},setpts=PTS-STARTPTS[hv{k_i}]"
            )
            concat_ins.append(f"[hv{k_i}]")
        ff_cmd += ["-i", str(mix_wav)]
        fade_st = max(0.2, beat_dur - 0.30)
        fc_str = (
            ";".join(fc_parts)
            + f";{''.join(concat_ins)}concat=n={len(subshots)}:v=1:a=0,"
            + f"tpad=stop_mode=clone:stop_duration=0.50,trim=duration={beat_dur:.4f},setpts=PTS-STARTPTS,"
            + f"fade=t=out:st={fade_st:.3f}:d=0.28[vout]"
        )
        ff_cmd += [
            "-filter_complex", fc_str,
            "-map", "[vout]", "-map", f"{len(subshots)}:a:0",
            *enc_flags, "-c:a", "aac", "-b:a", "192k",
            "-t", f"{beat_dur:.4f}", str(hook_nar_mp4),
        ]
        media.run(ff_cmd)
    out_parts.append(hook_nar_mp4)

    real_nar_d = float(media.probe(str(hook_nar_mp4)).get("duration") or beat_dur)
    if abs(real_nar_d - beat_dur) > 0.45:
        real_nar_d = beat_dur

    out_subs.extend(
        _build_proportional_clause_subs(
            nar_txt,
            start_sec=cursor + speech_lead_in_s,
            spoken_dur_sec=min(real_nar_d - 0.14, spoken_s),
            max_chars=72,
        )
    )
    out_meta.append({
        "scene_start": round(float(anchors[0]), 2),
        "scene_end": round(float(anchors[-1]) + shot_dur, 2),
        "spoken_duration": round(real_nar_d, 2),
        "visual_speed": vis_spd,
        "narration": f"[🎯 LỜI DẪN HOOK] {nar_txt}",
    })
    cursor += real_nar_d

    return out_parts, out_subs, cursor, out_meta
