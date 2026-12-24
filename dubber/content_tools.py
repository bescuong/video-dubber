"""5-in-1 Content Creation Studio Tools (Accepting BOTH Local Files & Online Links!):

1. `✂️ Cắt Clip Ngắn AI` (Viral Shorts / Reels / TikTok Clipper with Karaoke/Line subs & Re-up frame)
2. `🎞 Tóm Tắt Phim AI` (Movie Recap Generator with Scene Matching & Voice Narration)
3. `📝 Sửa Video Theo Lời Nói` (Text-Based Video Editor + Auto Silence Cutter + Filler-Word Remover)
4. `🖼 Tách Khung Hình GPU` (Interval / Scene-Change / Evenly-Spaced / Timestamps + Contact Grid)
5. `📄 Trích Xuất Phụ Đề & Hashtag/Tóm Tắt` (SRT / VTT / ASS / LRC / Bilingual / Karaoke MP4)
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import bgm_studio, config, downloader, hook_director, llm_engine, media, omnivoice_tts, pipeline, reup, subtitles, tts

SR = 44100

# Common Vietnamese & English spoken filler tokens when standing alone between pauses
FILLER_WORDS_RE = re.compile(
    r"^(?:ờ+|ừm+|ừ+|à+|ờm+|uh+|um+|erm+|hmm+|ơ+|kiểu như)$",
    re.IGNORECASE,
)


def resolve_input_media(
    source_or_url: str,
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[str, str]:
    """Accept either a local file path or an online URL; returns `(local_video_path, clean_title)`."""
    src = (source_or_url or "").strip()
    if src.startswith(("http://", "https://")):
        if log:
            log("🌐 Đang tải tệp nguồn từ liên kết trực tuyến để xử lý...")
        tmp_dl_dir = Path(downloader.DownloaderSettings.load().save_dir)
        tmp_dl_dir.mkdir(parents=True, exist_ok=True)
        info = downloader.analyze_media_url(src, log=log, cancelled=cancelled)
        spec = downloader.DownloadTaskSpec(
            task_id=f"tool_{int(time.time()*1000)}",
            url=src,
            title=info.get("title", "Video"),
            media_mode="video_mp4_h264",
            quality_height=1080,
            save_dir=str(tmp_dl_dir),
            video_id_key=info.get("video_id_key", ""),
        )
        saved = downloader.execute_download_task(
            spec,
            on_log=log,
            stop_flag=(lambda: "cancel" if (cancelled and cancelled()) else ""),
        )
        return saved, info.get("title") or Path(saved).stem

    p = Path(src).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp nguồn: {src}")
    return str(p), p.stem


def _extract_embedded_or_sidecar_subs(
    video_path: str,
    log: Optional[Callable[[str], None]] = None,
) -> Optional[List[dict]]:
    """Instant (<2s, 0 GPU, 0 token) transcript loader from sidecar `.srt` OR embedded `.mkv/.mp4` soft subtitles."""
    p = Path(video_path).resolve()
    for srt_cand in (
        p.with_suffix(".srt"),
        p.with_suffix(".vi.srt"),
        p.with_suffix(".zh.srt"),
        p.with_suffix(".cn.srt"),
        p.with_suffix(".en.srt"),
    ):
        if srt_cand.is_file():
            segs = parse_srt_file(str(srt_cand))
            if len(segs) >= 2:
                if log:
                    log(f"📝 Đọc trực tiếp phụ đề rời có sẵn: {srt_cand.name} ({len(segs)} câu · 0s chờ)")
                return segs

    # Probe embedded text subtitle stream inside .mkv / .mp4 container
    try:
        import subprocess
        st = p.stat()
        sig = hashlib.md5(f"embsub|{p}|{st.st_mtime_ns}|{st.st_size}".encode("utf-8")).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / "VideoDubber_TranscriptCache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        emb_srt = cache_dir / f"{sig}_embedded.srt"

        if not emb_srt.is_file():
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            pr = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "s",
                    "-show_entries", "stream=index,codec_name", "-of", "json", str(p),
                ],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=8, creationflags=flags,
            )
            s_data = json.loads(pr.stdout or "{}")
            text_codecs = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
            has_text_sub = any(
                str(s_it.get("codec_name") or "").lower() in text_codecs
                for s_it in (s_data.get("streams") or [])
            )
            if not has_text_sub:
                return None
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(p), "-map", "0:s:0", "-f", "srt", str(emb_srt)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=35, check=True, creationflags=flags,
            )

        if emb_srt.is_file():
            segs = parse_srt_file(str(emb_srt))
            if len(segs) >= 8:
                if log:
                    log(f"📝 Trích xuất tức thì phụ đề mềm đóng gói sẵn trong video ({len(segs)} câu · 0% GPU)!")
                return segs
    except Exception:
        pass
    return None


def _transcribe_cached(
    video_path: str,
    whisper_model: str = "medium",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> Tuple[List[dict], str]:
    """Transcribe local video/audio with caching by `(filepath, mtime, size, whisper_model)`."""
    p = Path(video_path).resolve()
    st = p.stat()
    sig = hashlib.md5(f"{p}|{st.st_mtime_ns}|{st.st_size}|{whisper_model}".encode("utf-8")).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "VideoDubber_TranscriptCache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfile = cache_dir / f"{sig}.json"
    if cfile.is_file():
        try:
            d = json.loads(cfile.read_text(encoding="utf-8"))
            if log:
                log("⚡ Dùng lại bản nhận dạng lời nói đã lưu trong bộ nhớ đệm.")
            return d["segments"], d.get("lang", "vi")
        except Exception:
            pass

    fast_subs = _extract_embedded_or_sidecar_subs(str(p), log=log)
    if fast_subs:
        return fast_subs, "auto"

    info = media.probe(str(p))
    wav16 = cache_dir / f"{sig}_16k.wav"
    media.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-ac", "1", "-ar", "16000", str(wav16)])
    from .transcribe import transcribe
    segs, det_lang = transcribe(str(wav16), whisper_model, None, use_gpu, log or print, progress, info["duration"])
    wav16.unlink(missing_ok=True)
    cfile.write_text(json.dumps({"segments": segs, "lang": det_lang}, ensure_ascii=False), encoding="utf-8")
    return segs, det_lang


def _transcribe_slice_cached(
    video_path: str,
    start_sec: float,
    end_sec: float,
    total_duration: float,
    whisper_model: str = "medium",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> Tuple[List[dict], str]:
    """Stream-transcribe ONLY `[start_sec, end_sec]` of a 5h-30h movie (<250 MB temp disk, global timestamps)."""
    p = Path(video_path).resolve()
    s0 = max(0.0, float(start_sec))
    s1 = min(float(total_duration), max(s0 + 5.0, float(end_sec)))

    # If slice covers essentially the whole video (<= 45 min single movie), delegate to standard whole-file cache
    if s0 <= 1.0 and (total_duration - s1) <= 2.0 and total_duration <= 2700.0:
        return _transcribe_cached(
            str(p), whisper_model=whisper_model, use_gpu=use_gpu, log=log, progress=progress
        )

    # 1. Instant sidecar / embedded soft-subtitle slice (< 2s, 0 GPU!)
    fast_subs = _extract_embedded_or_sidecar_subs(str(p), log=log)
    if fast_subs:
        sliced = [
            s for s in fast_subs
            if float(s["end"]) > s0 + 0.2 and float(s["start"]) < s1 - 0.2
        ]
        if sliced:
            return sliced, "auto"

    st = p.stat()
    cache_dir = Path(tempfile.gettempdir()) / "VideoDubber_TranscriptCache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 2. Check if full-movie cache already exists
    full_sig = hashlib.md5(f"{p}|{st.st_mtime_ns}|{st.st_size}|{whisper_model}".encode("utf-8")).hexdigest()[:16]
    full_cfile = cache_dir / f"{full_sig}.json"
    if full_cfile.is_file():
        try:
            d_full = json.loads(full_cfile.read_text(encoding="utf-8"))
            sliced = [
                s for s in (d_full.get("segments") or [])
                if float(s["end"]) > s0 + 0.2 and float(s["start"]) < s1 - 0.2
            ]
            if sliced:
                if log:
                    log("⚡ Dùng ngay dữ liệu thoại lát cắt từ bộ nhớ đệm toàn phim.")
                return sliced, d_full.get("lang", "vi")
        except Exception:
            pass

    # 3. Per-episode slice cache (extracts only `-ss s0 -t dur` audio!)
    slice_sig = hashlib.md5(
        f"slice|{p}|{st.st_mtime_ns}|{st.st_size}|{whisper_model}|{int(round(s0))}|{int(round(s1))}".encode("utf-8")
    ).hexdigest()[:18]
    cfile = cache_dir / f"{slice_sig}.json"
    if cfile.is_file():
        try:
            d = json.loads(cfile.read_text(encoding="utf-8"))
            if log:
                log(f"⚡ Kế thừa bản bóc băng đã lưu đệm của khung giờ ({s0/60:.0f}p → {s1/60:.0f}p).")
            return d["segments"], d.get("lang", "vi")
        except Exception:
            pass

    slice_dur = max(5.0, s1 - s0)
    if log:
        log(f"🎙 Trích xuất âm thanh lát cắt ({s0/60:.1f}p → {s1/60:.1f}p · {slice_dur/60:.1f} phút gốc) để nhận dạng thoại...")
    wav16 = cache_dir / f"{slice_sig}_16k.wav"
    try:
        media.run([
            "ffmpeg", "-v", "error", "-y",
            "-ss", f"{s0:.3f}", "-t", f"{slice_dur:.3f}",
            "-i", str(p), "-ac", "1", "-ar", "16000", str(wav16),
        ])
        from .transcribe import transcribe
        local_segs, det_lang = transcribe(
            str(wav16), whisper_model, None, use_gpu, log or print, progress, slice_dur
        )
    finally:
        wav16.unlink(missing_ok=True)

    # Shift slice-local timestamps back to global movie timeline [s0 .. s1]
    global_segs: List[dict] = []
    for s in local_segs:
        gs = round(min(s1, s0 + float(s["start"])), 3)
        ge = round(min(s1, max(gs + 0.15, s0 + float(s["end"]))), 3)
        item = {"start": gs, "end": ge, "text": s["text"]}
        if s.get("words"):
            item["words"] = [
                {"s": round(s0 + float(w["s"]), 2), "e": round(min(s1, s0 + float(w["e"])), 2), "w": w["w"]}
                for w in s["words"]
            ]
        global_segs.append(item)

    cfile.write_text(json.dumps({"segments": global_segs, "lang": det_lang}, ensure_ascii=False), encoding="utf-8")
    return global_segs, det_lang


def parse_srt_file(srt_path: str) -> List[dict]:
    raw = Path(srt_path).read_text(encoding="utf-8-sig", errors="replace")
    segs = []
    time_re = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = [x.strip() for x in block.splitlines() if x.strip()]
        for i, ln in enumerate(lines):
            m = time_re.search(ln)
            if m:
                g = [int(x) for x in m.groups()]
                st = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000.0
                en = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000.0
                txt = " ".join(lines[i + 1 :]).strip()
                txt = re.sub(r"<[^>]+>", "", txt)
                if txt:
                    segs.append({"start": round(st, 3), "end": round(en, 3), "text": txt})
                break
    return segs


# =============================================================================
# TOOL 1: VIRAL SHORTS / REELS / TIKTOK CLIPPER
# =============================================================================
def find_viral_clips(
    source_or_url: str,
    duration_preset: str = "30-60",  # "15-30" | "30-60" | "60-90"
    max_clips: int = 6,
    whisper_model: str = "medium",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[str, List[dict], List[dict]]:
    """Analyze video & return `(local_video_path, all_segments, ranked_clips)`."""
    local_v, _title = resolve_input_media(source_or_url, log=log, cancelled=cancelled)
    segs, det_lang = _transcribe_cached(
        local_v, whisper_model=whisper_model, use_gpu=use_gpu, log=log,
        progress=(lambda f: progress(0.65 * f)) if progress else None,
    )
    if not segs:
        raise RuntimeError("Không nhận dạng được lời nói nào trong video để chấm điểm cắt clip.")

    parts = duration_preset.split("-")
    min_d = float(parts[0]) if len(parts) == 2 else 30.0
    max_d = float(parts[1]) if len(parts) == 2 else 60.0

    if log:
        log(f"🔥 Đang dùng AI chấm điểm tìm tối đa {max_clips} khoảnh khắc dễ viral ({min_d:.0f}–{max_d:.0f}s)...")
    clips = llm_engine.score_viral_shorts(
        segments=segs,
        min_dur=min_d,
        max_dur=max_d,
        max_clips=max_clips,
        target_lang=det_lang or "vi",
        ai_mode=ai_mode,
        offline_model_key=offline_model_key,
        log=log,
        cancelled=cancelled,
    )
    if progress:
        progress(1.0)
    return local_v, segs, clips


def export_viral_clips(
    video_path: str,
    all_segments: List[dict],
    selected_clips: List[dict],
    burn_sub_mode: str = "karaoke",  # "none" | "line" | "karaoke"
    reup_916: bool = True,
    logo_path: str = "",
    hide_old_sub_roi: Optional[Tuple[float, float, float, float]] = None,
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[str]:
    """Cut & render selected short clips into `<VideoName> - clips/`."""
    src_p = Path(video_path).resolve()
    clips_dir = src_p.parent / f"{src_p.stem} - clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    info = media.probe(str(src_p))
    W, H = info["width"], info["height"]
    enc = pipeline._pick_encoder(use_gpu, W, H)

    exported: List[str] = []
    for idx, cl in enumerate(selected_clips, 1):
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy cắt clip ngắn")
        st = max(0.0, float(cl["start"]))
        en = min(float(info["duration"]), float(cl["end"]))
        dur = max(1.0, en - st)
        safe_title = re.sub(r'[<>:"/\\|?*]+', "_", str(cl.get("title") or f"Clip {idx}")).strip()[:65]
        out_file = clips_dir / f"{media.sanitize_safe_stem(src_p.stem, 72)} - clip {idx} - {media.sanitize_safe_stem(safe_title, 48)}.mp4"

        if log:
            log(f"✂️ Đang xuất Clip {idx}/{len(selected_clips)}: {safe_title} ({dur:.1f}s)...")

        tmp_work = Path(tempfile.mkdtemp(prefix="vd_short_"))
        try:
            raw_cut = tmp_work / "cut.mp4"
            enc_cut = pipeline._enc_args(enc, 20, W, H, info["fps"])
            media.run([
                "ffmpeg", "-y", "-v", "error", "-ss", f"{st:.3f}", "-t", f"{dur:.3f}",
                "-i", str(src_p), *enc_cut, "-c:a", "aac", "-b:a", "192k", str(raw_cut)
            ])

            cur_video = raw_cut
            if hide_old_sub_roi or reup_916 or logo_path:
                framed = tmp_work / "framed.mp4"
                reup.render_standalone_reup(
                    video_path=str(cur_video),
                    out_path=str(framed),
                    aspect_code="9:16" if reup_916 else "original",
                    layout_code="blur_pad",
                    logo_path=logo_path,
                    hide_old_sub_roi=hide_old_sub_roi,
                    hide_old_sub_mode="blur" if hide_old_sub_roi else "none",
                    use_gpu=use_gpu,
                )
                cur_video = framed

            if burn_sub_mode in ("line", "karaoke"):
                clip_segs = []
                for s in all_segments:
                    if float(s["end"]) > st + 0.15 and float(s["start"]) < en - 0.15:
                        cs = max(0.0, float(s["start"]) - st)
                        ce = min(dur, float(s["end"]) - st)
                        clip_segs.append({
                            "start": cs,
                            "end": ce,
                            "text": s["text"],
                            "translation": s.get("translation") or s["text"],
                        })
                if clip_segs:
                    c_info = media.probe(str(cur_video))
                    cfg_s = config.Settings(
                        sub_style_mode="karaoke" if burn_sub_mode == "karaoke" else "standard",
                        sub_place_on_old=False,
                    )
                    ass_txt = subtitles.build_ass(
                        clip_segs, [], 4.0, c_info["width"], c_info["height"], "Arial", cfg_s
                    )
                    (tmp_work / "clip.ass").write_text(ass_txt, encoding="utf-8-sig")
                    enc_f = pipeline._enc_args(enc, 20, c_info["width"], c_info["height"], c_info["fps"])
                    subbed_p = tmp_work / "subbed.mp4"
                    import subprocess
                    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-v", "error", "-i", str(cur_video),
                            "-vf", "subtitles=clip.ass", *enc_f, "-c:a", "copy",
                            "-movflags", "+faststart", str(subbed_p)
                        ],
                        cwd=str(tmp_work),
                        check=True,
                        creationflags=flags,
                    )
                    cur_video = subbed_p

            stage_clip = Path(media.make_atomic_mp4_stage(out_file))
            try:
                media.run([
                    "ffmpeg", "-y", "-v", "error", "-i", str(cur_video),
                    "-c", "copy", "-f", "mp4", "-movflags", "+faststart", str(stage_clip)
                ])
                out_file = Path(media.commit_atomic_mp4_stage(stage_clip, out_file))
            finally:
                stage_clip.unlink(missing_ok=True)
            exported.append(str(out_file))
            try:
                from . import channel_tracker, social_hub
                social_hub.register_library_item(str(out_file), title=out_file.stem, source_url=str(src_p), kind="clip")
                channel_tracker.record_action_for_source(str(src_p), "clipped", output_path=str(out_file))
            except Exception:
                pass
        finally:
            shutil.rmtree(tmp_work, ignore_errors=True)

        if progress:
            progress(idx / len(selected_clips))

    return exported


# =============================================================================
# TOOL 2: AI MOVIE RECAP GENERATOR (`Tóm tắt phim...` — Natural 1.0x Multi-Shot Montage!)
# =============================================================================
def _refine_shot_window_no_flash(
    video_path: str,
    cand_start: float,
    shot_dur: float,
    zone_min: float,
    zone_max: float,
) -> float:
    """Inspect a tiny 160x90 @ 4fps grayscale window around `cand_start` to avoid starting on a black
    fade or landing a jarring camera cut 0.2s after the shot begins."""
    win_lo = max(0.0, max(zone_min, cand_start - 1.2))
    win_hi = max(win_lo + shot_dur, min(zone_max, cand_start + shot_dur + 1.2))
    span = win_hi - win_lo
    if span <= shot_dur + 0.25:
        return round(max(0.0, cand_start), 3)

    try:
        import subprocess
        sfps = 4.0
        w_s, h_s = 160, 90
        fsize = w_s * h_s
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        p = subprocess.run(
            [
                "ffmpeg", "-v", "error",
                "-ss", f"{win_lo:.3f}", "-t", f"{span:.3f}",
                "-i", video_path, "-an",
                "-vf", f"fps={sfps},scale={w_s}:{h_s}",
                "-f", "rawvideo", "-pix_fmt", "gray", "-",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=4, creationflags=flags,
        )
        n_f = len(p.stdout) // fsize
        if n_f < 4:
            return round(max(0.0, cand_start), 3)
        frames = np.frombuffer(p.stdout[: n_f * fsize], dtype=np.uint8).reshape(n_f, h_s, w_s).astype(np.float32)
        luma = np.mean(frames, axis=(1, 2))
        diffs = np.mean(np.abs(frames[1:] - frames[:-1]), axis=(1, 2))

        need_f = max(2, int(round(shot_dur * sfps)))
        if need_f >= n_f:
            return round(max(0.0, cand_start), 3)

        best_st = cand_start
        best_score = -1e9
        for si in range(0, n_f - need_f + 1):
            sub_luma = luma[si : si + need_f]
            sub_diff = diffs[si : si + need_f - 1]
            # Penalize black/dark fade frames and penalize abrupt camera hard-cuts (> 28 L1 jump) inside the sub-shot!
            dark_pen = float(np.sum(sub_luma < 16.0)) * 25.0
            hard_cuts = float(np.sum(sub_diff > 28.0)) * 18.0
            # Reward gentle natural cinema motion (diffs ~ 2..14) & proximity to dialogue anchor
            motion_good = float(np.mean(np.clip(sub_diff, 0.0, 14.0)))
            t_here = win_lo + si / sfps
            prox_pen = abs(t_here - cand_start) * 1.2
            sc = motion_good - dark_pen - hard_cuts - prox_pen
            if sc > best_score:
                best_score = sc
                best_st = t_here
        return round(max(0.0, best_st), 3)
    except Exception:
        return round(max(0.0, cand_start), 3)


RECAP_VISUAL_SPEED_PRESETS: List[Tuple[str, str]] = [
    ("auto_smart", "⚡ Tự động co giãn thông minh (1.05x–1.35x · Trọn pha diễn, chống chóng mặt)"),
    ("cinema_125", "🎬 Chuẩn kênh Review Phim (1.25x mượt năng động)"),
    ("action_145", "🔥 Nhịp nhanh hành động (1.45x thu nhiều diễn biến)"),
    ("orig_100", "🎞 Tốc độ phim gốc (1.00x)"),
]


def _plan_natural_recap_subshots(
    video_path: str,
    sst: float,
    sen: float,
    beat_dur: float,
    movie_dur: float,
    dialogue_segs: List[dict],
    prev_last_shot_end: float = 0.0,
    visual_speed_mode: str = "auto_smart",
    narration_text: str = "",
) -> List[Tuple[float, float, float]]:
    """Select 1..3 smooth sub-shots `[(src_start, out_screen_dur, v_speed), ...]` inside `[sst, sen]`
    whose exact output durations sum to `beat_dur`.

    Upgrades in v4.1:
    - Anti-Snowball Guard: `prev_last_shot_end` only nudges `eff_st` when overlapping locally (<18s),
      NEVER dragging subsequent chapters forward if one earlier cut jumped ahead!
    - Smart Cinema Speed (`1.00x .. 1.45x`): captures complete unbroken character actions without jump-cut
      choppiness AND without dizzying `3x-6x` fast-forwarding!
    - Keyword + Dialogue Density Anchor Scoring inside each visual sub-zone.
    """
    raw_st = max(0.0, float(sst))
    raw_en = min(movie_dur, max(raw_st + 2.0, float(sen)))
    raw_span = raw_en - raw_st

    # Local de-duplication only (prevents snowballing if an earlier chapter landed far ahead!)
    if prev_last_shot_end > raw_st and (prev_last_shot_end - raw_st) < min(18.0, raw_span * 0.55):
        eff_st = min(movie_dur - 1.8, prev_last_shot_end + 0.20)
    else:
        eff_st = raw_st
    if eff_st >= movie_dur - 1.8:
        eff_st = max(0.0, min(raw_st, movie_dur - max(2.0, beat_dur)))
    eff_en = min(movie_dur, max(eff_st + 1.8, raw_en))
    avail_span = max(1.0, eff_en - eff_st)

    vmode = (visual_speed_mode or "auto_smart").strip().lower()
    if vmode == "orig_100":
        fixed_sp = 1.00
    elif vmode == "cinema_125":
        fixed_sp = 1.25
    elif vmode == "action_145":
        fixed_sp = 1.45
    else:
        fixed_sp = None  # "auto_smart"

    ratio = avail_span / max(0.8, beat_dur)
    if fixed_sp is not None:
        v_sp = fixed_sp
    else:
        if ratio <= 1.06:
            v_sp = 1.04
        elif ratio <= 1.44:
            # Golden zone: play ONE single unbroken continuous shot gently sped up (1.06x..1.36x) -> 0 jump cuts!
            v_sp = float(np.clip(ratio * 0.97, 1.06, 1.36))
        else:
            v_sp = float(np.clip(1.20 + min(0.15, (ratio - 1.44) * 0.035), 1.20, 1.35))

    need_src_total = beat_dur * v_sp

    # Case 1: Single continuous unbroken shot covers the entire narration beat cleanly!
    if avail_span <= need_src_total * 1.10:
        eff_v_sp = v_sp
        if fixed_sp is None and avail_span < need_src_total:
            eff_v_sp = float(np.clip(avail_span / max(0.8, beat_dur), 1.00, 1.36))
        src_need = beat_dur * eff_v_sp
        start_s = min(eff_st, max(0.0, movie_dur - src_need - 0.1))
        return [(round(max(0.0, start_s), 3), round(beat_dur, 3), round(eff_v_sp, 4))]

    # Case 2: Wide movie plot span -> Montage of 2..3 longer continuous shots (~4.6s..5.8s screen time each)
    ideal_screen_shot = 4.8
    n_shots = max(1, min(3, int(round(beat_dur / ideal_screen_shot))))
    while n_shots > 1 and (avail_span / n_shots) < ((beat_dur / n_shots) * v_sp + 0.6):
        n_shots -= 1

    nar_tokens = {tk.lower() for tk in re.findall(r"[0-9A-Za-zÀ-ỹ]{4,}", narration_text or "")}
    base_out_d = beat_dur / float(n_shots)
    subshots: List[Tuple[float, float, float]] = []
    zone_w = avail_span / float(n_shots)
    rem_out = beat_dur

    for k in range(n_shots):
        out_d_k = round(base_out_d, 3) if k < n_shots - 1 else round(max(0.5, rem_out), 3)
        rem_out -= out_d_k
        src_d_k = out_d_k * v_sp

        z_lo = eff_st + k * zone_w
        z_hi = eff_st + (k + 1) * zone_w
        max_st_in_zone = max(z_lo, z_hi - src_d_k)

        zone_segs = [
            s for s in dialogue_segs
            if float(s["end"]) > z_lo + 0.2 and float(s["start"]) < max_st_in_zone + 0.4
        ]
        if zone_segs:
            def _score_seg(seg_item: dict) -> float:
                sdur = min(4.8, max(0.2, float(seg_item["end"]) - float(seg_item["start"])))
                stxt = str(seg_item.get("text") or "").strip()
                tlen_bonus = 0.65 if len(stxt) >= 8 else -0.35
                kw_hits = 0
                if nar_tokens and stxt:
                    s_low = stxt.lower()
                    kw_hits = sum(1 for tk in nar_tokens if tk in s_low)
                return sdur + tlen_bonus + kw_hits * 1.8

            best_s = max(zone_segs, key=_score_seg)
            anchor = float(np.clip(float(best_s["start"]) - 0.18, z_lo, max_st_in_zone))
        else:
            anchor = z_lo + 0.22 * (max_st_in_zone - z_lo)

        clean_st = _refine_shot_window_no_flash(video_path, anchor, src_d_k, z_lo, z_hi)
        clean_st = float(np.clip(clean_st, z_lo, max(z_lo, movie_dur - src_d_k - 0.05)))
        if subshots:
            prev_end_src = subshots[-1][0] + subshots[-1][1] * subshots[-1][2]
            if clean_st < prev_end_src + 0.08:
                clean_st = min(max(0.0, movie_dur - src_d_k - 0.05), prev_end_src + 0.12)
        subshots.append((round(max(0.0, clean_st), 3), out_d_k, round(v_sp, 4)))

    return subshots


def plan_movie_recap_episodes(
    duration_sec: float,
    split_mode: str = "single",         # "single" | "auto_yt" | "auto_short" | "by_count" | "by_src_mins"
    num_episodes: int = 8,
    src_minutes_per_ep: float = 120.0,
    target_recap_minutes: float = 4.0,
) -> List[dict]:
    """Plan 1..N chronological Recap Episodes for any movie length (from 10 min up to 30+ hours!)."""
    dur = max(10.0, float(duration_sec))
    mode = (split_mode or "single").strip().lower()
    tgt_mins = max(1.0, float(target_recap_minutes))

    if mode == "single":
        return [{
            "ep_index": 1,
            "ep_total": 1,
            "src_start": 0.0,
            "src_end": round(dur, 2),
            "src_duration": round(dur, 2),
            "target_minutes": tgt_mins,
        }]

    if mode == "auto_yt":
        # Ideal YouTube / Facebook Recap pacing: ~112.5 min (~1.875h) source -> ~14 min narrated episode
        # (15h -> 8 episodes; 20h -> 10-11 episodes; <100m -> 1 episode)
        ideal_chunk = 112.5 * 60.0
        n_eps = max(1, int(round(dur / ideal_chunk)))
        eff_tgt = tgt_mins if tgt_mins >= 6.0 else 14.0
    elif mode == "auto_short":
        # Ideal TikTok / Reels / Shorts Series pacing: ~37.5 min source -> ~3.8 min narrated part
        # (15h -> 24 parts; 2h -> 3 parts)
        ideal_chunk = 37.5 * 60.0
        n_eps = max(1, int(round(dur / ideal_chunk)))
        eff_tgt = tgt_mins if tgt_mins <= 6.0 else 3.8
    elif mode == "by_src_mins":
        chunk_s = max(10.0 * 60.0, float(src_minutes_per_ep) * 60.0)
        raw_n = int(dur // chunk_s)
        rem = dur - raw_n * chunk_s
        if raw_n <= 0:
            n_eps = 1
        elif rem >= 0.30 * chunk_s:
            n_eps = raw_n + 1
        else:
            n_eps = raw_n
        eff_tgt = tgt_mins
    else:  # "by_count"
        n_eps = max(1, min(120, int(num_episodes)))
        eff_tgt = tgt_mins

    step = dur / float(n_eps)
    episodes: List[dict] = []
    for i in range(n_eps):
        s0 = round(i * step, 2)
        s1 = round(dur if (i == n_eps - 1) else ((i + 1) * step), 2)
        episodes.append({
            "ep_index": i + 1,
            "ep_total": n_eps,
            "src_start": s0,
            "src_end": s1,
            "src_duration": round(max(1.0, s1 - s0), 2),
            "target_minutes": round(eff_tgt, 1),
        })
    return episodes


def _format_hhmm(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, sc = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}p"
    return f"{m}p{sc:02d}s"


def create_movie_recap_episode(
    source_or_url: str,
    target_minutes: float = 4.0,
    narrate_lang: str = "vi",
    tts_engine_name: str = "omnivoice",
    voice_preset_or_id: str = "male_deep",
    speech_speed: float = 1.0,
    visual_speed_mode: str = "auto_smart",
    whisper_model: str = "medium",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    burn_subs: bool = True,
    use_gpu: bool = True,
    ep_index: int = 1,
    ep_total: int = 1,
    src_start: Optional[float] = None,
    src_end: Optional[float] = None,
    series_dir: Optional[str] = None,
    gen_seo_post: bool = True,
    bgm_mode: str = "none",
    bgm_vol: float = 0.12,
    custom_bgm_path: str = "",
    orig_audio_mode: str = "smart_duck",
    orig_audio_vol: float = 0.10,
    clean_old_subs: bool = False,
    sub_roi: Tuple[float, float, float, float] = (0.04, 0.78, 0.96, 0.96),
    clean_logos: bool = False,
    wm_boxes: Optional[List[List[float]]] = None,
    wm_auto_moving: bool = False,
    clean_method: str = "telea",
    hook_mode: str = "climax_combo",
    shield_mode: str = "off",
    banner_style: str = "starry_gold",
    banner_top_text: str = "",
    banner_bottom_text: str = "",
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[str, List[dict]]:
    """Create a complete narrated Movie Recap video (Single Movie OR Episode `ep_index/ep_total` of a 5h-30h Series)
    with `series_memory.json` character/story continuity, `1.0x` real-time cinema montage, optional 6-Layer
    Hollywood Copyright Shield, and `.post.txt` SEO pack."""
    from . import copyright_shield

    local_v, title = resolve_input_media(source_or_url, log=log, cancelled=cancelled)
    src_p = Path(local_v).resolve()
    info = media.probe(str(src_p))
    W = int(info["width"]) - (int(info["width"]) % 2)
    H = int(info["height"]) - (int(info["height"]) % 2)
    full_dur = float(info["duration"])

    ep_s = max(0.0, float(src_start)) if src_start is not None else 0.0
    ep_e = min(full_dur, float(src_end)) if src_end is not None else full_dur
    ep_e = max(ep_s + 5.0, ep_e)
    ep_span = ep_e - ep_s
    target_sec = max(20.0, min(ep_span * 0.88, float(target_minutes) * 60.0))

    is_series = int(ep_total) > 1
    out_folder: Optional[Path] = None
    mem_path: Optional[Path] = None
    series_memory: Dict[str, str] = {}

    if is_series:
        out_folder = Path(series_dir) if series_dir else (src_p.parent / f"{src_p.stem}_RecapSeries")
        out_folder.mkdir(parents=True, exist_ok=True)
        mem_path = out_folder / "series_memory.json"
        if mem_path.is_file():
            try:
                series_memory = json.loads(mem_path.read_text(encoding="utf-8"))
            except Exception:
                series_memory = {}
        if log:
            log(
                f"📚 [Tập {ep_index}/{ep_total}] Khung phim gốc: {_format_hhmm(ep_s)} → {_format_hhmm(ep_e)} "
                f"({ep_span/60.0:.1f} phút gốc ➔ ~{target_sec/60.0:.1f} phút review)"
            )

    segs, _det = _transcribe_slice_cached(
        str(src_p),
        start_sec=ep_s,
        end_sec=ep_e,
        total_duration=full_dur,
        whisper_model=whisper_model,
        use_gpu=use_gpu,
        log=log,
        progress=(lambda f: progress(0.32 * f)) if progress else None,
    )
    if not segs:
        raise RuntimeError(
            f"Khung giờ {_format_hhmm(ep_s)} → {_format_hhmm(ep_e)} không có phụ đề hoặc lời thoại để AI tóm tắt."
        )

    # Lock series genre once on Episode 1 via Gemini Decision 1 (10,000 RPD · 0 output tokens!)
    genre_hint = str(series_memory.get("genre_style") or "")
    if ai_mode == "gemini" and not genre_hint:
        try:
            from . import auth, gemini_hub
            acc_k = auth.get_account_gemini_key()
            if acc_k:
                det_g = gemini_hub.analyze_script_decisions(
                    segs[:90], raw_api_keys=acc_k, current_style="auto_natural",
                    allow_role_refinement=False, log=log,
                )
                if det_g and det_g != "auto_natural":
                    genre_hint = det_g
                    series_memory["genre_style"] = det_g
        except Exception:
            pass

    narrate_lang = llm_engine.resolve_target_lang_code(narrate_lang)
    lang_obj = config.LANGUAGES.get(narrate_lang, config.LANGUAGES["vi"])
    if log:
        ep_tag = f"Tập {ep_index}/{ep_total} " if is_series else ""
        log(
            f"🧠 AI đang biên kịch lời bình Tóm tắt phim {ep_tag}"
            f"(~{target_sec/60.0:.1f} phút · Ngôn ngữ khóa cứng: {lang_obj.name})..."
        )

    chapters, updated_memory = llm_engine.generate_movie_recap_episode_script(
        segments=segs,
        ep_start_sec=ep_s,
        ep_end_sec=ep_e,
        target_recap_seconds=target_sec,
        narrate_lang_name=lang_obj.name,
        narrate_lang_code=narrate_lang,
        ep_index=ep_index,
        ep_total=ep_total,
        series_memory=series_memory,
        genre_hint=genre_hint,
        ai_mode=ai_mode,
        offline_model_key=offline_model_key,
        log=log,
        cancelled=cancelled,
    )
    if not chapters:
        raise RuntimeError("AI không sinh được phân đoạn tóm tắt phim.")

    if is_series and out_folder is not None and mem_path is not None:
        try:
            mem_path.write_text(json.dumps(updated_memory, ensure_ascii=False, indent=2), encoding="utf-8")
            (out_folder / f"Tap_{ep_index:02d}_script.json").write_text(
                json.dumps({"ep_index": ep_index, "ep_total": ep_total, "chapters": chapters}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    if ai_mode == "gemini":
        try:
            from . import auth, gemini_hub
            chapters = gemini_hub.anchor_recap_chapters_with_embeddings(
                chapters, segs, ep_e, auth.get_account_gemini_key(), log=log, min_time=ep_s
            )
        except Exception:
            pass
    if progress:
        progress(0.48)

    tmp_dir = Path(tempfile.mkdtemp(prefix="vd_recap_"))
    eff_shield = (shield_mode or "off").strip().lower()
    shield_on = copyright_shield.is_shield_active(eff_shield)
    has_shield_banner = copyright_shield.shield_uses_banner(eff_shield, banner_style)
    need_visual_clean = bool(clean_old_subs or clean_logos or (wm_boxes and len(wm_boxes) > 0) or wm_auto_moving)
    defer_shield_spatial = bool(shield_on and need_visual_clean)

    out_W, out_H, _ = copyright_shield.compute_shield_canvas_dims(W, H, eff_shield, banner_style)
    part_W, part_H = (W, H) if defer_shield_spatial else (out_W, out_H)
    fps_str, fps_val = copyright_shield.get_shield_cfr_fps(eff_shield, float(info.get("fps") or 25.0))

    enc = pipeline._pick_encoder(use_gpu, out_W, out_H)
    enc_flags = pipeline._enc_args(enc, 20, part_W, part_H, fps_val)
    final_enc_flags = pipeline._enc_args(enc, 20, out_W, out_H, fps_val)
    hw_in_flags = media.hwaccel_input_args(info, use_gpu=use_gpu)
    if log:
        log(f"⚡ Tăng tốc phần cứng GPU: Mã hóa Video bằng {pipeline._encoder_display_label(enc)}")
        if shield_on and (out_W != W or out_H != H):
            log(f"🖥 Chuẩn hóa khung hình CinemaScope {W}×{H} ➜ Full HD 16:9 ({out_W}×{out_H} · {fps_val:.3f} fps CFR · Không cắt hẹp khuôn mặt)")
    dlg_anchors = [float(s["start"]) for s in segs if ep_s <= float(s.get("start", 0.0)) <= ep_e - 3.0]
    base_sp = float(np.clip(speech_speed, 0.70, 1.50))
    v_choice = (voice_preset_or_id or "male_deep").strip()

    # Guard against incompatible language-specific voice engines (e.g. Vietnamese VieNeu selected while narrating English!)
    low_vc = v_choice.lower()
    is_fem_hint = any(
        fk in low_vc for fk in ("female", "ngọc", "thục", "hoaimy", "kore", "vv:2", "vv:30", "vv:14", "st2:f", "ava", "emma", "sonia")
    )
    native_fallback_edge = f"edge:{lang_obj.voice_female if is_fem_hint else lang_obj.voice_male}"
    if low_vc.startswith("vn:") and narrate_lang != "vi":
        v_choice = "vv:13" if narrate_lang == "ja" else ("st2:M1" if narrate_lang == "ko" else native_fallback_edge)
        if log:
            log(f"🎙 Tự động chuyển giọng VieNeu (chỉ dành cho Tiếng Việt) sang giọng bản xứ {lang_obj.name}: {v_choice}")
    elif low_vc.startswith("vv:") and narrate_lang != "ja":
        v_choice = "vn:Thiện Minh" if narrate_lang == "vi" else ("st2:M1" if narrate_lang == "ko" else native_fallback_edge)
        if log:
            log(f"🎙 Tự động chuyển giọng VOICEVOX Nhật sang giọng bản xứ {lang_obj.name}: {v_choice}")
    elif low_vc.startswith("st2:") and narrate_lang != "ko":
        v_choice = "vn:Thiện Minh" if narrate_lang == "vi" else ("vv:13" if narrate_lang == "ja" else native_fallback_edge)
        if log:
            log(f"🎙 Tự động chuyển giọng Supertone Hàn sang giọng bản xứ {lang_obj.name}: {v_choice}")
    elif (low_vc.startswith("edge:") or "neural" in low_vc) and "multilingual" not in low_vc:
        raw_ev_chk = v_choice.split("edge:", 1)[1] if low_vc.startswith("edge:") else v_choice
        ev_prefix = raw_ev_chk.split("-", 1)[0].lower()
        if ev_prefix and ev_prefix != lang_obj.whisper_code.lower():
            v_choice = native_fallback_edge
            if log:
                log(f"🎙 Tự động khớp giọng đọc Edge Neural theo ngôn ngữ {lang_obj.name}: {v_choice}")

    # Lock ONE single consistent narrator engine & voice across 100% of all beats in this video!
    live_pool = None
    live_voice_name = "Charon"
    locked_mode = "edge"
    if (v_choice.lower().startswith("vn:") or tts_engine_name == "vieneu_vi") and narrate_lang == "vi":
        locked_mode = "vieneu"
    elif v_choice.lower().startswith("vv:") and narrate_lang == "ja":
        locked_mode = "native_jk"
    elif v_choice.lower().startswith("st2:") and narrate_lang == "ko":
        locked_mode = "native_jk"
    elif v_choice.startswith("gemini_live:"):
        from . import auth, gemini_hub, gemini_translate
        live_voice_name = v_choice.split("gemini_live:", 1)[1] or "Charon"
        g_keys = gemini_translate.parse_api_keys(auth.get_account_gemini_key())
        if g_keys:
            live_pool = gemini_hub._LiveVoiceActorPool(g_keys)
            locked_mode = "gemini_live"
        elif log:
            log("ℹ Chưa có khóa Gemini API cho giọng Gemini Live ➜ Khóa đồng nhất giọng Edge Neural xuyên suốt tập.")
    elif not (v_choice.startswith("edge:") or tts_engine_name == "edge" or not omnivoice_tts.is_omnivoice_available()):
        locked_mode = "omnivoice"

    locked_vn_spec = v_choice if v_choice.lower().startswith("vn:") else "vn:Thiện Minh"
    raw_edge_v = v_choice.split("edge:", 1)[1] if v_choice.startswith("edge:") else v_choice
    locked_edge_spec = (
        raw_edge_v
        if ("Neural" in raw_edge_v or raw_edge_v.lower().startswith(("vv:", "st2:", "vn:")))
        else (lang_obj.voice_female if is_fem_hint else lang_obj.voice_male)
    )

    vspeed_labels = dict(RECAP_VISUAL_SPEED_PRESETS)
    part_scale_vf = f"scale={part_W}:{part_H},setsar=1"
    if shield_on:
        sh_lbl = dict(copyright_shield.SHIELD_MODES).get(eff_shield, eff_shield)
        if log:
            log(f"🛡 Đã kích hoạt: {sh_lbl}")
        if eff_shield == "hollywood_max":
            if orig_audio_mode != "mute" and log:
                log("🔇 Khiên Bom Tấn 6 Lớp: Tự động ngắt 0% âm thanh phim gốc để triệt tiêu Audio Fingerprint Content ID.")
            orig_audio_mode = "mute"
            orig_audio_vol = 0.0
            if not bgm_mode or bgm_mode == "none":
                bgm_mode = "auto_story"
                bgm_vol = max(0.08, float(bgm_vol or 0.10))
    elif log:
        log(f"🎞 Chế độ nhịp hình ảnh: {vspeed_labels.get(visual_speed_mode, visual_speed_mode)}")

    try:
        part_files: List[Path] = []
        recap_subs: List[dict] = []
        timeline_cursor = 0.0
        prev_last_shot_end = ep_s
        hook_meta_entries: List[dict] = []
        did_prepend_hook = False
        banner_png_path: Optional[Path] = None
        sub_extra_mv = copyright_shield.compute_subtitle_extra_margin_v(out_H, eff_shield, banner_style)
        if has_shield_banner:
            syn_for_title = str(updated_memory.get("story_so_far") or (chapters[0].get("narration", "") if chapters else ""))
            b_top, b_bot = copyright_shield.resolve_shield_banner_titles(
                raw_title=title or src_p.stem,
                target_lang=narrate_lang,
                custom_top=banner_top_text,
                custom_bottom=banner_bottom_text,
                synopsis_hint=syn_for_title,
                ep_index=ep_index,
                ep_total=ep_total,
                ai_mode=ai_mode,
                offline_model_key=offline_model_key,
                log=log,
            )
            banner_png_path = Path(
                copyright_shield.render_shield_banner_overlay_png(
                    str(tmp_dir / "shield_banner.png"),
                    width=out_W,
                    height=out_H,
                    top_title=b_top,
                    bottom_title=b_bot,
                    style=banner_style,
                )
            )

        def _synthesize_with_locked_voice(text_to_speak: str, out_wav_p: Path, emo_hint: str = "auto", is_first_call: bool = False) -> None:
            nonlocal locked_mode
            synth_ok = False
            if locked_mode == "gemini_live" and live_pool is not None:
                from . import gemini_hub
                for try_gl in range(3):
                    try:
                        if try_gl > 0:
                            time.sleep(1.2 * try_gl)
                        mono_l, _ml = live_pool.speak_mono_44k(text_to_speak, live_voice_name, emotion=emo_hint)
                        if mono_l is not None and mono_l.size >= 100:
                            mono_l = gemini_hub._apply_speed_pitch_ffmpeg(mono_l, speed=base_sp, pitch_hz=0)
                            mono_l = tts.normalize_narrator_loudness(mono_l, target_rms=0.195)
                            media.save_wav(str(out_wav_p), mono_l[None, :], SR)
                            synth_ok = True
                            break
                    except Exception:
                        synth_ok = False
                if not synth_ok and is_first_call:
                    if log:
                        log("⚠ Không kết nối được luồng giọng Gemini Live ngay câu đầu ➜ Khóa cố định 1 giọng Edge Neural cho cả video.")
                    locked_mode = "edge"
                elif not synth_ok:
                    raise RuntimeError(
                        f"Giọng Gemini Live ({live_voice_name}) bị gián đoạn mạng. "
                        "Đã dừng thay vì tráo giọng khác để bảo vệ tính đồng nhất 100%."
                    )

            if locked_mode == "omnivoice" and not synth_ok:
                for try_ov in range(3):
                    try:
                        omnivoice_tts.synthesize_preview_wav_omnivoice(
                            preset=v_choice,
                            target_lang=narrate_lang,
                            text=text_to_speak,
                            out_wav=str(out_wav_p),
                            use_gpu=use_gpu,
                            num_step=16,
                            speech_speed=base_sp,
                            log=log or (lambda _m: None),
                        )
                        if out_wav_p.is_file() and out_wav_p.stat().st_size > 200:
                            synth_ok = True
                            break
                    except Exception as ov_e:
                        if try_ov == 2 and is_first_call:
                            if log:
                                log(f"⚠ OmniVoice chưa sẵn sàng ({ov_e}) ➜ Khóa cố định 1 giọng Edge Neural cho toàn bộ video.")
                            locked_mode = "edge"
                        elif try_ov == 2:
                            raise

            if locked_mode == "vieneu" and not synth_ok:
                from . import vieneu_tts
                try:
                    vieneu_tts.synthesize_vieneu_wav(
                        voice_spec=locked_vn_spec,
                        text=text_to_speak,
                        out_wav=str(out_wav_p),
                        speech_speed=base_sp,
                        emotion=emo_hint,
                        use_gpu=use_gpu,
                        log=log if is_first_call else None,
                    )
                    synth_ok = True
                except Exception as vn_e:
                    if is_first_call:
                        if log:
                            log(f"⚠ VieNeu-TTS chưa sẵn sàng ({vn_e}) ➜ Khóa cố định 1 giọng Edge Neural cho toàn bộ video.")
                        locked_mode = "edge"
                    else:
                        raise

            if locked_mode == "native_jk" and not synth_ok:
                from . import native_jk_tts
                native_jk_tts.synthesize_native_jk_wav(
                    voice_spec=locked_edge_spec,
                    text=text_to_speak,
                    out_wav=str(out_wav_p),
                    speech_speed=base_sp,
                    use_gpu=use_gpu,
                    log=log if is_first_call else None,
                    emotion=emo_hint,
                )
                synth_ok = True

            if locked_mode == "edge" and not synth_ok:
                tts.synthesize_preview_wav(locked_edge_spec, text_to_speak, str(out_wav_p), speech_speed=base_sp, emotion=emo_hint)

        # ── Cold-Open Climax Hook (placed at 00:00 before Story Chapter 1 to lock viewer retention!) ──
        eff_hook_mode = (hook_mode or "climax_combo").strip().lower()
        if eff_hook_mode not in ("off", "none", "") and chapters:
            prev_cliff = str(series_memory.get("last_episode_cliffhanger") or "")
            syn_hint = str(
                updated_memory.get("story_so_far")
                or " ".join(str(c.get("narration") or "") for c in chapters[:6])
            )
            gloss_map = updated_memory.get("glossary") if isinstance(updated_memory.get("glossary"), dict) else None
            hook_plan = hook_director.generate_opening_hook_plan(
                video_path=str(src_p),
                segments=segs,
                ep_start=ep_s,
                ep_end=ep_e,
                hook_mode=eff_hook_mode,
                target_lang=narrate_lang,
                movie_title=title,
                synopsis_hint=syn_hint,
                story_chapters=chapters,
                glossary=gloss_map,
                ep_index=ep_index,
                ep_total=ep_total,
                prev_cliffhanger=prev_cliff,
                ai_mode=ai_mode,
                offline_model_key=offline_model_key,
                log=log,
            )
            if hook_plan:
                hook_plan["dialogue_anchors"] = dlg_anchors
                hook_call_state = {"called": False}

                def _speak_hook_beat(txt_h: str, wp_h: Path, em_h: str):
                    first = not hook_call_state["called"]
                    hook_call_state["called"] = True
                    _synthesize_with_locked_voice(txt_h, wp_h, emo_hint=em_h, is_first_call=first)

                h_parts, h_subs, h_dur, h_meta = hook_director.render_recap_opening_hook_parts(
                    hook_plan=hook_plan,
                    src_video=str(src_p),
                    info=info,
                    tmp_dir=tmp_dir,
                    enc_flags=enc_flags,
                    hw_in_flags=hw_in_flags,
                    speak_fn=_speak_hook_beat,
                    orig_audio_mode=orig_audio_mode,
                    orig_audio_vol=orig_audio_vol,
                    shield_mode=eff_shield,
                    banner_style=banner_style,
                    apply_spatial_in_parts=(not defer_shield_spatial),
                )
                part_files.extend(h_parts)
                recap_subs.extend(h_subs)
                timeline_cursor = h_dur
                hook_meta_entries = h_meta
                did_prepend_hook = True
                chapters[0]["narration"] = hook_director.maybe_apply_story_bridge(
                    chapters[0]["narration"],
                    target_lang=narrate_lang,
                    custom_bridge=str(hook_plan.get("story_bridge") or ""),
                )

        for idx, ch in enumerate(chapters):
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy làm Tóm tắt phim")
            if log:
                log(f"🎬 Đang thu giọng kể đồng nhất & dựng cảnh phân đoạn {idx + 1}/{len(chapters)}...")
            nar_wav = tmp_dir / f"nar_{idx:03d}.wav"
            _synthesize_with_locked_voice(
                ch["narration"],
                nar_wav,
                emo_hint="auto",
                is_first_call=(idx == 0 and not did_prepend_hook),
            )

            nar_audio = tts.normalize_narrator_loudness(media.load_audio(str(nar_wav), SR, 1)[0], target_rms=0.195)
            lead_in_s = 0.05 if eff_shield == "hollywood_max" else 0.06
            tail_pad_s = 0.13 if eff_shield == "hollywood_max" else 0.30
            spoken_s = len(nar_audio) / float(SR)
            beat_dur = max(1.65 if shield_on else 1.8, round(lead_in_s + spoken_s + tail_pad_s, 3))
            ch["spoken_duration"] = round(beat_dur, 2)

            sst = max(ep_s, float(ch["scene_start"]))
            sen = min(ep_e, max(sst + 2.5, float(ch["scene_end"])))
            if shield_on:
                subshots = copyright_shield.plan_shield_wave_subshots(
                    sst=sst,
                    sen=sen,
                    beat_dur=beat_dur,
                    ep_end=ep_e,
                    shield_mode=eff_shield,
                    seed_idx=idx,
                    safe_start=ep_s,
                    dialogue_anchors=dlg_anchors,
                )
            else:
                subshots = _plan_natural_recap_subshots(
                    str(src_p),
                    sst,
                    sen,
                    beat_dur,
                    ep_e,
                    segs,
                    prev_last_shot_end=prev_last_shot_end,
                    visual_speed_mode=visual_speed_mode,
                    narration_text=ch["narration"],
                )
            last_st, last_od, last_vs = subshots[-1]
            prev_last_shot_end = last_st + last_od * last_vs
            ch["visual_speed"] = round(float(last_vs), 2)

            n_samp = int(round(beat_dur * SR))
            mix_a = np.zeros((2, n_samp), dtype=np.float32)

            lead_n = min(n_samp, int(round(lead_in_s * SR)))
            nar_take = min(n_samp - lead_n, len(nar_audio))
            nar_track_1d = np.zeros(n_samp, dtype=np.float32)
            if nar_take > 0:
                nar_track_1d[lead_n : lead_n + nar_take] = nar_audio[:nar_take]

            # Mix tempo-synced, speech-suppressed & Auto-Ducked original movie audio according to user mode & slider
            eff_orig_vol = 0.0 if orig_audio_mode == "mute" else float(np.clip(orig_audio_vol, 0.0, 0.70))
            if info["has_audio"] and eff_orig_vol > 0.002:
                movie_bed = np.zeros((2, n_samp), dtype=np.float32)
                cur_a_off = 0
                fade_n = max(16, int(0.05 * SR))
                for s_st, s_out_du, s_vs in subshots:
                    if cur_a_off >= n_samp:
                        break
                    want_n = min(int(round(s_out_du * SR)), n_samp - cur_a_off)
                    if want_n <= 0:
                        continue
                    aud_chunk = bgm_studio.load_processed_movie_subshot_audio(
                        str(src_p), s_st, s_out_du, visual_speed=s_vs, orig_audio_mode=orig_audio_mode
                    )
                    c_len = min(aud_chunk.shape[1], want_n)
                    if c_len > fade_n * 2:
                        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
                        aud_chunk[:, :fade_n] *= ramp[None, :]
                        aud_chunk[:, c_len - fade_n : c_len] *= ramp[::-1][None, :]
                    if c_len > 0:
                        movie_bed[:, cur_a_off : cur_a_off + c_len] += aud_chunk[:, :c_len]
                    cur_a_off += want_n
                duck_orig = bgm_studio.build_speech_ducking_gain(nar_track_1d, base_vol=eff_orig_vol, swell_ratio=1.45)
                mix_a += movie_bed * duck_orig[None, :]

            if nar_take > 0:
                mix_a += nar_track_1d[None, :] * 1.04
            mix_a = np.clip(mix_a, -0.97, 0.97)
            mix_wav = tmp_dir / f"mix_{idx:03d}.wav"
            media.save_wav(str(mix_wav), mix_a, SR)

            # Frame-exact video assembly: read +0.85s buffer + tpad clone + exact `trim=duration=...` & `-t beat_dur`
            # NEVER pass `-shortest` so narration audio can NEVER be chopped off by keyframe rounding!
            part_mp4 = tmp_dir / f"part_{idx:03d}.mp4"
            fps_v = fps_val
            if shield_on:
                copyright_shield.render_shield_subshots_part_mp4(
                    src_video=str(src_p),
                    subshots=subshots,
                    beat_dur=beat_dur,
                    out_mp4=str(part_mp4),
                    width=part_W,
                    height=part_H,
                    fps_str=fps_str,
                    enc_flags=enc_flags,
                    hw_in_flags=hw_in_flags,
                    shield_mode=eff_shield,
                    banner_style=banner_style,
                    apply_spatial=(not defer_shield_spatial),
                    seed_idx=idx,
                    audio_wav=str(mix_wav),
                )
            elif len(subshots) == 1:
                s0_st, s0_od, s0_vs = subshots[0]
                s0_src_read = s0_od * s0_vs + 0.85
                pts_expr = f"(PTS-STARTPTS)/{s0_vs:.4f}" if abs(s0_vs - 1.0) >= 0.015 else "PTS-STARTPTS"
                vf_1 = (
                    f"setpts={pts_expr},fps={fps_v:.3f},{part_scale_vf},"
                    f"tpad=stop_mode=clone:stop_duration=0.65,trim=duration={beat_dur:.4f},setpts=PTS-STARTPTS"
                )
                media.run([
                    "ffmpeg", "-y", "-v", "error",
                    *hw_in_flags,
                    "-ss", f"{s0_st:.3f}", "-t", f"{s0_src_read:.3f}", "-i", str(src_p),
                    "-i", str(mix_wav),
                    "-vf", vf_1,
                    "-map", "0:v:0", "-map", "1:a:0",
                    *enc_flags, "-c:a", "aac", "-b:a", "192k",
                    "-t", f"{beat_dur:.4f}", str(part_mp4),
                ])
            else:
                ff_cmd = ["ffmpeg", "-y", "-v", "error"]
                fc_parts = []
                concat_ins = []
                for k_i, (sk_st, sk_od, sk_vs) in enumerate(subshots):
                    sk_src_read = sk_od * sk_vs + 0.85
                    pts_k = f"(PTS-STARTPTS)/{sk_vs:.4f}" if abs(sk_vs - 1.0) >= 0.015 else "PTS-STARTPTS"
                    ff_cmd += [*hw_in_flags, "-ss", f"{sk_st:.3f}", "-t", f"{sk_src_read:.3f}", "-i", str(src_p)]
                    fc_parts.append(
                        f"[{k_i}:v]setpts={pts_k},fps={fps_v:.3f},{part_scale_vf},"
                        f"tpad=stop_mode=clone:stop_duration=0.55,trim=duration={sk_od:.4f},setpts=PTS-STARTPTS[v{k_i}]"
                    )
                    concat_ins.append(f"[v{k_i}]")
                ff_cmd += ["-i", str(mix_wav)]
                fc_str = (
                    ";".join(fc_parts)
                    + f";{''.join(concat_ins)}concat=n={len(subshots)}:v=1:a=0,"
                    + f"tpad=stop_mode=clone:stop_duration=0.55,trim=duration={beat_dur:.4f},setpts=PTS-STARTPTS[vout]"
                )
                ff_cmd += [
                    "-filter_complex", fc_str,
                    "-map", "[vout]", "-map", f"{len(subshots)}:a:0",
                    *enc_flags, "-c:a", "aac", "-b:a", "192k",
                    "-t", f"{beat_dur:.4f}", str(part_mp4),
                ]
                media.run(ff_cmd)

            part_files.append(part_mp4)
            # Advance subtitle cursor by ACTUAL probed MP4 packet duration -> 0.000s cumulative drift at minute 20!
            try:
                real_part_dur = float(media.probe(str(part_mp4)).get("duration") or beat_dur)
                if abs(real_part_dur - beat_dur) > 0.45:
                    real_part_dur = beat_dur
            except Exception:
                real_part_dur = beat_dur

            sub_st = round(timeline_cursor + lead_in_s, 3)
            sub_en = round(timeline_cursor + min(real_part_dur - 0.05, lead_in_s + spoken_s + 0.08), 3)
            recap_subs.append({
                "start": sub_st,
                "end": max(sub_st + 0.35, sub_en),
                "text": ch["narration"],
                "translation": ch["narration"],
            })
            timeline_cursor += real_part_dur

            if progress:
                progress(0.48 + 0.44 * ((idx + 1) / len(chapters)))

        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{pf.name}'" for pf in part_files) + "\n", encoding="utf-8"
        )
        merged_mp4 = tmp_dir / "merged.mp4"
        import subprocess
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "concat.txt", "-c", "copy", "merged.mp4"],
            cwd=str(tmp_dir), check=True, creationflags=flags,
        )

        safe_stem = media.sanitize_safe_stem(title or src_p.stem, max_len=96)
        if is_series and out_folder is not None:
            width_digits = max(2, len(str(ep_total)))
            out_recap = out_folder / f"{safe_stem} - Review Tap {ep_index:0{width_digits}d}.mp4"
        else:
            out_recap = src_p.with_name(f"{safe_stem} - recap.mp4")

        # Continuous Full-Episode Background Music Bed (20 Genres / AI Auto-Story / Custom File) + Sidechain Auto-Ducking
        eff_bgm_vol = float(np.clip(bgm_vol, 0.0, 0.65))
        ep_master_wav: Optional[Path] = None
        if bgm_mode and bgm_mode != "none" and eff_bgm_vol > 0.002:
            merged_audio = media.load_audio(str(merged_mp4), SR, 2)
            tot_a_n = merged_audio.shape[1]
            if tot_a_n > SR:
                bgm_bed, used_bgm_lbls = bgm_studio.render_bgm_bed(
                    bgm_mode=bgm_mode,
                    total_samples=tot_a_n,
                    chapters_with_timing=chapters,
                    genre_hint=genre_hint,
                    custom_bgm_path=custom_bgm_path,
                )
                if used_bgm_lbls and log:
                    log(f"🎵 Đã phối nhạc nền xuyên suốt ({int(round(eff_bgm_vol*100))}% · Auto-Ducking): {' ➔ '.join(used_bgm_lbls)}")
                nar_ref = np.zeros(tot_a_n, dtype=np.float32)
                for rs in recap_subs:
                    i0 = max(0, min(tot_a_n, int(round(float(rs["start"]) * SR))))
                    i1 = max(i0, min(tot_a_n, int(round(float(rs["end"]) * SR))))
                    nar_ref[i0:i1] = 0.20
                bgm_gain = bgm_studio.build_speech_ducking_gain(nar_ref, base_vol=eff_bgm_vol, swell_ratio=1.42)
                fi_n = min(tot_a_n // 4, int(0.45 * SR))
                fo_n = min(tot_a_n // 3, int(2.20 * SR))
                if fi_n > 16:
                    bgm_gain[:fi_n] *= np.linspace(0.0, 1.0, fi_n, dtype=np.float32)
                if fo_n > 16:
                    bgm_gain[-fo_n:] *= np.linspace(1.0, 0.0, fo_n, dtype=np.float32)
                ep_mixed = np.clip(merged_audio + bgm_bed * bgm_gain[None, :], -0.97, 0.97)
                ep_master_wav = tmp_dir / "ep_master_bgm.wav"
                media.save_wav(str(ep_master_wav), ep_mixed, SR)

        # Post-Montage High-Speed De-Subtitle & Corner De-Logo (runs ONLY on the 15-18m montage -> 8-10x faster than 2h movie!)
        if need_visual_clean:
            clean_src_mp4 = merged_mp4
            if ep_master_wav is not None and ep_master_wav.is_file():
                clean_src_mp4 = tmp_dir / "merged_with_bgm.mp4"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error",
                        "-i", str(merged_mp4), "-i", str(ep_master_wav),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                        str(clean_src_mp4),
                    ],
                    cwd=str(tmp_dir), check=True, creationflags=flags,
                )
            roi_vals = tuple(sub_roi) if (sub_roi and len(sub_roi) == 4) else (0.04, 0.78, 0.96, 0.96)
            eff_clean_m = (clean_method or "telea").strip().lower()
            cfg_clean = config.Settings(
                target_lang=narrate_lang,
                process_mode="ocr_sub_only",
                blur_old_subs=bool(clean_old_subs),
                blur_style="delogo_fast" if eff_clean_m == "delogo" else "inpaint_blur",
                sub_region_left=float(roi_vals[0]),
                sub_region_top=float(roi_vals[1]),
                sub_region_right=float(roi_vals[2]),
                sub_region_bottom=float(roi_vals[3]),
                remove_watermarks=bool(clean_logos or wm_boxes or wm_auto_moving),
                wm_boxes=[list(b) for b in (wm_boxes or []) if len(b) == 4],
                wm_auto_static=bool(clean_logos and not wm_boxes),
                wm_auto_moving=bool(wm_auto_moving),
                wm_method=eff_clean_m,
                burn_new_subs=bool((not defer_shield_spatial) and burn_subs and recap_subs),
                sub_style_mode="karaoke",
                sub_place_on_old=bool(clean_old_subs and not defer_shield_spatial),
                use_gpu=bool(use_gpu),
                video_crf=20,
            )
            if log:
                log("🧹 Đang làm sạch Phụ đề cũ / Logo góc trực tiếp trên bản dựng tinh gọn (tối ưu tốc độ gấp 8–10 lần)...")
            clean_cb = pipeline.Callbacks(
                log=log or (lambda _m: None),
                progress=(lambda _st, f: progress(0.92 + 0.05 * float(f))) if progress else (lambda _s, _f: None),
                cancelled=cancelled or (lambda: False),
            )
            clean_dest = str(tmp_dir / "cleaned_pre_shield.mp4") if defer_shield_spatial else str(out_recap)
            rendered_p = pipeline.render(
                str(clean_src_mp4),
                cfg_clean,
                copy.deepcopy(recap_subs),
                cb=clean_cb,
                output=clean_dest,
            )
            if not defer_shield_spatial:
                out_recap = Path(rendered_p)
            else:
                merged_mp4 = Path(rendered_p)
                ep_master_wav = None  # BGM already muxed into clean_src_mp4

        if (not need_visual_clean) or defer_shield_spatial:
            stage_recap = Path(media.make_atomic_mp4_stage(out_recap))
            try:
                has_bgm_wav = bool(ep_master_wav is not None and ep_master_wav.is_file())
                want_ass = bool(burn_subs and recap_subs)
                has_b_png = bool(banner_png_path is not None and banner_png_path.is_file())
                if want_ass:
                    cfg_s = config.Settings(
                        sub_style_mode="karaoke",
                        sub_place_on_old=False,
                        sub_extra_margin_v=sub_extra_mv,
                    )
                    (tmp_dir / "recap.ass").write_text(
                        subtitles.build_ass(recap_subs, [], 4.0, out_W, out_H, lang_obj.font, cfg_s),
                        encoding="utf-8-sig",
                    )

                pre_spatial = (
                    copyright_shield.build_shield_inner_vf(
                        out_W,
                        out_H,
                        shield_mode=eff_shield,
                        banner_style=banner_style,
                        subshot_variant=-1,
                    )
                    if defer_shield_spatial
                    else ""
                )
                in_vid_name = merged_mp4.name

                if has_b_png or want_ass or pre_spatial:
                    ff_final = ["ffmpeg", "-y", "-v", "error", "-i", in_vid_name]
                    next_in_idx = 1
                    banner_idx = -1
                    aud_idx = 0
                    if has_b_png:
                        ff_final += ["-i", banner_png_path.name]
                        banner_idx = next_in_idx
                        next_in_idx += 1
                    if has_bgm_wav:
                        ff_final += ["-i", ep_master_wav.name]
                        aud_idx = next_in_idx
                        next_in_idx += 1

                    if has_b_png:
                        v0_chain = f"[0:v]{pre_spatial}[vsp];[vsp]" if pre_spatial else "[0:v]"
                        post_sub = ",subtitles=recap.ass" if want_ass else ""
                        fc_final = f"{v0_chain}[{banner_idx}:v]overlay=0:0:format=auto{post_sub}[vout]"
                        ff_final += ["-filter_complex", fc_final, "-map", "[vout]", "-map", f"{aud_idx}:a:0"]
                    else:
                        vf_items = [x for x in (pre_spatial, "subtitles=recap.ass" if want_ass else "") if x]
                        ff_final += ["-vf", ",".join(vf_items), "-map", "0:v:0", "-map", f"{aud_idx}:a:0"]

                    if shield_on:
                        ff_final += ["-r", fps_str]
                    ff_final += [*final_enc_flags]
                    ff_final += (["-c:a", "aac", "-b:a", "192k"] if has_bgm_wav else ["-c:a", "copy"])
                    ff_final += ["-f", "mp4", "-movflags", "+faststart", str(stage_recap)]
                    subprocess.run(ff_final, cwd=str(tmp_dir), check=True, creationflags=flags)
                else:
                    ff_final = ["ffmpeg", "-y", "-v", "error", "-i", in_vid_name]
                    if has_bgm_wav:
                        ff_final += ["-i", ep_master_wav.name, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]
                    else:
                        ff_final += ["-c", "copy"]
                    ff_final += ["-f", "mp4", "-movflags", "+faststart", str(stage_recap)]
                    subprocess.run(ff_final, cwd=str(tmp_dir), check=True, creationflags=flags)
                out_recap = Path(media.commit_atomic_mp4_stage(stage_recap, out_recap))
            finally:
                stage_recap.unlink(missing_ok=True)

        # Auto-generate ready-to-upload SEO Post Pack (.post.txt) using High-Quota Gemini 3.5 Flash Lite / Gemma 4!
        if gen_seo_post:
            try:
                nar_full_txt = "\n".join(ch["narration"] for ch in chapters)
                if narrate_lang == "vi":
                    ep_title_seed = (
                        f"{title} - Tập {ep_index}/{ep_total}" if is_series else f"{title} - Review Tóm Tắt Phim"
                    )
                else:
                    ep_title_seed = (
                        f"{title} - Episode {ep_index}/{ep_total}" if is_series else f"{title} - Movie Recap"
                    )
                meta = llm_engine.generate_post_metadata(
                    base_title=ep_title_seed,
                    script_text=nar_full_txt,
                    target_lang=narrate_lang,
                    ai_mode=ai_mode,
                    offline_model_key=offline_model_key,
                    log=log,
                )
                post_file = out_recap.with_suffix(".post.txt")
                post_body = (
                    f"🎬 TIÊU ĐỀ ĐỀ XUẤT:\n{meta.get('title', ep_title_seed)}\n\n"
                    f"📝 MÔ TẢ ĐĂNG KÊNH (YouTube / Facebook / TikTok):\n{meta.get('description', '')}\n\n"
                    f"📌 TÓM TẮT NỘI DUNG TẬP:\n{meta.get('summary', '')}\n\n"
                    f"🏷 HASHTAG:\n{meta.get('hashtags', '')}\n"
                )
                post_file.write_text(post_body, encoding="utf-8")
                if log:
                    log(f"📝 Đã tạo kèm gói Tiêu đề + Mô tả + Hashtag đăng kênh: {post_file.name}")
            except Exception as seo_err:
                if log:
                    log(f"ℹ Bỏ qua tạo tệp SEO .post.txt ({seo_err})")

        try:
            from . import channel_tracker, social_hub
            reg_title = out_recap.stem
            social_hub.register_library_item(str(out_recap), title=reg_title, source_url=str(src_p), kind="recap")
            if str(source_or_url).startswith(("http://", "https://")):
                channel_tracker.record_action_for_source(source_or_url, "recapped", output_path=str(out_recap), title=reg_title)
            channel_tracker.record_action_for_source(str(src_p), "recapped", output_path=str(out_recap), title=reg_title)
        except Exception:
            pass

        if progress:
            progress(1.0)
        return str(out_recap), (hook_meta_entries + chapters)
    finally:
        if live_pool is not None:
            live_pool.close_all()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def create_movie_recap(
    source_or_url: str,
    target_minutes: float = 4.0,
    narrate_lang: str = "vi",
    tts_engine_name: str = "omnivoice",
    voice_preset_or_id: str = "male_deep",
    speech_speed: float = 1.0,
    visual_speed_mode: str = "auto_smart",
    whisper_model: str = "medium",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    burn_subs: bool = True,
    use_gpu: bool = True,
    bgm_mode: str = "none",
    bgm_vol: float = 0.12,
    custom_bgm_path: str = "",
    orig_audio_mode: str = "smart_duck",
    orig_audio_vol: float = 0.10,
    clean_old_subs: bool = False,
    sub_roi: Tuple[float, float, float, float] = (0.04, 0.78, 0.96, 0.96),
    clean_logos: bool = False,
    wm_boxes: Optional[List[List[float]]] = None,
    wm_auto_moving: bool = False,
    clean_method: str = "telea",
    hook_mode: str = "climax_combo",
    shield_mode: str = "off",
    banner_style: str = "starry_gold",
    banner_top_text: str = "",
    banner_bottom_text: str = "",
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[str, List[dict]]:
    """Create a complete single-video narrated Movie Recap `<Title> - recap.mp4`."""
    return create_movie_recap_episode(
        source_or_url=source_or_url,
        target_minutes=target_minutes,
        narrate_lang=narrate_lang,
        tts_engine_name=tts_engine_name,
        voice_preset_or_id=voice_preset_or_id,
        speech_speed=speech_speed,
        visual_speed_mode=visual_speed_mode,
        whisper_model=whisper_model,
        ai_mode=ai_mode,
        offline_model_key=offline_model_key,
        burn_subs=burn_subs,
        use_gpu=use_gpu,
        ep_index=1,
        ep_total=1,
        gen_seo_post=False,
        bgm_mode=bgm_mode,
        bgm_vol=bgm_vol,
        custom_bgm_path=custom_bgm_path,
        orig_audio_mode=orig_audio_mode,
        orig_audio_vol=orig_audio_vol,
        clean_old_subs=clean_old_subs,
        sub_roi=sub_roi,
        clean_logos=clean_logos,
        wm_boxes=wm_boxes,
        wm_auto_moving=wm_auto_moving,
        clean_method=clean_method,
        hook_mode=hook_mode,
        shield_mode=shield_mode,
        banner_style=banner_style,
        banner_top_text=banner_top_text,
        banner_bottom_text=banner_bottom_text,
        log=log,
        progress=progress,
        cancelled=cancelled,
    )


# =============================================================================
# TOOL 3: TEXT-BASED VIDEO EDITOR (`Sửa video theo lời nói...`)
# =============================================================================
def transcribe_for_text_edit(
    source_or_url: str,
    whisper_model: str = "medium",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[str, List[dict]]:
    """Load or transcribe sentences for Text-Based Video Editing (persists saved edits beside local file)."""
    local_v, _ = resolve_input_media(source_or_url, log=log, cancelled=cancelled)
    state_p = Path(local_v).with_suffix(".textedit.json")
    if state_p.is_file():
        try:
            saved = json.loads(state_p.read_text(encoding="utf-8"))
            if isinstance(saved, list) and saved:
                if log:
                    log(f"📂 Đã khôi phục phiên chỉnh sửa trước đó ({len(saved)} câu).")
                return local_v, saved
        except Exception:
            pass

    segs, _ = _transcribe_cached(local_v, whisper_model=whisper_model, use_gpu=use_gpu, log=log, progress=progress)
    rows = []
    for s in segs:
        clean_t = s["text"].strip().strip(".,?!")
        is_filler = bool(FILLER_WORDS_RE.match(clean_t))
        rows.append({
            "keep": True,
            "start": float(s["start"]),
            "end": float(s["end"]),
            "text": s["text"],
            "is_filler": is_filler,
        })
    save_text_edit_state(local_v, rows)
    return local_v, rows


def save_text_edit_state(video_path: str, rows: List[dict]):
    try:
        Path(video_path).with_suffix(".textedit.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


def compute_kept_intervals(
    rows: List[dict],
    total_dur: float,
    cut_silence_over_sec: float = 0.0,  # 0 = keep natural gaps, >0 = shrink gaps > X down to 0.33s
    remove_fillers: bool = False,
) -> List[Tuple[float, float, str]]:
    """Build ordered `(start, end, text)` intervals from kept rows + silence/filler rules."""
    active = []
    for r in rows:
        if not r.get("keep", True):
            continue
        txt = str(r.get("text") or "").strip()
        if remove_fillers and FILLER_WORDS_RE.match(txt.strip(".,?!")):
            continue
        st = max(0.0, float(r["start"]))
        en = min(total_dur, max(st + 0.12, float(r["end"])))
        active.append((st, en, txt))

    if not active:
        return []

    if cut_silence_over_sec <= 0:
        # Merge adjacent kept sentences if gap is normal so we don't make unnecessary micro-cuts
        merged = [[active[0][0], active[0][1], [active[0][2]]]]
        for st, en, txt in active[1:]:
            if st - merged[-1][1] <= 0.45:
                merged[-1][1] = en
                merged[-1][2].append(txt)
            else:
                merged.append([st, en, [txt]])
        return [(m[0], m[1], " ".join(m[2])) for m in merged]

    # Shrink silences longer than `cut_silence_over_sec` down to 0.33s (0.165s pad on each side)
    pad = 0.165
    intervals: List[Tuple[float, float, str]] = []
    for st, en, txt in active:
        s_pad = max(0.0, st - pad)
        e_pad = min(total_dur, en + pad)
        if intervals and s_pad <= intervals[-1][1]:
            prev_s, _prev_e, prev_t = intervals[-1]
            intervals[-1] = (prev_s, max(_prev_e, e_pad), f"{prev_t} {txt}".strip())
        else:
            intervals.append((s_pad, e_pad, txt))
    return intervals


def render_text_edited_video(
    video_path: str,
    rows: List[dict],
    cut_silence_over_sec: float = 1.2,
    remove_fillers: bool = True,
    burn_sub_mode: str = "none",  # "none" | "line" | "karaoke"
    save_srt: bool = False,
    reup_aspect: str = "original",
    logo_path: str = "",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> str:
    """Render seamless `<Name> - edited.mp4` (never overwriting previous edits!)."""
    src_p = Path(video_path).resolve()
    save_text_edit_state(str(src_p), rows)
    info = media.probe(str(src_p))
    W, H = info["width"], info["height"]
    dur = float(info["duration"])

    intervals = compute_kept_intervals(rows, dur, cut_silence_over_sec, remove_fillers)
    if not intervals:
        raise RuntimeError("Bạn đã bỏ chọn toàn bộ các câu thoại — hãy giữ lại ít nhất 1 câu!")

    # Check free disk space first
    free_bytes = shutil.disk_usage(str(src_p.parent)).free
    est_bytes = int(src_p.stat().st_size * (sum(e - s for s, e, _ in intervals) / max(1.0, dur)) * 1.3)
    if free_bytes < est_bytes + 100 * 1024 * 1024:
        raise RuntimeError("Ổ đĩa không đủ dung lượng trống để xuất video mới!")

    # Unique non-overwriting output name (`Name - edited.mp4`, `Name - edited (2).mp4`...)
    safe_edit_stem = media.sanitize_safe_stem(src_p.stem, max_len=96)
    out_p = src_p.with_name(f"{safe_edit_stem} - edited.mp4")
    idx_dup = 2
    while out_p.exists():
        out_p = src_p.with_name(f"{safe_edit_stem} - edited ({idx_dup}).mp4")
        idx_dup += 1

    tmp_dir = Path(tempfile.mkdtemp(prefix="vd_txtedit_"))
    enc = pipeline._pick_encoder(use_gpu, W, H)
    enc_flags = pipeline._enc_args(enc, 20, W, H, info["fps"])

    try:
        part_files: List[Path] = []
        new_subs: List[dict] = []
        cursor = 0.0

        for i, (st, en, txt) in enumerate(intervals):
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy xuất video")
            seg_d = max(0.15, en - st)
            pf = tmp_dir / f"seg_{i:04d}.mp4"
            media.run([
                "ffmpeg", "-y", "-v", "error", "-ss", f"{st:.3f}", "-t", f"{seg_d:.3f}",
                "-i", str(src_p), *enc_flags, "-c:a", "aac", "-b:a", "192k", str(pf)
            ])
            part_files.append(pf)
            new_subs.append({"start": cursor, "end": cursor + seg_d, "text": txt, "translation": txt})
            cursor += seg_d
            if progress:
                progress(0.80 * ((i + 1) / len(intervals)))

        (tmp_dir / "list.txt").write_text(
            "\n".join(f"file '{pf.name}'" for pf in part_files) + "\n", encoding="utf-8"
        )
        import subprocess
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        joined = tmp_dir / "joined.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", "joined.mp4"],
            cwd=str(tmp_dir), check=True, creationflags=flags,
        )

        cur_v = joined
        if reup_aspect != "original" or logo_path:
            framed = tmp_dir / "framed.mp4"
            reup.render_standalone_reup(
                str(cur_v), str(framed), aspect_code=reup_aspect, layout_code="blur_pad",
                logo_path=logo_path, use_gpu=use_gpu, log=log,
            )
            cur_v = framed

        if burn_sub_mode in ("line", "karaoke"):
            c_info = media.probe(str(cur_v))
            cfg_s = config.Settings(
                sub_style_mode="karaoke" if burn_sub_mode == "karaoke" else "standard",
                sub_place_on_old=False,
            )
            (tmp_dir / "edit.ass").write_text(
                subtitles.build_ass(new_subs, [], 4.0, c_info["width"], c_info["height"], "Arial", cfg_s),
                encoding="utf-8-sig",
            )
            subbed = tmp_dir / "subbed.mp4"
            enc_f = pipeline._enc_args(enc, 20, c_info["width"], c_info["height"], c_info["fps"])
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(cur_v),
                    "-vf", "subtitles=edit.ass", *enc_f, "-c:a", "copy",
                    "-movflags", "+faststart", str(subbed)
                ],
                cwd=str(tmp_dir), check=True, creationflags=flags,
            )
            cur_v = subbed

        stage_ed = Path(media.make_atomic_mp4_stage(out_p))
        try:
            media.run([
                "ffmpeg", "-y", "-v", "error", "-i", str(cur_v),
                "-c", "copy", "-f", "mp4", "-movflags", "+faststart", str(stage_ed)
            ])
            out_p = Path(media.commit_atomic_mp4_stage(stage_ed, out_p))
        finally:
            stage_ed.unlink(missing_ok=True)
        if save_srt:
            out_p.with_suffix(".srt").write_text(subtitles.build_srt(new_subs), encoding="utf-8")

        try:
            from . import channel_tracker, social_hub
            social_hub.register_library_item(str(out_p), title=out_p.stem, source_url=str(src_p), kind="edited")
            channel_tracker.record_action_for_source(str(src_p), "clipped", output_path=str(out_p))
        except Exception:
            pass

        if progress:
            progress(1.0)
        return str(out_p)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# =============================================================================
# TOOL 4: GPU FRAME EXTRACTOR (`Tách hình từ video`)
# =============================================================================
def extract_video_frames(
    source_or_url: str,
    mode: str = "every_n_sec",   # "every_n_sec" | "scene_change" | "even_count" | "timestamps"
    interval_sec: float = 5.0,
    even_count: int = 12,
    timestamps_str: str = "",
    img_format: str = "jpg",     # "jpg" | "png" | "webp"
    max_height: int = 1080,      # 720 | 1080 | 2160
    make_contact_grid: bool = True,
    out_root_dir: str = "",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[str, int]:
    """Extract crisp frames from video + optional contact sheet grid image."""
    local_v, title = resolve_input_media(source_or_url, log=log, cancelled=cancelled)
    src_p = Path(local_v).resolve()
    info = media.probe(str(src_p))
    dur = max(0.5, float(info["duration"]))

    base_out = Path(out_root_dir) if out_root_dir else src_p.parent
    folder = base_out / f"{title}_frames"
    folder.mkdir(parents=True, exist_ok=True)
    ext = img_format.lower().strip(".")

    hw = ["-hwaccel", "auto"] if use_gpu else []
    scale_vf = f"scale=-2:'min({max_height},ih)'"

    if mode == "timestamps":
        pts = []
        for tok in re.split(r"[,;\s]+", timestamps_str.strip()):
            if not tok:
                continue
            parts = [float(x) for x in tok.split(":")]
            sec = parts[0] if len(parts) == 1 else (parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0] * 3600 + parts[1] * 60 + parts[2])
            pts.append(max(0.0, min(dur, sec)))
        for idx, sec in enumerate(pts, 1):
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy tách ảnh")
            out_img = folder / f"frame_{idx:03d}_{int(sec//60):02d}m{int(sec%60):02d}s.{ext}"
            media.run(["ffmpeg", "-y", "-v", "error", *hw, "-ss", f"{sec:.3f}", "-i", str(src_p), "-frames:v", "1", "-vf", scale_vf, str(out_img)])
    elif mode == "scene_change":
        vf = f"select='gt(scene,0.28)',{scale_vf}"
        media.run([
            "ffmpeg", "-y", "-v", "error", *hw, "-i", str(src_p),
            "-vf", vf, "-vsync", "vfr", str(folder / f"scene_%04d.{ext}")
        ])
    else:
        step = max(0.2, interval_sec if mode == "every_n_sec" else (dur / max(1, even_count)))
        vf = f"fps=1/{step:.4f},{scale_vf}"
        media.run([
            "ffmpeg", "-y", "-v", "error", *hw, "-i", str(src_p),
            "-vf", vf, str(folder / f"frame_%04d.{ext}")
        ])

    imgs = sorted([p for p in folder.glob(f"*.{ext}") if not p.stem.endswith("_grid")])
    if make_contact_grid and len(imgs) >= 2:
        sample_imgs = imgs[:36]
        cols = min(4, len(sample_imgs))
        rows_n = int(math.ceil(len(sample_imgs) / cols))
        tw, th = 420, 236
        canvas = np.full((rows_n * th, cols * tw, 3), 18, dtype=np.uint8)
        for k, ip in enumerate(sample_imgs):
            im = cv2.imdecode(np.fromfile(str(ip), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            resized = cv2.resize(im, (tw - 6, th - 6), interpolation=cv2.INTER_AREA)
            r_i, c_i = divmod(k, cols)
            y0, x0 = r_i * th + 3, c_i * tw + 3
            canvas[y0 : y0 + th - 6, x0 : x0 + tw - 6] = resized
        grid_p = folder / f"00_Tong_hop_luoi_anh_grid.{ext}"
        ok, enc_buf = cv2.imencode(f".{ext}", canvas)
        if ok:
            grid_p.write_bytes(enc_buf.tobytes())

    return str(folder), len(imgs)


# =============================================================================
# TOOL 5: SUBTITLE EXTRACTOR (SRT/VTT/ASS/LRC/BILINGUAL/KARAOKE) & SUMMARY
# =============================================================================
def extract_subtitles_tool(
    source_or_url: str,
    out_format: str = "srt",     # "srt" | "vtt" | "ass" | "lrc" | "karaoke_mp4"
    translate_to: str = "",      # "" = keep original language, or "vi", "en"...
    bilingual: bool = False,
    whisper_model: str = "medium",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> str:
    local_v, title = resolve_input_media(source_or_url, log=log, cancelled=cancelled)
    src_p = Path(local_v).resolve()
    segs, det_lang = _transcribe_cached(
        str(src_p), whisper_model=whisper_model, use_gpu=use_gpu, log=log,
        progress=(lambda f: progress(0.55 * f)) if progress else None,
    )
    if not segs:
        raise RuntimeError("Không tìm thấy lời nói hoặc phụ đề trong video.")

    if translate_to and translate_to != det_lang:
        src_obj = config.LANGUAGES.get(det_lang, config.LANGUAGES["en"])
        tgt_obj = config.LANGUAGES.get(translate_to, config.LANGUAGES["vi"])
        if ai_mode == "gemini":
            from . import auth, gemini_translate
            raw_k = auth.get_account_gemini_key()
            trans = gemini_translate.translate_script_with_gemini(
                segs, src_obj.name, tgt_obj.name, raw_k, log=log or print, cancelled=cancelled
            )
        else:
            trans = llm_engine.translate_script_offline(
                segs, src_obj.name, tgt_obj.name, model_key=offline_model_key, log=log, cancelled=cancelled
            )
        for s, t in zip(segs, trans):
            s["translation"] = t
    else:
        for s in segs:
            s["translation"] = s["text"]

    if out_format == "karaoke_mp4":
        info = media.probe(str(src_p))
        cfg_k = config.Settings(sub_style_mode="karaoke", sub_place_on_old=False)
        ass_txt = subtitles.build_ass(segs, [], 4.0, info["width"], info["height"], "Arial", cfg_k)
        ass_out = src_p.with_name(f"{title}.karaoke.ass")
        mp4_out = src_p.with_name(f"{title}.karaoke.mp4")
        ass_out.write_text(ass_txt, encoding="utf-8-sig")
        enc = pipeline._pick_encoder(use_gpu, info["width"], info["height"])
        enc_f = pipeline._enc_args(enc, 20, info["width"], info["height"], info["fps"])
        import subprocess
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(src_p),
                "-vf", f"subtitles={ass_out.name}", *enc_f, "-c:a", "copy",
                "-movflags", "+faststart", str(mp4_out)
            ],
            cwd=str(src_p.parent), check=True, creationflags=flags,
        )
        if progress:
            progress(1.0)
        return str(mp4_out)

    out_file = src_p.with_name(f"{title}.{out_format}")
    if out_format == "vtt":
        out_file.write_text(subtitles.build_vtt(segs, bilingual=bilingual), encoding="utf-8")
    elif out_format == "lrc":
        out_file.write_text(subtitles.build_lrc(segs), encoding="utf-8")
    elif out_format == "ass":
        cfg_a = config.Settings(sub_style_mode="bilingual" if bilingual else "standard", sub_place_on_old=False)
        out_file.write_text(subtitles.build_ass(segs, [], 4.0, 1920, 1080, "Arial", cfg_a), encoding="utf-8-sig")
    else:
        out_file.write_text(subtitles.build_srt(segs, bilingual=bilingual), encoding="utf-8")

    if progress:
        progress(1.0)
    return str(out_file)
