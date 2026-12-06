"""End-to-end dubbing pipeline.

Stage 1  analyze(): extract audio -> separate vocals -> speech recognition -> translation -> speaker/character analysis
Stage 2  render():  TTS fitted to timing -> mix with background -> OCR old subs -> erase/cover + new subs -> mp4
"""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .config import LANGUAGES, Settings
from . import media
from .media import CREATE_NO_WINDOW

SR = 44100
CHUNK_STREAM_THRESHOLD_SEC = 420.0   # Stream in 300s chunks when video > 7 minutes to keep RAM flat!
CHUNK_WINDOW_SEC = 300.0

_BG_OCR_LOCK = threading.Lock()
_BG_OCR_LANES: dict[tuple[str, str], Future] = {}


def _launch_parallel_ocr_lane(video: str, info: dict, settings: Settings, wd: Path, cancelled) -> bool:
    """Launch CPU subtitle-box OCR concurrently in the background while GPU runs Demucs + Whisper + TTS!
    Returns True if a new parallel lane was started (or is already running)."""
    from . import subtitles

    key = subtitles.roi_cache_key(settings)
    cache = wd / "ocr_subs.json"
    if cache.exists():
        try:
            if json.loads(cache.read_text(encoding="utf-8")).get("key") == key:
                return False
        except Exception:
            pass

    lane_id = (str(Path(video).resolve()), key)
    with _BG_OCR_LOCK:
        old_fut = _BG_OCR_LANES.get(lane_id)
        if old_fut is not None and not old_fut.done():
            return True

        def _bg_job():
            # Use software video decode (`use_hwaccel=False`) so CPU lane never contends with GPU CUDA lane!
            samps = subtitles.detect_subtitles(
                video, info, settings, log=lambda _m: None, progress=None,
                cancelled=cancelled, use_hwaccel=False,
            )
            tmp_c = wd / f"ocr_subs.{os.getpid()}.tmp.json"
            tmp_c.write_text(json.dumps({"key": key, "samples": samps}), encoding="utf-8")
            tmp_c.replace(cache)
            return samps

        ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vd_parallel_ocr")
        fut = ex.submit(_bg_job)
        ex.shutdown(wait=False)
        _BG_OCR_LANES[lane_id] = fut
        return True


def _separate_long_video_chunked(
    video: str,
    total_dur: float,
    sep_mode: str,
    use_gpu: bool,
    vocals_p: Path,
    bg_p: Path,
    music_p: Path,
    sfx_p: Path,
    cb,
    prog_fn,
):
    """Chunked 300s streaming vocal separation so 30–120 minute videos use <350 MB RAM instead of 8+ GB!"""
    import soundfile as sf

    cb.log(f"⚡ Chế độ Cuốn Chiếu ({int(CHUNK_WINDOW_SEC)}s/chặng): giữ mức RAM phẳng cho video dài {total_dur/60:.1f} phút...")
    n_chunks = max(1, int(np.ceil(total_dur / CHUNK_WINDOW_SEC)))

    if sep_mode.startswith("bandit"):
        from . import bandit_sep
        with (
            sf.SoundFile(str(vocals_p), "w", SR, 2, subtype="FLOAT") as f_voc,
            sf.SoundFile(str(music_p), "w", SR, 2, subtype="FLOAT") as f_mus,
            sf.SoundFile(str(sfx_p), "w", SR, 2, subtype="FLOAT") as f_sfx,
            sf.SoundFile(str(bg_p), "w", SR, 2, subtype="FLOAT") as f_bg,
        ):
            for ci in range(n_chunks):
                cb.check()
                st_s = ci * CHUNK_WINDOW_SEC
                du_s = min(CHUNK_WINDOW_SEC, total_dur - st_s)
                if du_s <= 0.05:
                    break
                chunk_aud = media.load_audio_chunk(video, st_s, du_s, SR, 2)
                if chunk_aud.shape[1] == 0:
                    break
                stems = bandit_sep.separate_3stems_array(
                    chunk_aud, orig_sr=SR, log=(cb.log if ci == 0 else (lambda _m: None)),
                    progress=lambda f, b=ci / n_chunks, w=1.0 / n_chunks: prog_fn(0.05 + 0.92 * (b + w * f)),
                    cancelled=cb.cancelled,
                )
                f_voc.write(stems["speech"].T)
                f_mus.write(stems["music"].T)
                f_sfx.write(stems["sfx"].T)
                f_bg.write((stems["music"] + stems["sfx"]).T)
    else:
        from .separate import separate
        with (
            sf.SoundFile(str(vocals_p), "w", SR, 2, subtype="FLOAT") as f_voc,
            sf.SoundFile(str(bg_p), "w", SR, 2, subtype="FLOAT") as f_bg,
        ):
            for ci in range(n_chunks):
                cb.check()
                st_s = ci * CHUNK_WINDOW_SEC
                du_s = min(CHUNK_WINDOW_SEC, total_dur - st_s)
                if du_s <= 0.05:
                    break
                chunk_aud = media.load_audio_chunk(video, st_s, du_s, SR, 2)
                if chunk_aud.shape[1] == 0:
                    break
                voc, bg = separate(
                    chunk_aud, log=(cb.log if ci == 0 else (lambda _m: None)), use_gpu=use_gpu,
                    progress=lambda f, b=ci / n_chunks, w=1.0 / n_chunks: prog_fn(0.05 + 0.92 * (b + w * f)),
                    cancelled=cb.cancelled,
                )
                f_voc.write(voc.T)
                f_bg.write(bg.T)

# Canonical stage identifiers (used by GUI stepper & weighted overall progress tracker)
STAGE_SEPARATE = "Tách âm thanh"
STAGE_ASR = "Nhận dạng giọng nói"
STAGE_TRANSLATE = "Dịch thuật"
STAGE_DIARIZE = "Phân tích giọng & nhân vật"
STAGE_TTS = "Lồng tiếng (TTS)"
STAGE_MIX = "Trộn âm thanh"
STAGE_OCR = "Quét phụ đề cũ (OCR)"
STAGE_RENDER = "Xuất video"


class Callbacks:
    def __init__(self, log=None, progress=None, cancelled=None):
        self.log = log or (lambda m: print(m, flush=True))
        self._progress = progress or (lambda stage, frac: None)
        self.cancelled = cancelled or (lambda: False)

    def stage(self, name: str):
        self.log(f"▶ {name}")
        self._progress(name, 0.0)
        return lambda f: self._progress(name, float(np.clip(f, 0.0, 1.0)))

    def check(self):
        if self.cancelled():
            raise InterruptedError("Đã hủy")


def work_dir(video):
    v = Path(video).resolve()
    d = v.parent / f"{v.stem}_dub"
    d.mkdir(exist_ok=True)
    return d


def load_project(video):
    p = work_dir(video) / "project.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def save_project(video, settings, segments, src_lang):
    p = work_dir(video) / "project.json"
    p.write_text(
        json.dumps(
            {"settings": settings.to_dict(), "source_lang": src_lang, "segments": segments},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )


def _match_lang_code(code: str, fallback: str = "en") -> str:
    if not code:
        return fallback
    if code in LANGUAGES:
        return code
    base = code.split("-")[0]
    if base in LANGUAGES:
        return base
    return fallback


# ============================================================================ STAGE 1: ANALYZE
def analyze(video, settings: Settings, cb: Callbacks = None):
    cb = cb or Callbacks()
    t0 = time.time()
    stage_times: list[str] = []
    video = str(Path(video).resolve())
    wd = work_dir(video)
    info = media.probe(video)
    mode = getattr(settings, "process_mode", "dub_audio")

    if mode == "dub_audio" and not info["has_audio"]:
        cb.log("ℹ Video không có kênh âm thanh — tự động chuyển sang chế độ Quét chữ phụ đề trên video (OCR).")
        mode = "ocr_sub_only"

    cb.log(f"Video {info['width']}x{info['height']} @ {info['fps']:.3f} fps, {info['duration']:.1f}s")

    if mode in ("ocr_sub_only", "ocr_sub_dub"):
        # OCR-First Branch: scan burned-in text directly from movable ROI (works on silent or BGM-only videos!)
        ts = time.time()
        p = cb.stage(STAGE_OCR)
        from . import subtitles
        acc_key = ""
        if getattr(settings, "translation_engine", "gemini") == "gemini":
            try:
                from . import auth
                acc_key = auth.get_account_gemini_key()
            except Exception:
                acc_key = ""

        segs, samples, detected = subtitles.extract_ocr_subtitles(
            video,
            info,
            settings,
            gemini_api_key=acc_key,
            log=cb.log,
            progress=p,
            cancelled=cb.cancelled,
        )
        # Cache OCR detection boxes so Stage 2 (render) erases old subs immediately without rescanning
        try:
            cache = wd / "ocr_subs.json"
            cache.write_text(
                json.dumps({"key": subtitles.roi_cache_key(settings), "samples": samples}),
                encoding="utf-8",
            )
        except Exception:
            pass
        stage_times.append(f"Quét OCR {time.time() - ts:.1f}s")
        p(1.0)
        cb.check()
        if not segs:
            raise RuntimeError(
                "Không quét thấy văn bản phụ đề nào trong khung chọn!\n"
                "👉 Hãy kéo khung màu xanh trên màn hình xem trước đặt đúng vào vùng chứa phụ đề gốc rồi thử lại."
            )
    else:
        # 0. Zero-Idle DAG: Start CPU subtitle-box OCR concurrently while GPU runs Audio Separation & Whisper!
        if settings.blur_old_subs or (settings.burn_new_subs and settings.sub_place_on_old):
            try:
                if _launch_parallel_ocr_lane(video, info, settings, wd, cb.cancelled):
                    cb.log("⚡ Kích hoạt Đa Làn Song Song: CPU quét trước vùng phụ đề ngầm đồng thời trong lúc GPU xử lý âm thanh!")
            except Exception:
                pass

        # 1. Audio extraction & Demucs / BandIt v2 3-Stem separation (cached + chunked streaming for long videos!)
        ts = time.time()
        p = cb.stage(STAGE_SEPARATE)
        vocals_p, bg_p = wd / "vocals.wav", wd / "background.wav"
        sfx_p, music_p = wd / "sfx.wav", wd / "music.wav"
        sep_mode = getattr(settings, "separator_mode", "demucs") or "demucs"

        if settings.separate_vocals:
            if sep_mode.startswith("bandit"):
                if not (vocals_p.exists() and sfx_p.exists() and music_p.exists()):
                    if info["duration"] > CHUNK_STREAM_THRESHOLD_SEC:
                        _separate_long_video_chunked(
                            video, info["duration"], sep_mode, settings.use_gpu,
                            vocals_p, bg_p, music_p, sfx_p, cb, p,
                        )
                    else:
                        from . import bandit_sep
                        audio = media.load_audio(video, SR, 2)
                        p(0.05)
                        cb.check()
                        stems = bandit_sep.separate_3stems_array(
                            audio, orig_sr=SR, log=cb.log,
                            progress=lambda f: p(0.05 + 0.92 * f), cancelled=cb.cancelled
                        )
                        media.save_wav(vocals_p, stems["speech"], SR)
                        media.save_wav(music_p, stems["music"], SR)
                        media.save_wav(sfx_p, stems["sfx"], SR)
                        media.save_wav(bg_p, stems["music"] + stems["sfx"], SR)
                else:
                    cb.log("Dùng lại kết quả tách 3 kênh (Giọng · Nhạc · Tiếng động SFX) đã lưu")
            else:
                if not (vocals_p.exists() and bg_p.exists()):
                    if info["duration"] > CHUNK_STREAM_THRESHOLD_SEC:
                        _separate_long_video_chunked(
                            video, info["duration"], sep_mode, settings.use_gpu,
                            vocals_p, bg_p, music_p, sfx_p, cb, p,
                        )
                    else:
                        from .separate import separate
                        audio = media.load_audio(video, SR, 2)
                        p(0.05)
                        cb.check()
                        vocals, bg = separate(
                            audio, log=cb.log, use_gpu=settings.use_gpu,
                            progress=lambda f: p(0.05 + 0.92 * f), cancelled=cb.cancelled
                        )
                        media.save_wav(vocals_p, vocals, SR)
                        media.save_wav(bg_p, bg, SR)
                else:
                    cb.log("Dùng lại kết quả tách giọng & nhạc nền đã lưu")
            asr_src = vocals_p
        else:
            asr_src = video
        stage_times.append(f"Tách nhạc {time.time() - ts:.1f}s")
        p(1.0)
        cb.check()

        # 2. Speech recognition (Whisper)
        ts = time.time()
        p = cb.stage(STAGE_ASR)
        wav16 = wd / "asr16k.wav"
        media.run(["ffmpeg", "-v", "error", "-y", "-i", str(asr_src), "-ac", "1", "-ar", "16000", str(wav16)])
        from .transcribe import transcribe
        lang = None if settings.source_lang == "auto" else LANGUAGES.get(settings.source_lang, LANGUAGES["en"]).whisper_code
        segs, detected = transcribe(
            wav16, settings.whisper_model, lang, settings.use_gpu, cb.log, p, info["duration"]
        )
        cb.log(f"Nhận dạng được {len(segs)} câu thoại")
        stage_times.append(f"Whisper {time.time() - ts:.1f}s")
        cb.check()
        if not segs:
            raise RuntimeError(
                "Không nhận dạng được lời thoại nào trong video.\n"
                "👉 Nếu video chỉ có chữ phụ đề hiển thị (không có tiếng nói), hãy đổi 'Chế độ xử lý' "
                "sang '📝 Chỉ dịch phụ đề chữ trên video (OCR)'."
            )

        # 3. Speaker Gender / Age / Multi-Character Diarization (runs BEFORE translation so AI knows speaker roles!)
        ts = time.time()
        p = cb.stage(STAGE_DIARIZE)
        try:
            from .gender import analyze_speakers
            y16 = media.load_audio(wav16, 16000, 1)[0]
            p(0.3)
            dmode = getattr(settings, "diarization_mode", "auto_multi") or "auto_multi"
            spk_infos = analyze_speakers(y16, segs, diarization_mode=dmode)
            unique_labels = sorted({x["speaker_label"] for x in spk_infos})
            cb.log(f"Phân tích giọng đọc & nhân vật ({dmode}): {len(unique_labels)} vai ({', '.join(unique_labels)})")
            for s, sp in zip(segs, spk_infos):
                s["gender"] = sp["gender"]
                s["speaker"] = sp["speaker"]
                s["speaker_label"] = sp["speaker_label"]
        except Exception as e:
            cb.log(f"Không phân tích chi tiết được nhân vật ({e}), dùng mặc định Nam")
            for s in segs:
                s["gender"] = "male"
                s["speaker"] = "NAM_1"
                s["speaker_label"] = "Nam 1"
        stage_times.append(f"Phân vai {time.time() - ts:.1f}s")
        p(1.0)
        cb.check()

    # 4. Script Translation (Gemini AI High->Low Cascade or Offline NLLB-200)
    ts = time.time()
    p = cb.stage(STAGE_TRANSLATE)
    src_code = _match_lang_code(detected, fallback=(settings.source_lang if settings.source_lang != "auto" else "en"))
    if detected not in LANGUAGES and src_code != detected:
        cb.log(f"Ngôn ngữ '{detected}' được ánh xạ về '{src_code}'")
    tgt = LANGUAGES.get(settings.target_lang, LANGUAGES["vi"])
    src_obj = LANGUAGES.get(src_code, LANGUAGES["en"])

    if src_obj.nllb == tgt.nllb and settings.source_lang == settings.target_lang:
        translations = [s["text"] for s in segs]
        p(1.0)
    elif getattr(settings, "translation_engine", "gemini") == "gemini":
        from . import auth, gemini_translate
        acc_key = auth.get_account_gemini_key()
        if not acc_key:
            raise RuntimeError(
                "Bạn đang chọn dịch kịch bản bằng Gemini AI nhưng tài khoản chưa lưu khóa API!\n"
                "👉 Vui lòng bấm nút '🔑 Gemini API' ở góc trên thanh tiêu đề để nhập khóa API "
                "(hoặc đổi sang 'NLLB Offline' trong Tùy chỉnh nâng cao)."
            )
        try:
            translations = gemini_translate.translate_script_with_gemini(
                segments=segs,
                src_lang_name=src_obj.name,
                tgt_lang_name=tgt.name,
                raw_api_keys=acc_key,
                style_code=getattr(settings, "translation_style", "auto_natural"),
                custom_notes=getattr(settings, "translation_notes", ""),
                log=cb.log,
                progress=p,
                cancelled=cb.cancelled,
            )
        except InterruptedError:
            raise
        except Exception as gem_err:
            if getattr(settings, "gemini_fallback_nllb", True) and "không hợp lệ" not in str(gem_err).lower():
                cb.log(f"⚠ Gemini AI hết lượt sử dụng ({gem_err}) ➜ Tự động chuyển sang mô hình dự phòng NLLB-200 Offline...")
                from .translate import translate
                translations = translate(
                    [s["text"] for s in segs], src_obj.nllb, tgt.nllb,
                    settings.nllb_model, settings.use_gpu, cb.log, p
                )
            else:
                raise
    elif getattr(settings, "translation_engine", "gemini") == "offline_llm":
        from . import llm_engine
        translations = llm_engine.translate_script_offline(
            segments=segs,
            src_lang_name=src_obj.name,
            tgt_lang_name=tgt.name,
            model_key=getattr(settings, "offline_llm_model", "qwen2.5-3b"),
            style_code=getattr(settings, "translation_style", "auto_natural"),
            custom_notes=getattr(settings, "translation_notes", ""),
            log=cb.log,
            progress=p,
            cancelled=cb.cancelled,
        )
    else:
        from .translate import translate
        translations = translate(
            [s["text"] for s in segs], src_obj.nllb, tgt.nllb,
            settings.nllb_model, settings.use_gpu, cb.log, p
        )

    for s, t in zip(segs, translations):
        s["translation"] = t
    stage_times.append(f"Dịch {time.time() - ts:.1f}s")
    cb.check()

    save_project(video, settings, segs, src_code)
    cb.log(f"⏱ Thống kê tốc độ: {' · '.join(stage_times)}")
    cb.log(f"✔ Hoàn tất phân tích sau {time.time() - t0:.0f}s. Bạn có thể kiểm tra/sửa lời dịch trước khi xuất.")
    return segs, src_code


# ============================================================================ STAGE 2: RENDER
def _rms_active(x, thr=0.005):
    m = np.abs(x) > thr
    return float(np.sqrt(np.mean(x[m] ** 2))) if m.sum() > 100 else 0.0


def _mix(dub, wd, info, settings, video, cb):
    n = len(dub)
    vocals_p, bg_p = wd / "vocals.wav", wd / "background.wav"
    sfx_p = wd / "sfx.wav"
    sep_mode = getattr(settings, "separator_mode", "demucs") or "demucs"

    if not info.get("has_audio", True):
        bg = np.zeros((2, n), np.float32)
        vocals = np.zeros((2, n), np.float32)
    elif settings.separate_vocals and sep_mode == "bandit_sfx_only" and sfx_p.exists() and vocals_p.exists():
        cb.log("🔊 Chế độ chống bản quyền nhạc: giữ 100% tiếng động hiệu ứng (SFX), loại bỏ nhạc nền gốc.")
        bg = media.load_audio(sfx_p, SR, 2)
        vocals = media.load_audio(vocals_p, SR, 2)
    elif settings.separate_vocals and bg_p.exists() and vocals_p.exists():
        bg = media.load_audio(bg_p, SR, 2)
        vocals = media.load_audio(vocals_p, SR, 2)
    elif getattr(settings, "process_mode", "dub_audio") == "ocr_sub_dub":
        # Keep original background music cleanly when dubbing over OCR text video
        bg = media.load_audio(video, SR, 2) * 0.55
        vocals = np.zeros((2, bg.shape[1]), np.float32)
    else:
        bg = np.zeros((2, n), np.float32)
        vocals = media.load_audio(video, SR, 2)
    m = max(n, bg.shape[1], vocals.shape[1])
    pad = lambda a: np.pad(a, ((0, 0), (0, m - a.shape[1]))) if a.ndim == 2 else np.pad(a, (0, m - len(a)))
    bg, vocals, dub = pad(bg), pad(vocals), pad(dub)
    ref = _rms_active(vocals.mean(0))
    cur = _rms_active(dub)
    gain = float(np.clip(ref / cur, 0.5, 2.8)) if cur > 0 and ref > 0 else 1.0
    out = bg + vocals * settings.original_vocals_volume + dub[None, :] * gain * settings.dub_volume
    peak = float(np.abs(out).max()) if out.size else 0
    if peak > 0.98:
        out *= 0.98 / peak
    dur_n = int(info["duration"] * SR)
    if dur_n > 0:
        out = out[:, :dur_n]
    return out.astype(np.float32)


_CACHED_GPU_ENCODER: str | None = None


def _pick_encoder(use_gpu: bool, W: int = 1920, H: int = 1080) -> str:
    global _CACHED_GPU_ENCODER
    if not use_gpu or W > 4096 or H > 4096:
        return "libx264"
    if _CACHED_GPU_ENCODER is not None:
        return _CACHED_GPU_ENCODER

    # Probe native GPU encoders first, then Windows MediaFoundation Hardware MFT (`h264_mf`),
    # which activates NVIDIA NVENC / AMD AMF / Intel QSV on ALL Windows driver versions!
    candidates = [
        ("h264_nvenc", ["-c:v", "h264_nvenc", "-pix_fmt", "yuv420p"]),
        ("h264_amf", ["-c:v", "h264_amf", "-pix_fmt", "yuv420p"]),
        ("h264_qsv", ["-c:v", "h264_qsv", "-pix_fmt", "nv12"]),
        ("h264_mf", ["-c:v", "h264_mf", "-hw_encoding", "true", "-rate_control", "u_vbr", "-b:v", "4000k", "-pix_fmt", "nv12"]),
    ]
    for enc_name, enc_test_args in candidates:
        try:
            media.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=640x360:d=0.2:r=25",
                *enc_test_args, "-f", "mp4", os.devnull, "-y"
            ])
            _CACHED_GPU_ENCODER = enc_name
            return enc_name
        except Exception:
            continue

    _CACHED_GPU_ENCODER = "libx264"
    return "libx264"


def _enc_args(encoder: str, crf: int, W: int = 1920, H: int = 1080, fps: float = 30.0) -> list[str]:
    if encoder == "h264_nvenc":
        from .hw_profile import get_hw_profile
        nv_preset = "p4" if get_hw_profile().compute_major >= 7 else "p3"
        return ["-c:v", "h264_nvenc", "-preset", nv_preset, "-rc", "vbr", "-cq", str(crf + 1), "-b:v", "0", "-pix_fmt", "yuv420p"]
    if encoder == "h264_amf":
        return ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", str(crf), "-qp_p", str(crf + 1), "-pix_fmt", "yuv420p"]
    if encoder == "h264_qsv":
        return ["-c:v", "h264_qsv", "-preset", "faster", "-global_quality", str(crf + 1), "-pix_fmt", "nv12"]
    if encoder == "h264_mf":
        # Windows Hardware MFT (NVIDIA H.264 Encoder MFT / AMD / Intel QSV): scale VBR bitrate cleanly by resolution
        bpp = 0.12 * (2.0 ** ((20.0 - float(crf)) / 6.0))
        kbps = int(np.clip(W * H * min(float(fps or 30.0), 60.0) * bpp / 1000.0, 2500, 28000))
        return ["-c:v", "h264_mf", "-hw_encoding", "true", "-rate_control", "u_vbr", "-b:v", f"{kbps}k", "-pix_fmt", "nv12"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p"]


def render(video, settings: Settings, segments, cb: Callbacks = None, output=None):
    cb = cb or Callbacks()
    t0 = time.time()
    stage_times: list[str] = []
    video = str(Path(video).resolve())
    wd = work_dir(video)
    info = media.probe(video)
    W, H = info["width"], info["height"]
    tgt = LANGUAGES.get(settings.target_lang, LANGUAGES["vi"])
    mode = getattr(settings, "process_mode", "dub_audio")
    need_tts = mode in ("dub_audio", "ocr_sub_dub")
    from .hw_profile import get_hw_profile
    prof = get_hw_profile()
    save_project(video, settings, segments, (load_project(video) or {}).get("source_lang", "auto"))

    audio_p = None
    if need_tts:
        # 1. TTS with OmniVoice AI (Zero-Shot Clone / Voice Design) or Edge Neural TTS + Elastic Timeline
        ts = time.time()
        p = cb.stage(STAGE_TTS)
        from .gender import resolve_voice_for_segment
        from . import omnivoice_tts
        from .tts import synthesize_track

        for s in segments:
            s["voice"] = resolve_voice_for_segment(s, settings)

        want_omni = getattr(settings, "tts_engine", "omnivoice") == "omnivoice"
        if want_omni and not omnivoice_tts.is_omnivoice_available():
            cb.log(
                "⚠ Phiên bản cài đặt hiện tại chưa tích hợp gói thư viện OmniVoice AI — "
                "tự động chuyển sang Edge Neural TTS (vui lòng chạy file Setup v2.4.0 để dùng OmniVoice)."
            )
            want_omni = False

        if want_omni:
            vocals_p = wd / "vocals.wav"
            if vocals_p.exists():
                ref_src = vocals_p
            elif info["has_audio"] and mode == "dub_audio":
                ref_src = video
            else:
                ref_src = None
            dub, tinfo = omnivoice_tts.synthesize_track_omnivoice(
                segments,
                info["duration"],
                str(wd / "tts_omni"),
                target_lang=settings.target_lang,
                vocals_path=ref_src,
                preset=getattr(settings, "omnivoice_preset", "design_auto"),
                ref_audio_path=getattr(settings, "omnivoice_ref_audio", ""),
                use_gpu=settings.use_gpu,
                max_speedup=settings.max_speedup,
                min_gap_ms=getattr(settings, "min_gap_ms", 240),
                num_step=int(getattr(settings, "omnivoice_steps", 16)),
                speech_speed=float(getattr(settings, "speech_speed", 1.0)),
                diarization_mode=getattr(settings, "diarization_mode", "auto_multi"),
                log=cb.log,
                progress=p,
                cancelled=cb.cancelled,
            )
        else:
            dub, tinfo = synthesize_track(
                segments,
                info["duration"],
                str(wd / "tts"),
                max_speedup=settings.max_speedup,
                min_gap_ms=getattr(settings, "min_gap_ms", 240),
                speech_speed=float(getattr(settings, "speech_speed", 1.0)),
                log=cb.log,
                progress=p,
                cancelled=cb.cancelled,
            )
        stage_times.append(f"Giọng đọc {time.time() - ts:.1f}s")
        fast = sum(1 for t in tinfo if t["speed"] > settings.max_speedup * 1.05)
        if fast:
            cb.log(f"ℹ Có {fast} câu thoại dịch khá dài đã được tự động cân chỉnh giãn nhịp.")
        cb.check()

        # 2. Mix Audio
        ts = time.time()
        p = cb.stage(STAGE_MIX)
        mix = _mix(dub, wd, info, settings, video, cb)
        audio_p = wd / "dub_audio.wav"
        media.save_wav(audio_p, mix, SR)
        stage_times.append(f"Trộn nhạc {time.time() - ts:.1f}s")
        p(1.0)
        cb.check()
    else:
        # Subtitle-only mode: keep exact burned-in frame timings (no TTS drift!)
        for s in segments:
            s.pop("dub_start", None)
            s.pop("dub_end", None)
        cb.log("📝 Chế độ chỉ dịch phụ đề: giữ nguyên âm thanh gốc (hoặc không tiếng), không chèn giọng đọc.")

    # 3. Old Subtitle Detection (Zero-Idle Parallel DAG Join or Fast Multi-Core OCR!)
    samples = []
    if settings.blur_old_subs or (settings.burn_new_subs and settings.sub_place_on_old):
        ts = time.time()
        p = cb.stage(STAGE_OCR)
        from .subtitles import detect_subtitles, roi_cache_key
        key = roi_cache_key(settings)
        cache = wd / "ocr_subs.json"
        data = {}
        if cache.exists():
            try:
                data = json.loads(cache.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        if data.get("key") == key:
            samples = data["samples"]
            cb.log("⚡ Kế thừa ngay kết quả vùng phụ đề OCR đã quét sẵn (0.0s chờ)")
        else:
            lane_id = (str(Path(video).resolve()), key)
            with _BG_OCR_LOCK:
                bg_fut = _BG_OCR_LANES.get(lane_id)
            if bg_fut is not None:
                try:
                    cb.log("⚡ Đang gom kết quả từ Làn OCR chạy song song ngầm...")
                    samples = bg_fut.result()
                except InterruptedError:
                    raise
                except Exception:
                    samples = []
                finally:
                    with _BG_OCR_LOCK:
                        _BG_OCR_LANES.pop(lane_id, None)
            if not samples and not cache.exists():
                samples = detect_subtitles(video, info, settings, cb.log, p, cancelled=cb.cancelled)
                cache.write_text(json.dumps({"key": key, "samples": samples}), encoding="utf-8")
        stage_times.append(f"OCR {time.time() - ts:.1f}s")
        p(1.0)
        cb.check()

    # 4. Generate Clean Synced ASS & SRT Subtitles (Standard / Karaoke / Bilingual)
    from .subtitles import build_ass, build_srt, Blurrer
    is_bilingual = getattr(settings, "sub_style_mode", "standard") == "bilingual"
    srt_content = build_srt(segments, bilingual=is_bilingual)
    (wd / "subs.srt").write_text(srt_content, encoding="utf-8")
    ass_name = "subs.ass"
    (wd / ass_name).write_text(
        build_ass(segments, samples, settings.ocr_fps, W, H, tgt.font, settings),
        encoding="utf-8-sig",
    )

    # 5. Video Encode & Subtitle Burn (ROI Strip Patching + GPU hwaccel decode + GPU NVENC/AMF/QSV encode!)
    ts = time.time()
    p = cb.stage(STAGE_RENDER)
    reup_on = bool(getattr(settings, "reup_enabled", False))
    suffix = "sub" if mode == "ocr_sub_only" else "dub"
    if reup_on:
        suffix += "_reup"
    final_out = Path(output) if output else Path(video).with_name(f"{Path(video).stem}_{settings.target_lang}_{suffix}.mp4")
    final_out = final_out.resolve()
    out = (wd / "_pre_reup_stage.mp4") if reup_on else final_out
    encoder = _pick_encoder(settings.use_gpu, W, H)
    enc_flags = _enc_args(encoder, settings.video_crf, W, H, info["fps"])
    hwaccel = prof.ffmpeg_hwaccel if settings.use_gpu else ""
    vf = [f"subtitles={ass_name}"] if settings.burn_new_subs else []
    use_blur = settings.blur_old_subs and any(s["blocks"] for s in samples)
    enc_label = f"{encoder} (GPU Hardware MFT)" if encoder == "h264_mf" else encoder
    dur_sec = max(0.1, float(info["duration"]))
    log_f = open(wd / "ffmpeg_render.log", "wb")
    try:
        if not use_blur:
            cb.log(f"Mã hóa video đầu ra trực tiếp bằng {enc_label}")
            cmd = ["ffmpeg", "-y", "-progress", "pipe:1", "-nostats"]
            if hwaccel:
                cmd += ["-hwaccel", "auto"]
            cmd += ["-i", video]
            if audio_p is not None:
                cmd += ["-i", str(audio_p)]
            if vf:
                cmd += ["-vf", ",".join(vf)]
            if audio_p is not None:
                cmd += ["-map", "0:v:0", "-map", "1:a:0"] + enc_flags + [
                    "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)
                ]
            elif info["has_audio"]:
                cmd += ["-map", "0:v:0", "-map", "0:a:0"] + enc_flags + [
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)
                ]
            else:
                cmd += ["-map", "0:v:0", "-an"] + enc_flags + [
                    "-movflags", "+faststart", str(out)
                ]

            proc = subprocess.Popen(
                cmd, cwd=str(wd), stderr=log_f, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", errors="ignore", creationflags=CREATE_NO_WINDOW
            )
            try:
                for line in proc.stdout:
                    if cb.cancelled():
                        proc.kill()
                        raise InterruptedError("Đã hủy")
                    if line.startswith("out_time_us="):
                        try:
                            us = int(line.split("=", 1)[1].strip())
                            p(min(0.99, (us / 1_000_000.0) / dur_sec))
                        except ValueError:
                            pass
            finally:
                if proc.stdout:
                    proc.stdout.close()
            proc.wait()
        else:
            blur = Blurrer(samples, settings.ocr_fps, W, H, settings.blur_style)
            fps_str = info["fps_str"] or f"{info['fps']}"
            strip_bounds = blur.compute_strip_bounds()
            use_strip_patch = bool(strip_bounds and (strip_bounds[2] * strip_bounds[3]) <= 0.65 * (W * H))
            total = max(1, int(info["duration"] * info["fps"]))
            fps = info["fps"]
            n_workers = max(1, int(prof.blur_workers))
            max_inflight = n_workers * 3

            if use_strip_patch:
                bx, by, bw, bh = strip_bounds
                saved_pct = max(1, int(round(100.0 * (1.0 - (bw * bh) / max(1, W * H)))))
                cb.log(
                    f"⚡ Xuất video Ghép Dải Vá Cục Bộ ({bw}x{bh} px · giảm {saved_pct}% băng thông RAM · {n_workers} luồng) bằng {enc_label}"
                )
                sub_tail = f",subtitles={ass_name}" if settings.burn_new_subs else ""
                fc = (
                    f"[0:v]fps={fps_str},scale={W}:{H}[base];"
                    f"[base][1:v]overlay={bx}:{by}:shortest=1{sub_tail}[vout]"
                )
                cmd = ["ffmpeg", "-y"]
                if hwaccel:
                    cmd += ["-hwaccel", "auto"]
                cmd += [
                    "-i", video,
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{bw}x{bh}", "-r", fps_str, "-i", "-",
                ]
                if audio_p is not None:
                    cmd += ["-i", str(audio_p)]
                cmd += ["-filter_complex", fc]
                if audio_p is not None:
                    cmd += ["-map", "[vout]", "-map", "2:a:0"] + enc_flags + [
                        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)
                    ]
                elif info["has_audio"]:
                    cmd += ["-map", "[vout]", "-map", "0:a:0"] + enc_flags + [
                        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)
                    ]
                else:
                    cmd += ["-map", "[vout]", "-an"] + enc_flags + [
                        "-movflags", "+faststart", str(out)
                    ]

                proc = subprocess.Popen(
                    cmd, cwd=str(wd), stdin=subprocess.PIPE, stderr=log_f,
                    stdout=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW,
                    bufsize=max(bw * bh * 3 * 4, 256 * 1024),
                )

                def _proc_strip(s_copy, t_s: float) -> bytes:
                    return blur.apply_strip(s_copy, t_s, bx, by).tobytes()

                try:
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        pending_q = deque()
                        written = 0
                        for i, strip_frm in media.read_crop_frames(video, fps_str, W, H, bx, by, bw, bh, hwaccel=hwaccel):
                            t_sec = i / fps
                            if not blur.rects_at(t_sec):
                                raw_b = strip_frm.tobytes()
                                pending_q.append(pool.submit(lambda b=raw_b: b))
                            else:
                                pending_q.append(pool.submit(_proc_strip, strip_frm.copy(), t_sec))

                            if len(pending_q) >= max_inflight:
                                proc.stdin.write(pending_q.popleft().result())
                                written += 1
                                if written % 20 == 0:
                                    p(min(0.99, written / total))
                                    if cb.cancelled():
                                        proc.kill()
                                        raise InterruptedError("Đã hủy")

                        while pending_q:
                            proc.stdin.write(pending_q.popleft().result())
                            written += 1
                            if written % 20 == 0:
                                p(min(0.99, written / total))
                                if cb.cancelled():
                                    proc.kill()
                                    raise InterruptedError("Đã hủy")
                finally:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                proc.wait()
            else:
                cb.log(f"Mã hóa video toàn khung bằng {enc_label} ({n_workers} luồng xóa sub)")
                cmd = [
                    "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{W}x{H}", "-r", fps_str, "-i", "-"
                ]
                if audio_p is not None:
                    cmd += ["-i", str(audio_p)]
                elif info["has_audio"]:
                    cmd += ["-i", video]
                if vf:
                    cmd += ["-vf", ",".join(vf)]
                if audio_p is not None:
                    cmd += ["-map", "0:v:0", "-map", "1:a:0"] + enc_flags + [
                        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)
                    ]
                elif info["has_audio"]:
                    cmd += ["-map", "0:v:0", "-map", "1:a:0"] + enc_flags + [
                        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)
                    ]
                else:
                    cmd += ["-map", "0:v:0", "-an"] + enc_flags + [
                        "-movflags", "+faststart", str(out)
                    ]

                proc = subprocess.Popen(
                    cmd, cwd=str(wd), stdin=subprocess.PIPE, stderr=log_f,
                    stdout=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW,
                    bufsize=W * H * 3 * 2,
                )

                def _process_frame_bytes(frm_copy, t_sec: float) -> bytes:
                    return blur.apply(frm_copy, t_sec).tobytes()

                try:
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        pending_q = deque()
                        written = 0
                        for i, frame in media.read_frames(video, fps_str, W, H, hwaccel=hwaccel):
                            t_sec = i / fps
                            if not blur.rects_at(t_sec):
                                raw_b = frame.tobytes()
                                pending_q.append(pool.submit(lambda b=raw_b: b))
                            else:
                                pending_q.append(pool.submit(_process_frame_bytes, frame.copy(), t_sec))

                            if len(pending_q) >= max_inflight:
                                proc.stdin.write(pending_q.popleft().result())
                                written += 1
                                if written % 15 == 0:
                                    p(min(0.99, written / total))
                                    if cb.cancelled():
                                        proc.kill()
                                        raise InterruptedError("Đã hủy")

                        while pending_q:
                            proc.stdin.write(pending_q.popleft().result())
                            written += 1
                            if written % 15 == 0:
                                p(min(0.99, written / total))
                                if cb.cancelled():
                                    proc.kill()
                                    raise InterruptedError("Đã hủy")
                finally:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                proc.wait()
    finally:
        log_f.close()

    if proc.returncode != 0:
        tail = (wd / "ffmpeg_render.log").read_text("utf-8", "ignore")[-2000:]
        raise RuntimeError("FFmpeg lỗi khi xuất video:\n" + tail)

    # Optional Re-up Framing + Logo Watermark pass
    if reup_on:
        from . import reup
        cb.log(f"🖼 Đang đóng khung Video Re-up ({settings.reup_aspect}, {settings.reup_layout})...")
        reup.render_standalone_reup(
            video_path=str(out),
            out_path=str(final_out),
            aspect_code=getattr(settings, "reup_aspect", "9:16"),
            layout_code=getattr(settings, "reup_layout", "blur_pad"),
            logo_path=getattr(settings, "reup_logo_path", ""),
            logo_pos=getattr(settings, "reup_logo_pos", "top_right"),
            logo_scale_pct=int(getattr(settings, "reup_logo_scale", 14)),
            use_gpu=settings.use_gpu,
            log=cb.log,
        )
        reup.record_reup_done(video, str(final_out))
        try:
            out.unlink(missing_ok=True)
        except Exception:
            pass
        out = final_out

    # Optional Dual-Audio Track (Keep Original Audio as Track 2)
    if getattr(settings, "keep_orig_audio_track", False) and info.get("has_audio") and need_tts:
        dual_tmp = out.with_name(out.stem + "._dual_tmp.mp4")
        try:
            media.run([
                "ffmpeg", "-y", "-v", "error", "-i", str(out), "-i", video,
                "-map", "0:v:0", "-map", "0:a:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a:0", "copy", "-c:a:1", "aac", "-b:a:1", "160k",
                "-metadata:s:a:0", f"title=Dubbed ({settings.target_lang})",
                "-metadata:s:a:1", "title=Original Audio",
                "-movflags", "+faststart", str(dual_tmp)
            ])
            if dual_tmp.is_file() and dual_tmp.stat().st_size > 1024:
                dual_tmp.replace(out)
                cb.log("🎧 Đã giữ nguyên âm thanh gốc làm Luồng âm thanh thứ 2 trong tệp MP4.")
        except Exception:
            dual_tmp.unlink(missing_ok=True)

    # Optional Companion External .srt file
    if getattr(settings, "save_external_srt", False):
        ext_srt_p = out.with_suffix(f".{settings.target_lang}.srt")
        ext_srt_p.write_text(srt_content, encoding="utf-8")
        cb.log(f"📝 Đã lưu tệp phụ đề rời: {ext_srt_p.name}")

    # Optional Companion .post.txt (Title, Description, Summary & Hashtags)
    if getattr(settings, "reup_gen_post_txt", False):
        from . import reup
        ai_m = "offline_llm" if getattr(settings, "translation_engine", "gemini") == "offline_llm" else "gemini"
        post_p = reup.write_post_companion_txt(
            video_out_path=str(out),
            title=Path(video).stem,
            transcript_or_translation=[s.get("translation") or s.get("text", "") for s in segments],
            target_lang=settings.target_lang,
            ai_mode=ai_m,
        )
        cb.log(f"#️⃣ Đã tạo bài viết mô tả & hashtag đăng kênh: {Path(post_p).name}")

    # Register output in unified Library
    try:
        from . import social_hub
        social_hub.register_library_item(
            file_path=str(out),
            title=out.stem,
            source_url=video,
            kind="reup" if reup_on else "dubbed",
        )
    except Exception:
        pass

    stage_times.append(f"Xuất video {time.time() - ts:.1f}s")
    p(1.0)
    cb.log(f"⏱ Thống kê tốc độ: {' · '.join(stage_times)}")
    cb.log(f"✔ Hoàn tất xuất video sau {time.time() - t0:.0f}s: {out}")
    return str(out)
