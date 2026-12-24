"""End-to-end dubbing pipeline.

Stage 1  analyze(): extract audio -> separate vocals -> speech recognition -> translation -> speaker/character analysis
Stage 2  render():  TTS fitted to timing -> mix with background -> OCR old subs -> erase/cover + new subs -> mp4
"""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
import re
import subprocess
import sys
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
                    chunk_aud, orig_sr=SR, use_gpu=use_gpu, log=(cb.log if ci == 0 else (lambda _m: None)),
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


class NoSpeechError(RuntimeError):
    """Raised when a video contains only background music / silence with zero human dialogue."""
    pass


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


def work_dir(video, create: bool = True):
    from . import storage_optimizer
    return storage_optimizer.dub_work_dir_for_video(str(video), create=create)


def load_project(video):
    p = work_dir(video, create=False) / "project.json"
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
    if getattr(settings, "use_gpu", True):
        try:
            from . import gpu_accel
            gpu_accel.ensure_directml_ort(log=cb.log)
        except Exception:
            pass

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
        # 0. Zero-Idle DAG: Start CPU subtitle-box OCR concurrently ONLY on >=8-thread CPUs!
        # On 4-core / 6-core chips (low_cpu_mode), running software video decode + CPU OCR concurrently
        # saturates all cores and starves the GPU feeder; running GPU DirectML/CUDA OCR sequentially is much faster!
        if settings.blur_old_subs or (settings.burn_new_subs and settings.sub_place_on_old):
            try:
                from .hw_profile import get_hw_profile as _get_hwp
                _p_now = _get_hwp()
                if _p_now.low_cpu_mode:
                    if getattr(settings, "use_gpu", True) and _p_now.tier != "cpu":
                        cb.log("🛡 Bảo vệ Chip ít nhân: Tắt quét OCR CPU chạy ngầm để dành trọn tài nguyên cho Card đồ họa!")
                elif _launch_parallel_ocr_lane(video, info, settings, wd, cb.cancelled):
                    cb.log("⚡ Kích hoạt Đa Làn Song Song: CPU quét trước vùng phụ đề ngầm đồng thời trong lúc GPU xử lý âm thanh!")
            except Exception:
                pass

        # 1. Audio extraction & Demucs / BandIt v2 3-Stem separation (cached + chunked streaming for long videos!)
        ts = time.time()
        p = cb.stage(STAGE_SEPARATE)
        vocals_p, bg_p = wd / "vocals.wav", wd / "background.wav"
        sfx_p, music_p = wd / "sfx.wav", wd / "music.wav"
        sep_mode = getattr(settings, "separator_mode", "demucs") or "demucs"
        amode = _resolve_audio_mix_mode(settings)
        needs_clean_clone = (
            getattr(settings, "tts_engine", "omnivoice") == "omnivoice"
            and getattr(settings, "omnivoice_preset", "design_auto") == "clone_auto"
        )
        should_separate = (amode in ("clean_bgm", "sep_blend")) or needs_clean_clone

        if should_separate:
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
                            audio, orig_sr=SR, use_gpu=settings.use_gpu, log=cb.log,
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
            if amode == "voiceover_duck":
                cb.log("🎙 Chế độ Thuyết minh (giữ cả thoại & âm gốc nhỏ): giữ nguyên rãnh âm phim gốc, bỏ qua tách kênh để tăng tốc!")
            asr_src = vocals_p if vocals_p.exists() else video
        stage_times.append(f"Tách nhạc {time.time() - ts:.1f}s")
        p(1.0)
        cb.check()

        # 2. Speech recognition (Whisper + Dual-Source Zero-Drop Gap Recovery!)
        ts = time.time()
        p = cb.stage(STAGE_ASR)
        wav16 = wd / "asr16k.wav"
        media.run(["ffmpeg", "-v", "error", "-y", "-i", str(asr_src), "-ac", "1", "-ar", "16000", str(wav16)])
        orig16 = wav16
        if str(Path(asr_src).resolve()) != str(Path(video).resolve()):
            orig16 = wd / "orig16k.wav"
            if not orig16.exists():
                try:
                    media.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-ac", "1", "-ar", "16000", str(orig16)])
                except Exception:
                    orig16 = wav16

        from .transcribe import transcribe, recover_missed_speech_gaps
        lang = None if settings.source_lang == "auto" else LANGUAGES.get(settings.source_lang, LANGUAGES["en"]).whisper_code
        segs, detected = transcribe(
            wav16, settings.whisper_model, lang, settings.use_gpu, cb.log, p, info["duration"]
        )
        # If separated vocals lost all speech (heavy BGM/SFX attenuation), retry directly on raw movie audio!
        if not segs and orig16 != wav16 and orig16.exists():
            cb.log("🛡 Rãnh tách giọng quá nhỏ — tự động quét trực tiếp rãnh âm thanh gốc của phim...")
            segs, detected = transcribe(
                orig16, settings.whisper_model, lang, settings.use_gpu, cb.log, p, info["duration"]
            )
        elif segs and info["duration"] >= 3.0:
            try:
                segs = recover_missed_speech_gaps(
                    segs,
                    vocals_wav16k_path=wav16,
                    orig_wav16k_path=orig16,
                    model_name=settings.whisper_model,
                    language=lang or detected,
                    use_gpu=settings.use_gpu,
                    total_duration=info["duration"],
                    log=cb.log,
                )
            except Exception as rec_err:
                cb.log(f"ℹ Bỏ qua bước quét bù khoảng trống ({rec_err})")

        cb.log(f"Nhận dạng được {len(segs)} câu thoại")
        stage_times.append(f"Whisper {time.time() - ts:.1f}s")
        cb.check()
        if not segs:
            raise NoSpeechError(
                "Không nhận dạng được lời thoại nào trong video (video chỉ có nhạc nền hoặc im lặng).\n"
                "👉 Nếu video chỉ có chữ phụ đề hiển thị (không có tiếng nói), hãy đổi 'Chế độ xử lý' "
                "sang '📝 Chỉ dịch phụ đề chữ trên video (OCR)'."
            )

        # 3. Audio-Visual Neural Speaker Diarization & 7-Age Demographic Casting (runs BEFORE translation!)
        ts = time.time()
        p = cb.stage(STAGE_DIARIZE)
        try:
            from . import neural_casting
            from .gender import analyze_speakers
            y16 = media.load_audio(wav16, 16000, 1)[0]
            if orig16 != wav16 and orig16.exists():
                try:
                    y16_orig = media.load_audio(orig16, 16000, 1)[0]
                    n_min = min(len(y16), len(y16_orig))
                    # Reinforce any UVR/Demucs-muted vocal frames with gentle original speech signal for CAM++ voiceprints
                    quiet_mask = np.abs(y16[:n_min]) < 0.004
                    if np.any(quiet_mask):
                        y16 = y16.copy()
                        y16[:n_min] = np.where(quiet_mask, y16[:n_min] + 0.55 * y16_orig[:n_min], y16[:n_min])
                except Exception:
                    pass
            p(0.18)
            dmode = getattr(settings, "diarization_mode", "auto_multi") or "auto_multi"
            if dmode == "auto_multi":
                segs = neural_casting.split_multi_speaker_segments(y16, segs, sr=16000, log=cb.log)
            p(0.38)
            spk_infos = analyze_speakers(
                y16, segs, diarization_mode=dmode, video_path=video, log=cb.log
            )
            unique_labels = sorted({x["speaker_label"] for x in spk_infos})
            cb.log(
                f"🎭 Đạo diễn Phân vai Đa giác quan ({dmode}): phát hiện {len(unique_labels)} nhân vật ({', '.join(unique_labels)})"
            )
            for s, sp in zip(segs, spk_infos):
                s["gender"] = sp["gender"]
                s["age_group"] = sp.get("age_group", "young")
                s["speaker"] = sp["speaker"]
                s["speaker_label"] = sp["speaker_label"]
                s.pop("words", None)
        except Exception as e:
            cb.log(f"Không phân tích chi tiết được nhân vật ({e}), dùng mặc định Nam")
            for s in segs:
                s["gender"] = "male"
                s["age_group"] = "young"
                s["speaker"] = "NAM_1"
                s["speaker_label"] = "👨 Nam trẻ"
                s.pop("words", None)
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
    elif getattr(settings, "translation_engine", "gemini") == "google_free":
        from .translate import translate_google_free
        translations = translate_google_free(
            [s["text"] for s in segs],
            src_lang=src_code,
            tgt_lang=settings.target_lang,
            log=cb.log,
            progress=p,
            cancelled=cb.cancelled,
        )
    elif getattr(settings, "translation_engine", "gemini") == "gemini":
        from . import auth, gemini_translate
        acc_key = auth.get_account_gemini_key()
        if not acc_key:
            cb.log("ℹ Chưa cấu hình khóa Gemini API ➜ Tự động chuyển sang 🌐 Google Dịch Miễn Phí (không cần API Key)...")
            from .translate import translate_google_free
            translations = translate_google_free(
                [s["text"] for s in segs],
                src_lang=src_code,
                tgt_lang=settings.target_lang,
                log=cb.log,
                progress=p,
                cancelled=cb.cancelled,
            )
        else:
            try:
                eff_style = getattr(settings, "translation_style", "auto_natural")
                try:
                    from . import gemini_hub
                    eff_style = gemini_hub.analyze_script_decisions(
                        segs,
                        raw_api_keys=acc_key,
                        current_style=eff_style,
                        allow_role_refinement=(
                            getattr(settings, "diarization_mode", "auto_multi") == "auto_multi"
                            and mode == "dub_audio"
                        ),
                        log=cb.log,
                    )
                except Exception:
                    pass
                translations = gemini_translate.translate_script_with_gemini(
                    segments=segs,
                    src_lang_name=src_obj.name,
                    tgt_lang_name=tgt.name,
                    raw_api_keys=acc_key,
                    style_code=eff_style,
                    custom_notes=getattr(settings, "translation_notes", ""),
                    log=cb.log,
                    progress=p,
                    cancelled=cb.cancelled,
                )
            except InterruptedError:
                raise
            except Exception as gem_err:
                if getattr(settings, "gemini_fallback_nllb", True) and "không hợp lệ" not in str(gem_err).lower():
                    cb.log(f"⚠ Gemini AI hết lượt ({gem_err}) ➜ Tự động chuyển sang 🌐 Google Dịch Miễn Phí...")
                    try:
                        from .translate import translate_google_free
                        translations = translate_google_free(
                            [s["text"] for s in segs],
                            src_lang=src_code,
                            tgt_lang=settings.target_lang,
                            log=cb.log,
                            progress=p,
                            cancelled=cb.cancelled,
                        )
                    except Exception:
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
        clean_t = (t or "").strip()
        s["translation"] = clean_t if clean_t else (s.get("text") or "").strip()
    stage_times.append(f"Dịch {time.time() - ts:.1f}s")
    cb.check()

    save_project(video, settings, segs, src_code)
    cb.log(f"⏱ Thống kê tốc độ: {' · '.join(stage_times)}")
    cb.log(f"✔ Hoàn tất phân tích sau {time.time() - t0:.0f}s. Bạn có thể kiểm tra/sửa lời dịch trước khi xuất.")
    return segs, src_code


# ============================================================================ STAGE 2: RENDER
def _resolve_audio_mix_mode(settings) -> str:
    """Resolve effective audio mixing mode with full backward-compatibility for saved projects."""
    amode = getattr(settings, "audio_mix_mode", "") or ""
    if amode in ("clean_bgm", "voiceover_duck", "sep_blend", "dub_only"):
        if amode == "clean_bgm" and not getattr(settings, "separate_vocals", True):
            return "voiceover_duck" if float(getattr(settings, "original_vocals_volume", 0.0)) > 0.02 else "dub_only"
        return amode
    if getattr(settings, "separate_vocals", True):
        return "sep_blend" if float(getattr(settings, "original_vocals_volume", 0.0)) > 0.02 else "clean_bgm"
    return "voiceover_duck" if float(getattr(settings, "original_vocals_volume", 0.0)) > 0.02 else "dub_only"


def _rms_active(x, thr=0.005):
    m = np.abs(x) > thr
    return float(np.sqrt(np.mean(x[m] ** 2))) if m.sum() > 100 else 0.0


def _apply_broadcast_ducking(
    stereo_track: np.ndarray,
    dub_mono: np.ndarray,
    sr: int,
    duck_level: float,
    idle_level: float = 0.80,
) -> np.ndarray:
    """Smooth TV/Cinema sidechain auto-ducker:
    - Lowers `stereo_track` smoothly to `duck_level` 100ms BEFORE dubbed speech starts.
    - Holds steady across short <550ms breath pauses (zero pumping between clauses).
    - Smoothly restores `stereo_track` to `idle_level` during true non-speaking action/music scenes.
    """
    m = stereo_track.shape[1]
    if m == 0 or len(dub_mono) == 0:
        return stereo_track * float(duck_level)

    blk = max(256, int(0.025 * sr))  # 25ms envelope resolution
    n_blk = (m + blk - 1) // blk
    pad_len = n_blk * blk - len(dub_mono)
    dub_pad = np.pad(dub_mono[:m], (0, max(0, pad_len)))
    b_rms = np.sqrt(np.mean(dub_pad.reshape(n_blk, blk) ** 2, axis=1))
    peak_r = float(np.max(b_rms)) if b_rms.size else 0.0
    if peak_r < 1e-4:
        return stereo_track * float(max(duck_level, idle_level))

    active = (b_rms > max(0.0028, peak_r * 0.045)).astype(np.float32)
    # Asymmetric hold: 4 blocks (100ms) pre-roll lookahead + 22 blocks (550ms) post-speech hold
    pre_b, post_b = 4, 22
    kernel = np.ones(pre_b + 1 + post_b, dtype=np.float32)
    conv = np.convolve(active, kernel, mode="full")[pre_b : pre_b + n_blk]
    held = (conv > 0.5).astype(np.float32)

    hi_lv = float(max(duck_level, idle_level))
    lo_lv = float(np.clip(duck_level, 0.0, 1.0))
    g_blk = np.where(held > 0.5, lo_lv, hi_lv).astype(np.float32)

    # Smooth with a 15-block (~375ms) Hann filter for broadcast-grade transitions
    if n_blk >= 4:
        win = np.hanning(15).astype(np.float32)
        win /= float(np.sum(win))
        g_pad = np.pad(g_blk, (7, 7), mode="edge")
        g_blk = np.convolve(g_pad, win, mode="valid")

    centers = (np.arange(n_blk, dtype=np.float32) + 0.5) * blk
    env = np.interp(np.arange(m, dtype=np.float32), centers, g_blk).astype(np.float32)
    return stereo_track * env[None, :]


def _ensure_separated_stems_for_render(wd: Path, video, info: dict, settings, cb) -> None:
    """If user analyzed in Voice-over mode (skipping Demucs) and later switched to Clean BGM / Blend
    before clicking Render, separate stems on-demand so original vocals are properly isolated."""
    vocals_p, bg_p = wd / "vocals.wav", wd / "background.wav"
    sfx_p, music_p = wd / "sfx.wav", wd / "music.wav"
    sep_mode = getattr(settings, "separator_mode", "demucs") or "demucs"
    if sep_mode.startswith("bandit"):
        if vocals_p.exists() and sfx_p.exists():
            return
        cb.log("🔊 Đang tách kênh âm nền 3 lớp (BandIt v2) phục vụ chế độ trộn đã chọn...")
        if info["duration"] > CHUNK_STREAM_THRESHOLD_SEC:
            _separate_long_video_chunked(
                video, info["duration"], sep_mode, settings.use_gpu,
                vocals_p, bg_p, music_p, sfx_p, cb, lambda _f: None,
            )
        else:
            from . import bandit_sep
            audio = media.load_audio(video, SR, 2)
            stems = bandit_sep.separate_3stems_array(audio, orig_sr=SR, log=cb.log, cancelled=cb.cancelled)
            media.save_wav(vocals_p, stems["speech"], SR)
            media.save_wav(music_p, stems["music"], SR)
            media.save_wav(sfx_p, stems["sfx"], SR)
            media.save_wav(bg_p, stems["music"] + stems["sfx"], SR)
    else:
        if vocals_p.exists() and bg_p.exists():
            return
        cb.log("🎵 Đang tách riêng giọng gốc & nhạc nền (Demucs) phục vụ chế độ trộn đã chọn...")
        if info["duration"] > CHUNK_STREAM_THRESHOLD_SEC:
            _separate_long_video_chunked(
                video, info["duration"], sep_mode, settings.use_gpu,
                vocals_p, bg_p, music_p, sfx_p, cb, lambda _f: None,
            )
        else:
            from .separate import separate
            audio = media.load_audio(video, SR, 2)
            vocals, bg = separate(audio, log=cb.log, use_gpu=settings.use_gpu, cancelled=cb.cancelled)
            media.save_wav(vocals_p, vocals, SR)
            media.save_wav(bg_p, bg, SR)


def _mix(dub, wd, info, settings, video, cb):
    dub = np.asarray(dub, dtype=np.float32)
    if dub.ndim == 2:
        dub = dub.mean(axis=0) if dub.shape[0] <= 4 else dub.mean(axis=1)
    elif dub.ndim > 2:
        dub = dub.reshape(-1)
    n = len(dub)
    vocals_p, bg_p = wd / "vocals.wav", wd / "background.wav"
    sfx_p = wd / "sfx.wav"
    sep_mode = getattr(settings, "separator_mode", "demucs") or "demucs"
    amode = _resolve_audio_mix_mode(settings)
    pmode = getattr(settings, "process_mode", "dub_audio")
    duck_vol = float(np.clip(getattr(settings, "original_vocals_volume", 0.22), 0.0, 0.90))
    dub_vol = float(np.clip(getattr(settings, "dub_volume", 1.10), 0.2, 3.0))

    # Normalize dubbed speech to an authoritative, clear studio loudness
    cur_dub_rms = _rms_active(dub)
    pad_1d = lambda a, L: np.pad(a, (0, max(0, L - len(a))))[:L]
    pad_2d = lambda a, L: np.pad(a, ((0, 0), (0, max(0, L - a.shape[1]))))[:, :L]

    if not info.get("has_audio", True) or amode == "dub_only":
        cb.log("🔇 Trộn âm thanh: Chỉ giữ giọng lồng tiếng mới (tắt 100% âm thanh gốc).")
        target_rms = 0.19
        gain = float(np.clip(target_rms / cur_dub_rms, 0.65, 2.6)) if cur_dub_rms > 0 else 1.0
        out = (dub[None, :] * gain * dub_vol).repeat(2, axis=0)
    elif amode == "voiceover_duck":
        # Broadcast TV / Movie Voice-Over: Keep BOTH original dialogue AND all original movie sounds
        # intact underneath, smoothly auto-ducked strictly quieter than the dubbed voice!
        eff_duck = duck_vol if duck_vol > 0.02 else 0.22
        cb.log(
            f"🎙 Trộn âm Thuyết minh (Auto-Ducking): Giữ cả thoại gốc & âm thanh phim gốc ở mức "
            f"{int(round(eff_duck * 100))}% khi có lời lồng (tự nâng nền tự nhiên ở đoạn nghỉ không lời)."
        )
        orig_full = media.load_audio(video, SR, 2)
        m = max(n, orig_full.shape[1])
        orig_full = pad_2d(orig_full, m)
        dub_p = pad_1d(dub, m)

        orig_rms = _rms_active(orig_full.mean(0))
        target_dub_rms = float(np.clip(max(orig_rms * 1.10, 0.185), 0.17, 0.25))
        gain = float(np.clip(target_dub_rms / cur_dub_rms, 0.70, 2.8)) if cur_dub_rms > 0 else 1.0
        dub_scaled = dub_p * gain * dub_vol

        # Tame brickwall-compressed source audio so `eff_duck` is genuinely quieter than `dub_scaled`
        active_dub_rms = _rms_active(dub_scaled) or target_dub_rms
        if orig_rms > active_dub_rms * 0.95 and orig_rms > 1e-4:
            orig_full = orig_full * (active_dub_rms * 0.95 / orig_rms)

        idle_lv = float(np.clip(max(eff_duck * 2.4, 0.72), eff_duck, 0.85))
        ducked_orig = _apply_broadcast_ducking(orig_full, dub_scaled, SR, duck_level=eff_duck, idle_level=idle_lv)
        out = ducked_orig + dub_scaled[None, :]
    elif pmode == "ocr_sub_dub" and not (bg_p.exists() and vocals_p.exists()):
        orig_full = media.load_audio(video, SR, 2)
        m = max(n, orig_full.shape[1])
        orig_full = pad_2d(orig_full, m)
        dub_p = pad_1d(dub, m)
        target_dub_rms = 0.19
        gain = float(np.clip(target_dub_rms / cur_dub_rms, 0.70, 2.6)) if cur_dub_rms > 0 else 1.0
        dub_scaled = dub_p * gain * dub_vol
        ducked_orig = _apply_broadcast_ducking(orig_full, dub_scaled, SR, duck_level=0.35, idle_level=0.75)
        out = ducked_orig + dub_scaled[None, :]
    else:
        # Separated stems mode: "clean_bgm" (0% orig vocals) OR "sep_blend" (100% BGM/SFX + soft orig vocals)
        _ensure_separated_stems_for_render(wd, video, info, settings, cb)
        if sep_mode == "bandit_sfx_only" and sfx_p.exists() and vocals_p.exists():
            cb.log("🔊 Chế độ chống bản quyền nhạc: giữ 100% tiếng động hiệu ứng (SFX), loại bỏ nhạc nền gốc.")
            bg = media.load_audio(sfx_p, SR, 2)
            vocals = media.load_audio(vocals_p, SR, 2)
        else:
            bg = media.load_audio(bg_p, SR, 2) if bg_p.exists() else np.zeros((2, n), np.float32)
            vocals = media.load_audio(vocals_p, SR, 2) if vocals_p.exists() else np.zeros((2, n), np.float32)

        m = max(n, bg.shape[1], vocals.shape[1])
        bg, vocals, dub_p = pad_2d(bg, m), pad_2d(vocals, m), pad_1d(dub, m)
        ref_rms = _rms_active(vocals.mean(0))
        target_dub_rms = float(np.clip(max(ref_rms * 1.08, 0.18), 0.165, 0.25))
        gain = float(np.clip(target_dub_rms / cur_dub_rms, 0.65, 2.8)) if cur_dub_rms > 0 else 1.0
        dub_scaled = dub_p * gain * dub_vol

        # Gently duck loud BGM slightly during dubbed lines (0.78x) so music never masks clear speech
        bg_rms = _rms_active(bg.mean(0))
        active_dub_rms = _rms_active(dub_scaled) or target_dub_rms
        if bg_rms > active_dub_rms * 0.55:
            bg_mixed = _apply_broadcast_ducking(bg, dub_scaled, SR, duck_level=0.72, idle_level=1.0)
        else:
            bg_mixed = bg

        if amode == "sep_blend":
            eff_v = duck_vol if duck_vol > 0.02 else 0.20
            if ref_rms > active_dub_rms and ref_rms > 1e-4:
                vocals = vocals * (active_dub_rms / ref_rms)
            cb.log(
                f"🎭 Trộn âm Tách kênh: Giữ nguyên Nhạc nền & Tiếng động + giữ Thoại gốc nhỏ bên dưới ({int(round(eff_v * 100))}%)."
            )
            out = bg_mixed + vocals * eff_v + dub_scaled[None, :]
        else:
            out = bg_mixed + dub_scaled[None, :]

    peak = float(np.abs(out).max()) if out.size else 0.0
    if peak > 0.98:
        out *= 0.98 / peak
    dur_n = int(info["duration"] * SR)
    if dur_n > 0:
        out = out[:, :dur_n]
    return out.astype(np.float32)


_CACHED_GPU_ENCODER: str | None = None
_CACHED_GPU_ENCODER_LABEL: str = ""
_AMF_PATH_CHECKED: bool = False


class _ReadyBytes:
    """Zero-lock immediate container matching Future.result() for unmodified passthrough frames."""
    __slots__ = ("data",)

    def __init__(self, data: bytes):
        self.data = data

    def result(self) -> bytes:
        return self.data


def _ensure_amd_amf_dll_path() -> None:
    """Locate `amfrt64.dll` inside Windows DriverStore if missing from System32 (fixes Windows Update AMD drivers!)."""
    global _AMF_PATH_CHECKED
    if _AMF_PATH_CHECKED or sys.platform != "win32":
        return
    _AMF_PATH_CHECKED = True
    try:
        sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
        if (sys32 / "amfrt64.dll").is_file():
            return
        repo = sys32 / "DriverStore" / "FileRepository"
        if not repo.is_dir():
            return
        best_dll: Path | None = None
        best_mtime = -1.0
        for d in repo.iterdir():
            low = d.name.lower()
            if not (low.startswith(("u0", "c0", "amd", "ati")) and d.is_dir()):
                continue
            cand = d / "amfrt64.dll"
            if not cand.is_file():
                for sub in d.iterdir():
                    if sub.is_dir() and (sub / "amfrt64.dll").is_file():
                        cand = sub / "amfrt64.dll"
                        break
            if cand.is_file():
                st = cand.stat()
                if st.st_size >= 150_000 and st.st_mtime > best_mtime:
                    best_mtime = st.st_mtime
                    best_dll = cand
        if best_dll is not None:
            folder = str(best_dll.parent)
            from . import register_dll_dir
            register_dll_dir(folder)
    except Exception:
        pass


def _probe_mf_hardware_mft(extra_args: list[str]) -> tuple[bool, str]:
    """Verify `h264_mf` binds to a genuine GPU Hardware MFT (AMD / NVIDIA / Intel) and NOT software CPU MFT."""
    try:
        p = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-v", "verbose",
                "-f", "lavfi", "-i", "color=s=640x360:d=0.2:r=25",
                "-c:v", "h264_mf", "-hw_encoding", "true", *extra_args,
                "-pix_fmt", "nv12", "-f", "null", "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=8,
            creationflags=CREATE_NO_WINDOW,
        )
        if p.returncode != 0:
            return False, ""
        err = p.stderr.decode("utf-8", errors="ignore")
        mft_name = ""
        for ln in err.splitlines():
            if "MFT name:" in ln or "MFT_FRIENDLY_NAME_Attribute=" in ln:
                q = re.findall(r"'([^']+)'", ln)
                if q:
                    mft_name = q[0].strip()
        low_err = err.lower()
        is_hw = (
            "ff_mf_sa_d3d11_aware=1" in low_err
            or "ven_1002" in low_err
            or "ven_10de" in low_err
            or "ven_8086" in low_err
            or any(k in mft_name.lower() for k in ("amd", "radeon", "nvidia", "intel", "quicksync", "hardware"))
        )
        # Reject Microsoft's built-in CPU software encoder ('H264 Encoder MFT')
        if mft_name.lower() == "h264 encoder mft" and "ff_mf_sa_d3d11_aware=1" not in low_err:
            return False, ""
        if not is_hw:
            return False, ""
        return True, (mft_name or "GPU Hardware MFT")
    except Exception:
        return False, ""


def _pick_encoder(use_gpu: bool, W: int = 1920, H: int = 1080) -> str:
    global _CACHED_GPU_ENCODER, _CACHED_GPU_ENCODER_LABEL
    if not use_gpu or W > 4096 or H > 4096:
        return "libx264"
    if _CACHED_GPU_ENCODER is not None:
        return _CACHED_GPU_ENCODER

    _ensure_amd_amf_dll_path()

    # 1. Probe native vendor ASIC encoders first (NVENC / AMD AMF VCN / Intel QSV)
    native_candidates = [
        ("h264_nvenc", "h264_nvenc (GPU NVIDIA NVENC)", ["-c:v", "h264_nvenc", "-pix_fmt", "yuv420p"]),
        (
            "h264_amf",
            "h264_amf (GPU AMD AMF VCN · High Quality)",
            [
                "-c:v", "h264_amf", "-usage", "transcoding", "-quality", "balanced",
                "-rc", "cqp", "-qp_i", "20", "-qp_p", "21", "-vbaq", "true", "-pix_fmt", "nv12",
            ],
        ),
        (
            "h264_amf_compat",
            "h264_amf (GPU AMD AMF VCN)",
            ["-c:v", "h264_amf", "-rc", "cqp", "-qp_i", "20", "-qp_p", "21", "-pix_fmt", "nv12"],
        ),
        ("h264_amf_basic", "h264_amf (GPU AMD AMF)", ["-c:v", "h264_amf", "-pix_fmt", "nv12"]),
        ("h264_qsv", "h264_qsv (GPU Intel QuickSync)", ["-c:v", "h264_qsv", "-pix_fmt", "nv12"]),
    ]
    for enc_name, enc_lbl, enc_test_args in native_candidates:
        try:
            media.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=640x360:d=0.2:r=25",
                *enc_test_args, "-f", "null", "-",
            ])
            _CACHED_GPU_ENCODER = enc_name
            _CACHED_GPU_ENCODER_LABEL = enc_lbl
            return enc_name
        except Exception:
            continue

    # 2. Probe Windows D3D11 MediaFoundation Hardware GPU MFTs (works on ALL AMD RX 500/5000/6000/7000,
    #    NVIDIA GTX/RTX & Intel GPUs even when FFmpeg 9.x SDK headers are newer than the installed driver!).
    #    IMPORTANT: Avoid NVIDIA-only `-rate_control u_vbr` which AMD's `AMDh264Enc` MFT rejects!
    mf_tiers = [
        ("h264_mf_hq", "High Profile", ["-profile:v", "100", "-rate_control", "pc_vbr", "-b:v", "5000k"]),
        ("h264_mf_q", "High Profile Quality", ["-profile:v", "100", "-rate_control", "quality", "-quality", "84"]),
        ("h264_mf_pcvbr", "Hardware VBR", ["-rate_control", "pc_vbr", "-b:v", "5000k"]),
        ("h264_mf", "Hardware Default", ["-b:v", "5000k"]),
    ]
    for enc_name, tier_tag, mf_extra in mf_tiers:
        ok_hw, mft_friendly = _probe_mf_hardware_mft(mf_extra)
        if ok_hw:
            _CACHED_GPU_ENCODER = enc_name
            _CACHED_GPU_ENCODER_LABEL = f"h264_mf (GPU {mft_friendly} · {tier_tag})"
            return enc_name

    _CACHED_GPU_ENCODER = "libx264"
    _CACHED_GPU_ENCODER_LABEL = "libx264 (CPU)"
    return "libx264"


def _encoder_display_label(encoder: str) -> str:
    if encoder == "libx264":
        return "libx264 (CPU)"
    if _CACHED_GPU_ENCODER == encoder and _CACHED_GPU_ENCODER_LABEL:
        return _CACHED_GPU_ENCODER_LABEL
    return encoder


def _enc_args(encoder: str, crf: int, W: int = 1920, H: int = 1080, fps: float = 30.0) -> list[str]:
    # Resolution-adaptive High-Efficiency Cinema VBR ceiling:
    # Prevents uncapped GPU VBR spikes from bloating 16-min 1080p videos to 1.1+ GB while Spatial-AQ preserves razor-sharp text & textures!
    px_ratio = max(0.35, (float(max(320, W)) * float(max(240, H))) / (1920.0 * 1080.0))
    fps_ratio = min(1.55, max(0.85, float(fps or 30.0) / 30.0))
    q_mult = 2.0 ** ((20.0 - float(crf)) / 6.0)
    smart_max_kbps = int(np.clip(6800.0 * px_ratio * fps_ratio * q_mult, 2400, 32000))
    smart_buf_kbps = smart_max_kbps * 2

    if encoder == "h264_nvenc":
        from .hw_profile import get_hw_profile
        nv_preset = "p4" if get_hw_profile().compute_major >= 7 else "p3"
        nv_cq = int(np.clip(int(crf) + 2, 17, 29))
        return [
            "-c:v", "h264_nvenc", "-preset", nv_preset, "-profile:v", "high",
            "-rc", "vbr", "-cq", str(nv_cq), "-b:v", "0",
            "-maxrate", f"{smart_max_kbps}k", "-bufsize", f"{smart_buf_kbps}k",
            "-spatial-aq", "1", "-aq-strength", "8",
            "-pix_fmt", "yuv420p",
        ]
    if encoder == "h264_amf":
        return [
            "-c:v", "h264_amf", "-usage", "transcoding", "-quality", "balanced",
            "-rc", "vbr_peak", "-qvbr_quality_level", str(int(np.clip(int(crf) + 2, 18, 29))),
            "-b:v", f"{int(smart_max_kbps * 0.72)}k", "-maxrate", f"{smart_max_kbps}k", "-bufsize", f"{smart_buf_kbps}k",
            "-vbaq", "true", "-pix_fmt", "nv12",
        ]
    if encoder == "h264_amf_compat":
        return ["-c:v", "h264_amf", "-rc", "cqp", "-qp_i", str(crf), "-qp_p", str(crf + 1), "-pix_fmt", "nv12"]
    if encoder == "h264_amf_basic":
        bpp_a = 0.165 * (2.0 ** ((20.0 - float(crf)) / 6.0))
        kbps_a = int(np.clip(W * H * min(float(fps or 30.0), 60.0) * bpp_a / 1000.0, 3200, 35000))
        return ["-c:v", "h264_amf", "-b:v", f"{kbps_a}k", "-pix_fmt", "nv12"]
    if encoder == "h264_qsv":
        return ["-c:v", "h264_qsv", "-preset", "faster", "-global_quality", str(crf + 1), "-pix_fmt", "nv12"]
    if encoder.startswith("h264_mf"):
        # High-clarity VBR bitrate curve for AMD VCN / NVIDIA / Intel D3D11 Hardware MFTs
        bpp = 0.165 * (2.0 ** ((20.0 - float(crf)) / 6.0))
        kbps = int(np.clip(W * H * min(float(fps or 30.0), 60.0) * bpp / 1000.0, 3200, 35000))
        if encoder == "h264_mf_hq":
            return ["-c:v", "h264_mf", "-hw_encoding", "true", "-profile:v", "100", "-rate_control", "pc_vbr", "-b:v", f"{kbps}k", "-pix_fmt", "nv12"]
        if encoder == "h264_mf_q":
            q_val = int(np.clip(round(100 - (float(crf) - 14.0) * 2.2), 62, 96))
            return ["-c:v", "h264_mf", "-hw_encoding", "true", "-profile:v", "100", "-rate_control", "quality", "-quality", str(q_val), "-pix_fmt", "nv12"]
        if encoder == "h264_mf_pcvbr":
            return ["-c:v", "h264_mf", "-hw_encoding", "true", "-rate_control", "pc_vbr", "-b:v", f"{kbps}k", "-pix_fmt", "nv12"]
        return ["-c:v", "h264_mf", "-hw_encoding", "true", "-b:v", f"{kbps}k", "-pix_fmt", "nv12"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p"]


def _build_fast_sub_delogo_filters(samples: list[dict], ocr_fps: float, W: int, H: int) -> list[str]:
    """Compile OCR subtitle blocks into <=18 spatially-quantized native FFmpeg C SIMD `delogo` timeline filters
    for zero-Python-pipe single-pass GPU encoding (`blur_style == 'delogo_fast'`)."""
    if not samples:
        return []
    px = max(14, int(0.022 * W))
    py = max(10, int(0.016 * H))
    step_t = 1.0 / max(1.0, float(ocr_fps))
    pad_t = max(0.18, 0.85 * step_t)
    qx, qy = max(16, W // 24), max(10, H // 36)

    buckets: dict[tuple[int, int, int, int], list[list[float]]] = {}
    for smp in samples:
        blks = smp.get("blocks") or []
        if not blks:
            continue
        t = float(smp["t"])
        t0, t1 = max(0.0, round(t - pad_t, 2)), round(t + pad_t, 2)
        # Union blocks on the same frame into 1 clean horizontal subtitle bar
        x1 = max(2, min(int(b["rect"][0]) for b in blks) - px)
        y1 = max(2, min(int(b["rect"][1]) for b in blks) - py)
        x2 = min(W - 3, max(int(b["rect"][2]) for b in blks) + px)
        y2 = min(H - 3, max(int(b["rect"][3]) for b in blks) + py)
        # Snap outward to coarse grid so near-identical boxes share a single filter node
        gx1 = max(2, (x1 // qx) * qx)
        gy1 = max(2, (y1 // qy) * qy)
        gx2 = min(W - 3, ((x2 + qx - 1) // qx) * qx)
        gy2 = min(H - 3, ((y2 + qy - 1) // qy) * qy)
        if gx2 - gx1 < 8 or gy2 - gy1 < 6:
            continue
        key = (gx1, gy1, gx2 - gx1, gy2 - gy1)
        ivs = buckets.setdefault(key, [])
        if ivs and t0 <= ivs[-1][1] + 0.12:
            ivs[-1][1] = max(ivs[-1][1], t1)
        else:
            ivs.append([t0, t1])

    # If >18 spatial buckets exist, merge all into up to 2 vertical band unions (1-line & 2-line)
    if len(buckets) > 18:
        merged_all: list[list[float]] = []
        ax1 = min(k[0] for k in buckets)
        ay1 = min(k[1] for k in buckets)
        ax2 = max(k[0] + k[2] for k in buckets)
        ay2 = max(k[1] + k[3] for k in buckets)
        all_ivs = sorted([iv for ivs in buckets.values() for iv in ivs], key=lambda z: z[0])
        for t0, t1 in all_ivs:
            if merged_all and t0 <= merged_all[-1][1] + 0.12:
                merged_all[-1][1] = max(merged_all[-1][1], t1)
            else:
                merged_all.append([t0, t1])
        buckets = {(ax1, ay1, ax2 - ax1, ay2 - ay1): merged_all}

    filters: list[str] = []
    for (dx, dy, dw, dh), ivs in buckets.items():
        if len(ivs) > 80:
            gap_tol = 3.5 if len(ivs) > 240 else 0.85
            compact: list[list[float]] = []
            for t0, t1 in ivs:
                if compact and t0 <= compact[-1][1] + gap_tol:
                    compact[-1][1] = max(compact[-1][1], t1)
                else:
                    compact.append([t0, t1])
            ivs = compact
        # FFmpeg libavutil/eval.c limits binary '+' expression AST depth (~100 -> ENOMEM);
        # splitting into <=40 intervals per delogo node guarantees zero parser overflow on full movies.
        for ci in range(0, len(ivs), 40):
            chunk_ivs = ivs[ci : ci + 40]
            expr = "+".join(f"between(t,{a:.2f},{b:.2f})" for a, b in chunk_ivs)
            filters.append(f"delogo=x={dx}:y={dy}:w={dw}:h={dh}:enable='{expr}'")
    return filters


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
            if not (s.get("translation") or "").strip() and (s.get("text") or "").strip():
                s["translation"] = str(s["text"]).strip()
            s["voice"] = resolve_voice_for_segment(s, settings)

        tts_eng = getattr(settings, "tts_engine", "omnivoice") or "omnivoice"
        want_vieneu = tts_eng == "vieneu_vi"
        want_voicevox = tts_eng == "voicevox"
        want_supertonic_ko = tts_eng == "supertonic_ko"
        want_gemini_live = tts_eng == "gemini_live"
        want_omni = tts_eng == "omnivoice"
        gem_keys_tts = ""
        if want_gemini_live:
            from . import auth
            gem_keys_tts = auth.get_account_gemini_key()
            if not gem_keys_tts:
                cb.log("ℹ Chưa cấu hình khóa Gemini API cho Giọng Gemini 4 Live ➜ Tự động chuyển sang Edge Neural TTS...")
                want_gemini_live = False

        if want_omni and not omnivoice_tts.is_omnivoice_available():
            cb.log(
                "⚠ Phiên bản cài đặt hiện tại chưa tích hợp gói thư viện OmniVoice AI — "
                "tự động chuyển sang Edge Neural TTS (vui lòng chạy file Setup v2.4.0 để dùng OmniVoice)."
            )
            want_omni = False

        if want_vieneu:
            from . import vieneu_tts
            dub, tinfo = vieneu_tts.synthesize_track_vieneu(
                segments,
                info["duration"],
                cache_dir=str(wd / "tts_vieneu"),
                preset_spec=getattr(settings, "vieneu_preset", "vn:auto_roles"),
                ref_audio_path=getattr(settings, "omnivoice_ref_audio", ""),
                diarization_mode=getattr(settings, "diarization_mode", "auto_multi"),
                max_speedup=settings.max_speedup,
                min_gap_ms=getattr(settings, "min_gap_ms", 240),
                speech_speed=float(getattr(settings, "speech_speed", 1.0)),
                pitch_hz=int(getattr(settings, "voice_pitch_hz", 0)),
                use_gpu=settings.use_gpu,
                log=cb.log,
                progress=p,
                cancelled=cb.cancelled,
            )
        elif want_voicevox or want_supertonic_ko:
            from . import native_jk_tts
            jk_mode = "voicevox" if want_voicevox else "supertonic_ko"
            jk_preset = (
                getattr(settings, "voicevox_preset", "vv:auto_roles")
                if want_voicevox
                else getattr(settings, "supertonic_ko_preset", "st2:auto_roles")
            )
            dub, tinfo = native_jk_tts.synthesize_native_jk_track(
                segments,
                info["duration"],
                cache_dir=str(wd / f"tts_{jk_mode}"),
                engine_mode=jk_mode,
                preset_spec=jk_preset,
                diarization_mode=getattr(settings, "diarization_mode", "auto_multi"),
                max_speedup=settings.max_speedup,
                min_gap_ms=getattr(settings, "min_gap_ms", 240),
                speech_speed=float(getattr(settings, "speech_speed", 1.0)),
                pitch_hz=int(getattr(settings, "voice_pitch_hz", 0)),
                use_gpu=settings.use_gpu,
                log=cb.log,
                progress=p,
                cancelled=cb.cancelled,
            )
        elif want_gemini_live:
            from . import gemini_hub
            dub, tinfo = gemini_hub.synthesize_track_gemini_live(
                segments,
                info["duration"],
                raw_api_keys=gem_keys_tts,
                cache_dir=str(wd / "tts_gemini"),
                voice_preset=getattr(settings, "gemini_voice_preset", "auto_roles"),
                max_speedup=settings.max_speedup,
                min_gap_ms=getattr(settings, "min_gap_ms", 240),
                speech_speed=float(getattr(settings, "speech_speed", 1.0)),
                pitch_hz=int(getattr(settings, "voice_pitch_hz", 0)),
                log=cb.log,
                progress=p,
                cancelled=cb.cancelled,
            )
        elif want_omni:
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
                pitch_hz=int(getattr(settings, "voice_pitch_hz", 0)),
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
                pitch_hz=int(getattr(settings, "voice_pitch_hz", 0)),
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

    # 4b. Static Logo & Moving Watermark Detection (Delogo / Telea / AI LaMa Patch)
    wm_eraser = None
    wm_enabled = bool(getattr(settings, "remove_watermarks", False)) or bool(getattr(settings, "wm_boxes", None))
    if wm_enabled:
        from . import watermark
        sub_roi = (
            float(getattr(settings, "sub_region_left", 0.02)),
            float(getattr(settings, "sub_region_top", 0.72)),
            float(getattr(settings, "sub_region_right", 0.98)),
            float(getattr(settings, "sub_region_bottom", 0.98)),
        )
        static_wm_boxes = [list(b) for b in (getattr(settings, "wm_boxes", None) or []) if len(b) == 4]
        if getattr(settings, "wm_auto_static", True) and not static_wm_boxes:
            static_wm_boxes = watermark.detect_static_corner_logos(video, sub_roi=sub_roi, log=cb.log)
        dyn_tracks = []
        if getattr(settings, "wm_auto_moving", False):
            dyn_tracks = watermark.detect_moving_watermarks(
                video, info, sub_roi=sub_roi, sample_fps=2.0, use_gpu=settings.use_gpu, log=cb.log, cancelled=cb.cancelled
            )
        if static_wm_boxes or dyn_tracks:
            wm_method = getattr(settings, "wm_method", "telea") or "telea"
            wm_eraser = watermark.WatermarkEraser(
                W, H,
                static_boxes=static_wm_boxes,
                dynamic_tracks=dyn_tracks,
                method=wm_method,
                use_gpu=settings.use_gpu,
                log=cb.log,
                cancelled=cb.cancelled,
            )
            cb.log(
                f"🚫 Xóa Logo & Watermark ({wm_eraser.method}): {len(static_wm_boxes)} vùng tĩnh"
                + (f" + {len(dyn_tracks)} đoạn động" if dyn_tracks else "")
            )

    # 5. Video Encode & Subtitle Burn (ROI Strip Patching + GPU hwaccel decode + GPU NVENC/AMF/QSV encode!)
    ts = time.time()
    p = cb.stage(STAGE_RENDER)
    reup_on = bool(getattr(settings, "reup_enabled", False))
    suffix = "sub" if mode == "ocr_sub_only" else "dub"
    if reup_on:
        suffix += "_reup"
    safe_vid_stem = media.sanitize_safe_stem(Path(video).stem, max_len=100)
    final_out = Path(output) if output else Path(video).with_name(f"{safe_vid_stem}_{settings.target_lang}_{suffix}.mp4")
    final_out = final_out.resolve()
    out = (wd / "_pre_reup_stage.vdpart") if reup_on else Path(media.make_atomic_mp4_stage(final_out))
    encoder = _pick_encoder(settings.use_gpu, W, H)
    enc_flags = _enc_args(encoder, settings.video_crf, W, H, info["fps"])
    hwaccel = prof.ffmpeg_hwaccel if settings.use_gpu else ""
    vf = [f"subtitles={ass_name}"] if settings.burn_new_subs else []
    use_blur = settings.blur_old_subs and any(s["blocks"] for s in samples)
    use_wm = bool(wm_eraser is not None and wm_eraser.has_work())
    # Fast native FFmpeg delogo shortcut for static corner boxes (works BOTH standalone AND combined with ROI Strip Patching!)
    delogo_filters: list[str] = []
    if (
        use_wm
        and not wm_eraser.dynamic_tracks
        and (wm_eraser.method == "delogo" or (getattr(settings, "blur_style", "") == "delogo_fast" and wm_eraser.method != "lama"))
    ):
        for (x1, y1, x2, y2) in wm_eraser.static_pix:
            dx = max(1, min(W - 4, x1))
            dy = max(1, min(H - 4, y1))
            dw = max(2, min(W - dx - 1, x2 - x1))
            dh = max(2, min(H - dy - 1, y2 - y1))
            delogo_filters.append(f"delogo=x={dx}:y={dy}:w={dw}:h={dh}")
        vf = delogo_filters + vf
        use_wm = False
    # Zero-pipe single-pass GPU shortcut when user chose 'delogo_fast' subtitle erasure!
    if use_blur and not use_wm and getattr(settings, "blur_style", "") == "delogo_fast":
        fast_sub_delogos = _build_fast_sub_delogo_filters(samples, settings.ocr_fps, W, H)
        if fast_sub_delogos:
            vf = fast_sub_delogos + vf
            use_blur = False
    enc_label = _encoder_display_label(encoder)
    dur_sec = max(0.1, float(info["duration"]))
    log_f = open(wd / "ffmpeg_render.log", "wb")
    try:
        if not use_blur and not use_wm:
            cb.log(f"⚡ Mã hóa video trực tiếp 1 luồng GPU bằng {enc_label}")
            cmd = ["ffmpeg", "-y", "-progress", "pipe:1", "-nostats"]
            if hwaccel:
                cmd += ["-hwaccel", hwaccel]
            cmd += ["-i", video]
            if audio_p is not None:
                cmd += ["-i", str(audio_p)]
            if vf:
                vf_joined = ",".join(vf)
                if len(vf_joined) > 1800:
                    vf_script_p = wd / "_vf_direct.txt"
                    vf_script_p.write_text(vf_joined, encoding="utf-8")
                    cmd += ["-/vf", "_vf_direct.txt"]
                else:
                    cmd += ["-vf", vf_joined]
            if audio_p is not None:
                cmd += ["-map", "0:v:0", "-map", "1:a:0"] + enc_flags + [
                    "-c:a", "aac", "-b:a", "192k", "-shortest", "-f", "mp4", "-movflags", "+faststart", str(out)
                ]
            elif info["has_audio"]:
                cmd += ["-map", "0:v:0", "-map", "0:a:0"] + enc_flags + [
                    "-c:a", "aac", "-b:a", "192k", "-f", "mp4", "-movflags", "+faststart", str(out)
                ]
            else:
                cmd += ["-map", "0:v:0", "-an"] + enc_flags + [
                    "-f", "mp4", "-movflags", "+faststart", str(out)
                ]

            proc_flags = media._worker_creationflags() if hasattr(media, "_worker_creationflags") else CREATE_NO_WINDOW
            proc = subprocess.Popen(
                cmd, cwd=str(wd), stderr=log_f, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", errors="ignore", creationflags=proc_flags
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
            blur = Blurrer(samples, settings.ocr_fps, W, H, settings.blur_style) if use_blur else None
            fps_str = info["fps_str"] or f"{info['fps']}"
            strip_bounds = blur.compute_strip_bounds() if (blur is not None and not use_wm) else None
            use_strip_patch = bool(not use_wm and strip_bounds and (strip_bounds[2] * strip_bounds[3]) <= 0.65 * (W * H))
            total = max(1, int(info["duration"] * info["fps"]))
            fps = info["fps"]
            n_workers = 1 if (use_wm and wm_eraser.method == "lama_ai") else max(1, int(prof.blur_workers))
            max_inflight = n_workers * 3

            if use_strip_patch:
                bx, by, bw, bh = strip_bounds
                saved_pct = max(1, int(round(100.0 * (1.0 - (bw * bh) / max(1, W * H)))))
                delogo_note = f" + {len(delogo_filters)} vùng Delogo" if delogo_filters else ""
                cb.log(
                    f"⚡ Xuất video Ghép Dải Vá Cục Bộ ({bw}x{bh} px{delogo_note} · giảm {saved_pct}% băng thông RAM · {n_workers} luồng) bằng {enc_label}"
                )
                post_filters = list(delogo_filters)
                if settings.burn_new_subs:
                    post_filters.append(f"subtitles={ass_name}")
                sub_tail = ("," + ",".join(post_filters)) if post_filters else ""
                fc = (
                    f"[0:v]fps={fps_str}[base];"
                    f"[base][1:v]overlay={bx}:{by}:shortest=1:format=auto{sub_tail}[vout]"
                )
                cmd = ["ffmpeg", "-y"]
                if hwaccel:
                    cmd += ["-hwaccel", hwaccel]
                cmd += [
                    "-i", video,
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{bw}x{bh}", "-r", fps_str, "-i", "-",
                ]
                if audio_p is not None:
                    cmd += ["-i", str(audio_p)]
                cmd += ["-filter_complex", fc]
                if audio_p is not None:
                    cmd += ["-map", "[vout]", "-map", "2:a:0"] + enc_flags + [
                        "-c:a", "aac", "-b:a", "192k", "-shortest", "-f", "mp4", "-movflags", "+faststart", str(out)
                    ]
                elif info["has_audio"]:
                    cmd += ["-map", "[vout]", "-map", "0:a:0"] + enc_flags + [
                        "-c:a", "aac", "-b:a", "192k", "-shortest", "-f", "mp4", "-movflags", "+faststart", str(out)
                    ]
                else:
                    cmd += ["-map", "[vout]", "-an"] + enc_flags + [
                        "-f", "mp4", "-movflags", "+faststart", str(out)
                    ]

                proc_flags = media._worker_creationflags() if hasattr(media, "_worker_creationflags") else CREATE_NO_WINDOW
                proc = subprocess.Popen(
                    cmd, cwd=str(wd), stdin=subprocess.PIPE, stderr=log_f,
                    stdout=subprocess.DEVNULL, creationflags=proc_flags,
                    bufsize=max(bw * bh * 3 * 4, 256 * 1024),
                )

                _tls_cv = threading.local()

                def _proc_strip(s_copy, t_s: float) -> bytes:
                    if not getattr(_tls_cv, "inited", False):
                        try:
                            import cv2 as _cv2
                            _cv2.setNumThreads(1)
                        except Exception:
                            pass
                        _tls_cv.inited = True
                    return blur.apply_strip(s_copy, t_s, bx, by).tobytes()

                try:
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        pending_q = deque()
                        written = 0
                        last_rects = None
                        last_sub_sample = None
                        last_fut = None
                        reused_frames = 0
                        for i, strip_frm in media.read_crop_frames(video, fps_str, W, H, bx, by, bw, bh, hwaccel=hwaccel):
                            t_sec = i / fps
                            rects_now = blur.rects_at(t_sec)
                            if not rects_now:
                                last_rects = None
                                last_sub_sample = None
                                last_fut = None
                                pending_q.append(_ReadyBytes(strip_frm.tobytes()))
                            else:
                                # Static-Strip Temporal Cache: if active subtitle boxes & strip pixels haven't moved
                                # (anime, slides, explainers, steady dialogue shots), reuse the exact Future in 0.02ms!
                                sub_s = strip_frm[::4, ::8]
                                can_reuse = False
                                if last_fut is not None and rects_now == last_rects and last_sub_sample is not None:
                                    diff = np.abs(sub_s.astype(np.int16) - last_sub_sample)
                                    if int(np.max(diff)) <= 5 and float(np.mean(diff)) <= 1.25:
                                        can_reuse = True
                                if can_reuse:
                                    pending_q.append(last_fut)
                                    reused_frames += 1
                                else:
                                    last_rects = rects_now
                                    last_sub_sample = sub_s.astype(np.int16, copy=True)
                                    last_fut = pool.submit(_proc_strip, strip_frm.copy(), t_sec)
                                    pending_q.append(last_fut)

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
                        if reused_frames >= 5:
                            cb.log(f"🛡 Bộ đệm Khung chữ tĩnh: tái sử dụng tức thì {reused_frames}/{max(1, written)} khung hình không đổi (giảm tải CPU)")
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
                        "-c:a", "aac", "-b:a", "192k", "-shortest", "-f", "mp4", "-movflags", "+faststart", str(out)
                    ]
                elif info["has_audio"]:
                    cmd += ["-map", "0:v:0", "-map", "1:a:0"] + enc_flags + [
                        "-c:a", "aac", "-b:a", "192k", "-shortest", "-f", "mp4", "-movflags", "+faststart", str(out)
                    ]
                else:
                    cmd += ["-map", "0:v:0", "-an"] + enc_flags + [
                        "-f", "mp4", "-movflags", "+faststart", str(out)
                    ]

                proc_flags = media._worker_creationflags() if hasattr(media, "_worker_creationflags") else CREATE_NO_WINDOW
                proc = subprocess.Popen(
                    cmd, cwd=str(wd), stdin=subprocess.PIPE, stderr=log_f,
                    stdout=subprocess.DEVNULL, creationflags=proc_flags,
                    bufsize=W * H * 3 * 2,
                )

                _tls_cv_full = threading.local()

                def _process_frame_bytes(frm_copy, t_sec: float) -> bytes:
                    if not getattr(_tls_cv_full, "inited", False):
                        try:
                            import cv2 as _cv2
                            _cv2.setNumThreads(1)
                        except Exception:
                            pass
                        _tls_cv_full.inited = True
                    f_out = blur.apply(frm_copy, t_sec) if blur is not None else frm_copy
                    if use_wm and wm_eraser is not None:
                        f_out = wm_eraser.apply(f_out, t_sec)
                    return f_out.tobytes()

                try:
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        pending_q = deque()
                        written = 0
                        for i, frame in media.read_frames(video, fps_str, W, H, hwaccel=hwaccel):
                            t_sec = i / fps
                            need_blur_now = bool(blur is not None and blur.rects_at(t_sec))
                            if not need_blur_now and not use_wm:
                                pending_q.append(_ReadyBytes(frame.tobytes()))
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
        out.unlink(missing_ok=True)
        tail = (wd / "ffmpeg_render.log").read_text("utf-8", "ignore")[-2000:]
        raise RuntimeError("FFmpeg lỗi khi xuất video:\n" + tail)

    # Optional Re-up Framing + Logo Watermark pass (or commit direct .vdpart atomically!)
    if reup_on:
        from . import reup
        cb.log(f"🖼 Đang đóng khung Video Re-up ({settings.reup_aspect}, {settings.reup_layout})...")
        final_out = Path(reup.render_standalone_reup(
            video_path=str(out),
            out_path=str(final_out),
            aspect_code=getattr(settings, "reup_aspect", "9:16"),
            layout_code=getattr(settings, "reup_layout", "blur_pad"),
            logo_path=getattr(settings, "reup_logo_path", ""),
            logo_pos=getattr(settings, "reup_logo_pos", "top_right"),
            logo_scale_pct=int(getattr(settings, "reup_logo_scale", 14)),
            use_gpu=settings.use_gpu,
            log=cb.log,
        ))
        reup.record_reup_done(video, str(final_out))
        try:
            out.unlink(missing_ok=True)
        except Exception:
            pass
        out = final_out
    else:
        out = Path(media.commit_atomic_mp4_stage(out, final_out))

    # Optional Dual-Audio Track (Keep Original Audio as Track 2)
    if getattr(settings, "keep_orig_audio_track", False) and info.get("has_audio") and need_tts:
        dual_tmp = Path(media.make_atomic_mp4_stage(out))
        try:
            media.run([
                "ffmpeg", "-y", "-v", "error", "-i", str(out), "-i", video,
                "-map", "0:v:0", "-map", "0:a:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a:0", "copy", "-c:a:1", "aac", "-b:a:1", "160k",
                "-metadata:s:a:0", f"title=Dubbed ({settings.target_lang})",
                "-metadata:s:a:1", "title=Original Audio",
                "-f", "mp4", "-movflags", "+faststart", str(dual_tmp)
            ])
            if dual_tmp.is_file() and dual_tmp.stat().st_size > 1024:
                out = Path(media.commit_atomic_mp4_stage(dual_tmp, out))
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

    # Register output in unified Library & Per-Account Multi-Action Channel Tracker
    try:
        from . import channel_tracker, social_hub
        temp_root = os.path.normcase(tempfile.gettempdir())
        if not os.path.normcase(str(video)).startswith(temp_root):
            channel_tracker.record_action_for_source(str(video), "dubbed", output_path=str(out))
            if reup_on:
                channel_tracker.record_action_for_source(str(video), "clipped", output_path=str(out))
        social_hub.register_library_item(
            file_path=str(out),
            title=out.stem,
            source_url=video,
            kind="reup" if reup_on else "dubbed",
        )
    except Exception:
        pass

    # Automatically purge heavy intermediate WAV stems (`audio.wav`, `vocals.wav`, `no_vocals.wav`) from cache once MP4 is finalized
    try:
        from . import storage_optimizer
        storage_optimizer.prune_completed_dub_stems(wd)
    except Exception:
        pass

    stage_times.append(f"Xuất video {time.time() - ts:.1f}s")
    p(1.0)
    cb.log(f"⏱ Thống kê tốc độ: {' · '.join(stage_times)}")
    cb.log(f"✔ Hoàn tất xuất video sau {time.time() - t0:.0f}s: {out}")
    return str(out)
