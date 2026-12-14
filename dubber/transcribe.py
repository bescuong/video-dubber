"""Speech recognition:
- NVIDIA CUDA GPUs: `faster-whisper` (CTranslate2 CUDA int8 / int8_float16 + BatchedInferencePipeline).
- AMD Radeon (RX 500/5000/6000/7000) & Intel Arc GPUs: Native Direct3D 11 Compute Shader Whisper (`Const-me/Whisper`).
- CPU Fallback: `faster-whisper` multi-core int8.
"""
import gc
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SENT_END_PUNCT = tuple(".?!。？！…")
CLAUSE_PUNCT = tuple(";；,，、:：—-")


def _add_cuda_dlls():
    """Let CTranslate2 find cuBLAS/cuDNN DLLs shipped with the PyTorch wheel."""
    if sys.platform != "win32":
        return
    try:
        import torch
        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(lib):
            os.add_dll_directory(lib)
            os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def _split_words(words, max_len=4.5):
    """Split a long whisper segment at natural sentence/clause punctuation or breath pauses (~2.0..4.5s)."""
    if not words:
        return []

    pieces = []
    cur = []
    for idx, w in enumerate(words):
        cur.append(w)
        dur = cur[-1].end - cur[0].start
        txt = w.word.strip()

        # Check gap to next word
        gap_after = (words[idx + 1].start - w.end) if (idx + 1 < len(words)) else 9.9

        # 1. Clean sentence-ending punctuation
        if dur >= 1.2 and txt.endswith(SENT_END_PUNCT):
            pieces.append(cur)
            cur = []
            continue

        # 2. Clause punctuation or clear natural breath pause (> 0.26s)
        if dur >= 2.2 and (txt.endswith(CLAUSE_PUNCT) or gap_after >= 0.26):
            pieces.append(cur)
            cur = []
            continue

        # 3. Hard length limit: backtrack up to 5 words to split at the widest pause
        if dur >= max_len and len(cur) >= 4:
            best_k = len(cur) - 1
            best_gap = -1.0
            lookback = max(2, len(cur) - 6)
            for k in range(lookback, len(cur)):
                prev_txt = cur[k - 1].word.strip()
                g = cur[k].start - cur[k - 1].end
                bonus = 0.25 if prev_txt.endswith(SENT_END_PUNCT + CLAUSE_PUNCT) else 0.0
                if g + bonus > best_gap:
                    best_gap = g + bonus
                    best_k = k
            pieces.append(cur[:best_k])
            cur = cur[best_k:]

    if cur:
        if pieces and (cur[-1].end - cur[0].start) < 0.85:
            pieces[-1].extend(cur)
        else:
            pieces.append(cur)

    out = []
    for p in pieces:
        text = "".join(x.word for x in p).strip()
        if text:
            out.append({
                "start": float(p[0].start),
                "end": float(p[-1].end),
                "text": text,
                "words": [{"s": round(float(x.start), 2), "e": round(float(x.end), 2), "w": x.word} for x in p],
            })
    return out


def _clean_and_merge_fragments(segs: list[dict], max_merged_dur: float = 7.5) -> list[dict]:
    """Merge ultra-short non-punctuated fragments and enforce clean non-overlapping boundaries."""
    if not segs:
        return []

    cleaned = []
    for s in segs:
        txt = s["text"].strip()
        if not txt:
            continue
        st = max(0.0, float(s["start"]))
        en = max(st + 0.15, float(s["end"]))
        if cleaned:
            prev = cleaned[-1]
            # Fix slight timestamp overlap from ASR
            if st < prev["end"]:
                mid = 0.5 * (prev["end"] + st)
                prev["end"] = max(prev["start"] + 0.12, mid - 0.02)
                st = mid + 0.02
                en = max(st + 0.15, en)

            gap = st - prev["end"]
            prev_dur = prev["end"] - prev["start"]
            cur_dur = en - st
            prev_ends_sent = prev["text"].endswith(SENT_END_PUNCT)

            # Merge tiny dangling fragment (< 0.55s) into neighbour if close (< 0.20s)
            if (not prev_ends_sent and gap < 0.20 and
                    (prev_dur < 0.55 or cur_dur < 0.50) and
                    (en - prev["start"]) <= max_merged_dur):
                sep = "" if prev["text"][-1:] in " \u3000" else " "
                prev["text"] = (prev["text"] + sep + txt).strip()
                prev["end"] = en
                if s.get("words"):
                    prev.setdefault("words", []).extend(s["words"])
                continue

        item = {"start": round(st, 3), "end": round(en, 3), "text": txt}
        if s.get("words"):
            item["words"] = s["words"]
        cleaned.append(item)

    return cleaned


def _parse_srt_time(ts: str) -> float:
    m = re.match(r"^\s*(\d+):(\d+):(\d+)[,.](\d+)\s*$", ts.strip())
    if not m:
        return 0.0
    h, mi, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4).ljust(3, "0")[:3])
    return h * 3600.0 + mi * 60.0 + s + ms / 1000.0


def _synthesize_word_timings(text: str, start: float, end: float) -> list[dict]:
    """Build proportional word/character timings for Karaoke & multi-speaker turn alignment."""
    txt = (text or "").strip()
    if not txt or end <= start:
        return []
    # For CJK without spaces, split into short 1-2 char tokens; otherwise whitespace tokens
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", txt) and " " not in txt:
        tokens = [txt[i:i + 2] for i in range(0, len(txt), 2)]
    else:
        tokens = [t for t in txt.split() if t]
    if not tokens:
        return []
    weights = [max(1, len(t)) for t in tokens]
    tot_w = float(sum(weights))
    dur = max(0.05, end - start)
    cur = start
    words = []
    for tok, w in zip(tokens, weights):
        nxt = cur + dur * (w / tot_w)
        w_str = tok if (not words or re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", tok)) else (" " + tok)
        words.append({"s": round(cur, 2), "e": round(nxt, 2), "w": w_str})
        cur = nxt
    return words


def _split_long_srt_segment(seg: dict, max_dur: float = 4.8) -> list[dict]:
    st, en, txt = float(seg["start"]), float(seg["end"]), str(seg["text"]).strip()
    dur = en - st
    if dur <= max_dur or len(txt) < 18:
        seg["words"] = _synthesize_word_timings(txt, st, en)
        return [seg]

    parts = [p.strip() for p in re.split(r"(?<=[.?!。？！…;；,，])\s*", txt) if p.strip()]
    if len(parts) <= 1:
        seg["words"] = _synthesize_word_timings(txt, st, en)
        return [seg]

    # Group tiny clauses into ~2.0..4.6s chunks proportionally by character count
    tot_chars = max(1, sum(len(p) for p in parts))
    out = []
    cur_parts: list[str] = []
    cur_chars = 0
    t_cursor = st
    for idx, p in enumerate(parts):
        cur_parts.append(p)
        cur_chars += len(p)
        est_d = dur * (cur_chars / float(tot_chars))
        is_last = (idx == len(parts) - 1)
        if est_d >= 2.1 or is_last:
            joiner = "" if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", p) else " "
            merged_txt = joiner.join(cur_parts).strip()
            t_end = en if is_last else min(en - 0.05, t_cursor + est_d)
            if t_end > t_cursor + 0.08 and merged_txt:
                out.append({
                    "start": round(t_cursor, 3),
                    "end": round(t_end, 3),
                    "text": merged_txt,
                    "words": _synthesize_word_timings(merged_txt, t_cursor, t_end),
                })
                t_cursor = t_end
            cur_parts = []
            cur_chars = 0
    return out or [seg]


def _detect_lang_fast_probe(wav16k_path: str, cpu_threads: int = 4, log=print) -> str:
    """Fast (~0.3s) language probe on the first active 25s vocal window when user selects 'auto' on Direct3D11."""
    import soundfile as sf
    import numpy as np
    from faster_whisper import WhisperModel

    data, sr = sf.read(str(wav16k_path), dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = data.mean(axis=1)
    win = int(25 * sr)
    # Find first 5s block with non-trivial vocal energy so silent music intros don't fool detection
    best_off = 0
    step = int(5 * sr)
    for off in range(0, max(1, min(len(data) - step, int(90 * sr))), step):
        rms = float(np.sqrt(np.mean(np.square(data[off:off + step])) + 1e-12))
        if rms > 0.010:
            best_off = off
            break
    clip = data[best_off:best_off + win]
    if len(clip) < int(0.5 * sr):
        clip = data[:win]

    try:
        m = WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=max(2, min(6, cpu_threads)), local_files_only=True)
    except Exception:
        m = WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=max(2, min(6, cpu_threads)), local_files_only=False)
    _, info = m.transcribe(clip, beam_size=1, vad_filter=True, without_timestamps=True)
    lang = (info.language or "en").split("-")[0]
    log(f"Ngôn ngữ nguồn tự nhận diện: {lang} (độ tin cậy {info.language_probability:.2f})")
    del m
    gc.collect()
    return lang


def _transcribe_d3d11_gpu(
    wav16k_path: str,
    model_name: str,
    language: str | None,
    prof,
    log=print,
    progress=None,
    duration: float | None = None,
):
    """Run Whisper directly on AMD Radeon / Intel Arc / Direct3D 11 GPU via `Const-me/Whisper` HLSL Compute Shaders."""
    from . import gpu_accel

    exe = gpu_accel.ensure_d3d11_whisper_cli(log=log)
    adapter = gpu_accel.pick_d3d11_gpu_adapter(exe, preferred_hint=prof.gpu_name)
    if not adapter:
        raise RuntimeError("Không tìm thấy card đồ họa Direct3D 11 khả dụng.")

    ggml_path = gpu_accel.ensure_whisper_ggml_model(model_name, log=log)
    det_lang = language if language else _detect_lang_fast_probe(wav16k_path, cpu_threads=prof.cpu_threads, log=log)

    # Copy/hardlink audio & model to pure ASCII temp filenames so Win32 char** argv works with Vietnamese/CJK folders
    tmp_dir = Path(tempfile.mkdtemp(prefix="vd_d3d11_"))
    try:
        ascii_wav = tmp_dir / "input_16k.wav"
        try:
            os.link(str(wav16k_path), str(ascii_wav))
        except Exception:
            shutil.copy2(str(wav16k_path), str(ascii_wav))

        ascii_mdl = ggml_path
        try:
            str(ggml_path).encode("ascii")
        except UnicodeEncodeError:
            ascii_mdl = tmp_dir / ggml_path.name
            try:
                os.link(str(ggml_path), str(ascii_mdl))
            except Exception:
                shutil.copy2(str(ggml_path), str(ascii_mdl))

        log(f"⚡ Whisper '{model_name}' đang chạy trực tiếp trên GPU Direct3D 11 ({adapter}, ngôn ngữ '{det_lang}')...")
        cmd = [
            str(exe),
            "-gpu", adapter,
            "-m", str(ascii_mdl),
            "-l", det_lang,
            "-ml", "72",
            "-osrt",
            "-nc",
            "-f", str(ascii_wav),
        ]
        kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            **kw,
        )
        assert proc.stdout is not None
        ts_re = re.compile(r"-->\s*(\d+:\d+:\d+[.,]\d+)")
        for ln in proc.stdout:
            if progress and duration and duration > 0:
                m = ts_re.search(ln)
                if m:
                    t_end = _parse_srt_time(m.group(1))
                    progress(min(0.98, t_end / float(duration)))
        err_txt = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()

        srt_file = None
        for cand in (tmp_dir / "input_16k.srt", tmp_dir / "input_16k.wav.srt"):
            if cand.is_file():
                srt_file = cand
                break
        if rc != 0 or srt_file is None:
            raise RuntimeError(f"Direct3D11 Whisper mã lỗi {rc}: {err_txt[-240:].strip()}")

        srt_raw = srt_file.read_text(encoding="utf-8-sig", errors="replace")
        raw_segs: list[dict] = []
        for block in re.split(r"\r?\n\r?\n+", srt_raw.strip()):
            lines = [x.strip() for x in block.splitlines() if x.strip()]
            if len(lines) < 2:
                continue
            time_ln = lines[1] if "-->" in lines[1] else (lines[0] if "-->" in lines[0] else "")
            if not time_ln:
                continue
            txt_start_idx = 2 if time_ln == lines[1] else 1
            txt = " ".join(lines[txt_start_idx:]).strip()
            if not txt:
                continue
            t_parts = time_ln.split("-->")
            if len(t_parts) != 2:
                continue
            st_s = _parse_srt_time(t_parts[0])
            en_s = max(st_s + 0.15, _parse_srt_time(t_parts[1]))
            raw_segs.extend(_split_long_srt_segment({"start": st_s, "end": en_s, "text": txt}))

        if progress:
            progress(1.0)
        out = _clean_and_merge_fragments(raw_segs, max_merged_dur=4.8)
        return out, det_lang
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def transcribe(wav16k_path, model_name="medium", language=None, use_gpu=True, log=print,
               progress=None, duration=None, force_d3d11: bool = False):
    if language and "-" in language:
        language = language.split("-")[0]

    # Cloud Zero-CPU / Zero-VRAM path via `Gemini Transcribe 1` (300 RPD / 30 RPM) + Flash Lite fallback!
    if model_name == "gemini-transcribe":
        try:
            from . import auth, gemini_hub
            acc_key = auth.get_account_gemini_key()
            if acc_key:
                cloud_segs, det_lang = gemini_hub.transcribe_with_gemini_cloud(
                    wav16k_path,
                    language=language,
                    raw_api_keys=acc_key,
                    log=log,
                    progress=progress,
                    total_duration=duration,
                )
                if cloud_segs:
                    return _clean_and_merge_fragments(cloud_segs, max_merged_dur=5.0), det_lang
            else:
                log("ℹ Chưa nhập khóa Gemini API cho Gemini Transcribe ➜ Tự động chuyển sang Whisper 'medium' trên máy...")
        except InterruptedError:
            raise
        except Exception as gt_err:
            log(f"ℹ Gemini Transcribe AI gặp sự cố ({gt_err}) ➜ Tự động chuyển sang Whisper 'medium' trên máy...")
        model_name = "medium"

    _add_cuda_dlls()
    from faster_whisper import WhisperModel
    from .hw_profile import get_hw_profile, query_live_vram_gb

    prof = get_hw_profile()

    # Native Direct3D 11 GPU path for AMD Radeon (e.g. RX 5600 XT) & Intel Arc GPUs on Windows!
    if use_gpu and sys.platform == "win32" and (force_d3d11 or (not prof.cuda_available and prof.vendor in ("amd", "intel"))):
        try:
            return _transcribe_d3d11_gpu(
                str(wav16k_path),
                model_name=model_name,
                language=language,
                prof=prof,
                log=log,
                progress=progress,
                duration=duration,
            )
        except InterruptedError:
            raise
        except Exception as d3d_err:
            log(f"ℹ Không khởi chạy được Whisper Direct3D 11 GPU ({d3d_err}) ➜ Chuyển sang faster-whisper CPU...")

    def _load_whisper_model(dev: str, ctype: str, threads: int = 0):
        # Try 0ms offline cache hit first; only touch network if model isn't cached yet!
        kw = {"device": dev, "compute_type": ctype}
        if threads > 0:
            kw["cpu_threads"] = threads
        try:
            return WhisperModel(model_name, local_files_only=True, **kw)
        except Exception:
            return WhisperModel(model_name, local_files_only=False, **kw)

    model = None
    on_cuda = False
    if use_gpu:
        if prof.driver_outdated and prof.driver_warning:
            log(prof.driver_warning)
        elif prof.cuda_available:
            tried = []
            for ctype in (prof.whisper_compute, "int8"):
                if ctype in tried:
                    continue
                tried.append(ctype)
                try:
                    model = _load_whisper_model("cuda", ctype)
                    on_cuda = True
                    log(f"Whisper '{model_name}' chạy trên GPU CUDA ({prof.gpu_name}, {ctype})")
                    break
                except Exception as e:
                    if ctype == "int8":
                        log(f"Không chạy được Whisper trên GPU ({e}); chuyển sang CPU")
    if model is None:
        model = _load_whisper_model("cpu", "int8", threads=prof.cpu_threads)
        log(f"Whisper '{model_name}' chạy trên CPU ({prof.cpu_threads} luồng, int8)")

    def _run_sequential():
        return model.transcribe(
            str(wav16k_path),
            language=language,
            vad_filter=True,
            beam_size=prof.whisper_beam,
            word_timestamps=True,
            condition_on_previous_text=False,
            vad_parameters={"min_silence_duration_ms": 350, "speech_pad_ms": 180},
        )

    free_gb, _ = query_live_vram_gb() if on_cuda else (0.0, 0.0)
    use_batched = bool(on_cuda and prof.compute_major >= 7 and free_gb >= 4.2 and (duration or 0) >= 35.0)
    raw_out = []
    info = None

    if use_batched:
        try:
            from faster_whisper import BatchedInferencePipeline
            w_batch = 8 if free_gb >= 7.5 else 4
            log(f"⚡ Kích hoạt giải mã Whisper song song theo lô (batch={w_batch}, VRAM trống {free_gb:.1f} GB)...")
            batched_pipe = BatchedInferencePipeline(model=model)
            segments_iter, info = batched_pipe.transcribe(
                str(wav16k_path),
                language=language,
                vad_filter=True,
                beam_size=prof.whisper_beam,
                word_timestamps=True,
                batch_size=w_batch,
                vad_parameters={"min_silence_duration_ms": 350, "speech_pad_ms": 180},
            )
            for seg in segments_iter:
                if seg.words and (seg.end - seg.start > 4.2):
                    raw_out.extend(_split_words(seg.words, max_len=4.5))
                else:
                    t = seg.text.strip()
                    if t:
                        w_list = [{"s": round(float(w.start), 2), "e": round(float(w.end), 2), "w": w.word} for w in (seg.words or [])]
                        raw_out.append({"start": float(seg.start), "end": float(seg.end), "text": t, "words": w_list})
                if progress and duration:
                    progress(min(1.0, seg.end / duration))
            del batched_pipe
        except Exception as be:
            log(f"  ℹ Hộp số Whisper: chuyển về luồng tuần tự an toàn ({be.__class__.__name__})...")
            raw_out = []
            info = None

    if info is None:
        segments_iter, info = _run_sequential()
        for seg in segments_iter:
            if seg.words and (seg.end - seg.start > 4.2):
                raw_out.extend(_split_words(seg.words, max_len=4.5))
            else:
                t = seg.text.strip()
                if t:
                    w_list = [{"s": round(float(w.start), 2), "e": round(float(w.end), 2), "w": w.word} for w in (seg.words or [])]
                    raw_out.append({"start": float(seg.start), "end": float(seg.end), "text": t, "words": w_list})
            if progress and duration:
                progress(min(1.0, seg.end / duration))

    log(f"Ngôn ngữ nguồn: {info.language} (độ tin cậy {info.language_probability:.2f})")
    del model
    gc.collect()
    try:
        import torch
        if on_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    out = _clean_and_merge_fragments(raw_out, max_merged_dur=4.8)
    return out, info.language
