"""Speech recognition with faster-whisper (runs locally) with natural pause-aware segmentation."""
import gc
import os
import sys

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


def transcribe(wav16k_path, model_name="medium", language=None, use_gpu=True, log=print,
               progress=None, duration=None):
    _add_cuda_dlls()
    from faster_whisper import WhisperModel
    from .hw_profile import get_hw_profile, query_live_vram_gb

    prof = get_hw_profile()
    if language and "-" in language:
        language = language.split("-")[0]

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
        else:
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
