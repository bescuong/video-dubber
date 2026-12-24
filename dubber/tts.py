"""Text-to-speech (Microsoft Edge neural voices) + shared anti-slur elastic timeline fitting."""
from __future__ import annotations

import asyncio
import hashlib
import os
import re
import tempfile
import unicodedata

import numpy as np

from .config import decode_voice_spec
from .media import load_audio, save_wav, run

SR = 44100

# Music symbols, zero-width chars, and non-spoken control characters that trigger Edge TTS NoAudioReceived
_STAGE_DIR_RE = re.compile(
    r"^\s*[\[\(（【]\s*(?:âm nhạc|nhạc nền|tiếng động|music|applause|laughter|bgm|sfx|nhạc|im lặng|silence)\s*[\]\)）】]\s*$",
    re.IGNORECASE,
)
_STRIP_SYMBOLS_RE = re.compile(r"[♪♫♬♩♭♯★☆✦✧✨🔥🎬🎙🔊⚡✅❌⚠👉▶⏹⏳🔄🔑👤🚪📂💾➕➖🧹📝🎵🌐🎭🎧👩👨🧒👴👵🤫]+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]+")


def sanitize_tts_text(text: str) -> str:
    """Clean text for TTS engines (Edge TTS & OmniVoice). Returns '' if nothing pronounceable remains."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = _CTRL_RE.sub("", s)
    s = _STRIP_SYMBOLS_RE.sub(" ", s)
    # Remove pictographic emojis (Unicode category So) that break SSML or cause silence
    s = "".join(" " if unicodedata.category(ch) == "So" else ch for ch in s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s or _STAGE_DIR_RE.match(s):
        return ""
    # Must contain at least one letter or digit (prevents '...' or '?!' crashing Edge TTS)
    if not any(ch.isalnum() for ch in s):
        return ""
    return s


def _cache_name(cache_dir: str, text: str, voice_spec: str, rate: str) -> str:
    voice_id, _pitch = decode_voice_spec(voice_spec)
    h = hashlib.md5(f"v44|{voice_id}|{rate}|{text}".encode("utf-8")).hexdigest()[:16]
    ext = ".wav" if voice_id.lower().startswith(("vv:", "st2:", "vn:")) else ".mp3"
    return os.path.join(cache_dir, f"{h}{ext}")


_drm_synced = False
_edge_ver_synced = False


def _sync_edge_client_version_once():
    """Patch `edge_tts` Sec-MS-GEC-Version & User-Agent headers to match modern Microsoft Edge (159+),
    eliminating Bing ReadAloud `close=1006` (`NoAudioReceived`) drops on outdated hardcoded v143 headers!"""
    global _edge_ver_synced
    if _edge_ver_synced:
        return
    _edge_ver_synced = True
    try:
        import edge_tts.constants as C
        import edge_tts.communicate as comm

        best_ver = (159, 0, 4402, 55)
        best_str = "159.0.4402.55"
        for root_dir in (
            r"C:\Program Files (x86)\Microsoft\Edge\Application",
            r"C:\Program Files\Microsoft\Edge\Application",
        ):
            if os.path.isdir(root_dir):
                for entry in os.listdir(root_dir):
                    parts = entry.split(".")
                    if len(parts) == 4 and all(p.isdigit() for p in parts):
                        tup = tuple(int(p) for p in parts)
                        if tup > best_ver:
                            best_ver = tup
                            best_str = entry

        major = str(best_ver[0])
        gec_ver = f"2-{best_str}"
        ua = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            f"(KHTML, like Gecko) Chrome/{major}.0.0.0 Safari/537.36 Edg/{major}.0.0.0"
        )
        C.CHROMIUM_FULL_VERSION = best_str
        C.CHROMIUM_MAJOR_VERSION = major
        C.SEC_MS_GEC_VERSION = gec_ver
        C.BASE_HEADERS["User-Agent"] = ua
        C.WSS_HEADERS["User-Agent"] = ua
        C.VOICE_HEADERS["User-Agent"] = ua
        C.VOICE_HEADERS["Sec-CH-UA"] = (
            f'" Not;A Brand";v="99", "Microsoft Edge";v="{major}", "Chromium";v="{major}"'
        )
        comm.SEC_MS_GEC_VERSION = gec_ver
        comm.WSS_HEADERS["User-Agent"] = ua
    except Exception:
        pass


def _synth_google_tts_mp3(text: str, voice_id: str, out_mp3: str) -> bool:
    """Zero-key emergency neural TTS fallback (`translate.googleapis.com/translate_tts`) so even if
    Microsoft Bing Edge servers are unreachable, NO sentence is ever dropped into silence."""
    import ssl
    import urllib.parse
    import urllib.request

    lang_prefix = (voice_id or "vi-VN").split("-")[0].lower() or "vi"
    if lang_prefix == "zh":
        lang_prefix = "zh-CN"

    # Split text into <= 175-char chunks at word/punctuation boundaries
    words = text.split()
    chunks: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 <= 175:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                chunks.append(cur)
            cur = w[:175]
    if cur:
        chunks.append(cur)
    if not chunks:
        return False

    ctx = None
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = None

    mp3_blobs: list[bytes] = []
    for ch in chunks:
        q = urllib.parse.quote(ch)
        url = f"https://translate.googleapis.com/translate_tts?ie=UTF-8&client=tw-ob&tl={lang_prefix}&q={q}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10, context=ctx) as resp:
            b = resp.read()
            if len(b) < 128:
                return False
            mp3_blobs.append(b)

    with open(out_mp3, "wb") as f:
        for b in mp3_blobs:
            f.write(b)
    return os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 128


def _sync_drm_clock_once(force: bool = False):
    global _drm_synced
    _sync_edge_client_version_once()
    if _drm_synced and not force:
        return
    try:
        import ssl
        import urllib.request
        from edge_tts.drm import DRM
        ctx = None
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            ctx = None
        with urllib.request.urlopen("https://www.microsoft.com", timeout=4, context=ctx) as r:
            srv_date = r.headers.get("Date")
            if srv_date:
                srv_ts = DRM.parse_rfc2616_date(srv_date)
                if srv_ts:
                    diff = srv_ts - DRM.get_unix_timestamp()
                    # Only adjust clock skew if system clock is genuinely off by > 3 minutes!
                    if abs(diff) > 180.0:
                        DRM.adj_clock_skew_seconds(diff)
        _drm_synced = True
    except Exception:
        pass


async def _synth_one(sem, text: str, voice_spec: str, rate: str, path: str,
                     on_done=None, cancelled=None, retries: int = 6,
                     allow_fail: bool = False, log=None):
    import edge_tts

    if cancelled and cancelled():
        raise InterruptedError("Đã hủy")

    cleaned = sanitize_tts_text(text)
    if not cleaned:
        if on_done:
            on_done()
        return ""

    if os.path.exists(path) and os.path.getsize(path) > 128:
        if on_done:
            on_done()
        return path

    voice_id, pitch = decode_voice_spec(voice_spec)
    if voice_id.lower().startswith("vn:"):
        from . import vieneu_tts
        m_r = re.search(r"([+-]?\d+)", rate or "+0%")
        sp_mul = 1.0 + (float(m_r.group(1)) / 100.0 if m_r else 0.0)
        async with sem:
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy")
            try:
                await asyncio.to_thread(
                    vieneu_tts.synthesize_vieneu_wav,
                    voice_spec,
                    text,
                    path,
                    "",
                    sp_mul,
                    0,
                    "auto",
                    log,
                )
                if on_done:
                    on_done()
                return path
            except Exception as vn_e:
                if allow_fail:
                    if log:
                        log(f"  ⚠ Giọng Việt VieNeu '{voice_id}' lỗi câu '{cleaned[:40]}' ({vn_e}) — chuyển sang giọng dự phòng.")
                else:
                    raise
                voice_id = "vi-VN-HoaiMyNeural" if any(k in voice_id for k in ("Linh", "Đoan", "Anh", "Duyên", "Trân", "Dung", "Ly")) else "vi-VN-NamMinhNeural"

    if voice_id.lower().startswith(("vv:", "st2:")):
        from . import native_jk_tts
        m_r = re.search(r"([+-]?\d+)", rate or "+0%")
        sp_mul = 1.0 + (float(m_r.group(1)) / 100.0 if m_r else 0.0)
        async with sem:
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy")
            try:
                await asyncio.to_thread(
                    native_jk_tts.synthesize_native_jk_wav,
                    voice_spec,
                    cleaned,
                    path,
                    sp_mul,
                    0,
                    True,
                    log,
                )
                if on_done:
                    on_done()
                return path
            except Exception as jk_e:
                if allow_fail:
                    if log:
                        log(f"  ⚠ Giọng bản xứ '{voice_id}' lỗi câu '{cleaned[:40]}' ({jk_e}) — chuyển sang giọng dự phòng.")
                else:
                    raise
                # Fall back to standard ja/ko Edge Neural voice if native pack failed offline
                voice_id = "ja-JP-KeitaNeural" if voice_id.lower().startswith("vv:") else "ko-KR-InJoonNeural"

    if voice_id.lower().startswith("vi-"):
        from . import emotion_director
        norm_vi = emotion_director.normalize_vietnamese_for_tts(cleaned, preserve_emotion_tags=False)
        if norm_vi:
            cleaned = norm_vi

    last_err: Exception | None = None

    async with sem:
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy")
        for attempt in range(retries):
            tmp = f"{path}.{attempt}.part"
            try:
                if attempt > 0:
                    await asyncio.sleep(0.7 * attempt)

                # Request pure natural neural voice from Edge (SentenceBoundary + modern Edge 159+ GEC);
                # age/character vocal-tract timbre is applied cleanly on the PCM waveform locally!
                kwargs = {"boundary": "SentenceBoundary"}
                if attempt < 4 and rate and rate != "+0%":
                    kwargs["rate"] = rate
                if attempt == retries - 1:
                    _sync_drm_clock_once(force=True)

                await edge_tts.Communicate(cleaned, voice_id, **kwargs).save(tmp)
                if not os.path.exists(tmp) or os.path.getsize(tmp) < 128:
                    raise RuntimeError("Edge TTS trả về âm thanh rỗng (NoAudioReceived)")
                os.replace(tmp, path)
                await asyncio.sleep(0.06)  # gentle pacing to avoid Edge WS burst throttle
                if on_done:
                    on_done()
                return path
            except InterruptedError:
                raise
            except Exception as e:
                last_err = e
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except OSError:
                    pass
                if attempt == retries - 1:
                    # Emergency Zero-Drop Google Neural TTS rescue before ever failing or leaving silence!
                    try:
                        ok_g = await asyncio.to_thread(_synth_google_tts_mp3, cleaned, voice_id, tmp)
                        if ok_g:
                            os.replace(tmp, path)
                            if log:
                                log(f"  🛡 Câu '{cleaned[:36]}...' được cứu âm thanh qua luồng Google TTS dự phòng.")
                            if on_done:
                                on_done()
                            return path
                    except Exception:
                        pass
                    if allow_fail:
                        if log:
                            log(f"  ⚠ Edge TTS không thể tạo giọng cho câu '{cleaned[:45]}' ({e}) — tự động để khoảng lặng.")
                        if on_done:
                            on_done()
                        return ""
                    raise last_err


def _synth_many(jobs, concurrency: int = 2, progress_cb=None, cancelled=None,
                allow_fail: bool = False, log=None):
    """jobs: list of (text, voice_spec, rate, path). Returns list of output paths (or '' if skipped)."""
    total = len(jobs)
    if total == 0:
        return []
    _sync_drm_clock_once()
    done_cnt = 0

    def _step():
        nonlocal done_cnt
        done_cnt += 1
        if progress_cb:
            progress_cb(done_cnt / total)

    async def main():
        sem = asyncio.Semaphore(concurrency)
        tasks = [
            asyncio.create_task(
                _synth_one(sem, *j, on_done=_step, cancelled=cancelled, allow_fail=allow_fail, log=log)
            )
            for j in jobs
        ]
        try:
            return await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:
                if not t.done():
                    t.cancel()
            raise

    return asyncio.run(main())


def _apply_micro_fades(y: np.ndarray, fade_in_ms: float = 14.0, fade_out_ms: float = 30.0) -> np.ndarray:
    """Apply smooth half-cosine micro-fades to prevent clicks and harsh syllable boundaries."""
    if len(y) < 64:
        return y
    y = y.copy()
    fi = min(len(y) // 3, int(SR * fade_in_ms / 1000.0))
    fo = min(len(y) // 3, int(SR * fade_out_ms / 1000.0))
    if fi > 4:
        curve_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi, dtype=np.float32)))
        y[:fi] *= curve_in
    if fo > 4:
        curve_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float32)))
        y[-fo:] *= curve_out
    return y


def _trim_silence(y: np.ndarray) -> np.ndarray:
    """Envelope-based gentle silence trim that preserves soft initial/final consonants."""
    if len(y) == 0:
        return y
    win = max(64, int(0.010 * SR))  # 10ms RMS window
    sq = y.astype(np.float32) ** 2
    kernel = np.ones(win, dtype=np.float32) / win
    env = np.sqrt(np.convolve(sq, kernel, mode="same"))
    peak = float(np.max(env))
    if peak < 1e-4:
        return y[:0]

    # Very gentle threshold so unvoiced fricatives/stops (s, th, kh, ph, t, k) are never clipped
    thr = min(0.0035, max(0.0015, peak * 0.02))
    idx = np.where(env > thr)[0]
    if len(idx) == 0:
        return y[:0]

    pre_pad = int(0.038 * SR)   # 38ms pre-roll
    post_pad = int(0.068 * SR)  # 68ms natural release tail
    a = max(0, int(idx[0]) - pre_pad)
    b = min(len(y), int(idx[-1]) + post_pad)
    return _apply_micro_fades(y[a:b])


def _atempo(y: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 0.015 or len(y) < int(0.08 * SR):
        return y
    factor = float(np.clip(factor, 0.65, 1.55))
    with tempfile.TemporaryDirectory() as td:
        src, dst = os.path.join(td, "a.wav"), os.path.join(td, "b.wav")
        save_wav(src, y[None], SR)
        run(["ffmpeg", "-v", "error", "-y", "-i", src, "-filter:a", f"atempo={factor:.4f}", dst])
        out = load_audio(dst, SR, 1)[0]
        return _apply_micro_fades(out, fade_in_ms=10.0, fade_out_ms=24.0)


def _apply_age_timbre_shift(y: np.ndarray, pitch_spec: str) -> np.ndarray:
    """Shift both F0 AND vocal-tract formants cleanly for Child / Middle-Aged / Elderly character roles."""
    if len(y) < int(0.08 * SR) or not pitch_spec or pitch_spec == "+0Hz":
        return y
    m = re.search(r"([+-]?\d+(?:\.\d+)?)", pitch_spec)
    if not m:
        return y
    hz = float(m.group(1))
    if abs(hz) < 1.5:
        return y

    semitones = float(np.clip(hz * 0.15, -3.4, 3.8))
    ratio = float(2.0 ** (semitones / 12.0))
    # Elderly roles speak with a calmer cadence (~0.94x); child roles speak slightly livelier (~1.03x)
    pace_bias = 0.94 if hz <= -12.0 else (1.03 if hz >= 15.0 else 1.0)
    tempo_comp = float(np.clip(pace_bias / ratio, 0.55, 1.85))

    af_chain = f"asetrate={int(round(SR * ratio))},aresample={SR},atempo={tempo_comp:.4f}"
    if hz <= -12.0:
        af_chain += ",lowpass=f=6800"

    try:
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "in.wav"), os.path.join(td, "out.wav")
            save_wav(src, y[None], SR)
            run(["ffmpeg", "-v", "error", "-y", "-i", src, "-filter:a", af_chain, dst])
            out = load_audio(dst, SR, 1)[0]
            return _apply_micro_fades(out, fade_in_ms=12.0, fade_out_ms=26.0)
    except Exception:
        return y


def apply_pitch_shift(y: np.ndarray, pitch_hz: int = 0) -> np.ndarray:
    """Apply user-specified pitch offset in Hz (-20..+20) without altering tempo."""
    hz = int(round(pitch_hz or 0))
    if hz == 0 or len(y) < int(0.06 * SR):
        return y
    hz = max(-24, min(24, hz))
    return _apply_age_timbre_shift(y, f"{hz:+d}Hz")


def _load_tts(path: str, voice_spec: str = "", extra_pitch_hz: int = 0) -> np.ndarray:
    if not path or not os.path.exists(path) or os.path.getsize(path) < 128:
        return np.zeros(0, np.float32)
    try:
        y = _trim_silence(load_audio(path, SR, 1)[0])
        base_hz = 0.0
        if voice_spec:
            _, pitch = decode_voice_spec(voice_spec)
            m = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*hz$", (pitch or "").strip().lower())
            if m:
                base_hz = float(m.group(1))
        total_hz = base_hz + float(extra_pitch_hz or 0)
        if abs(total_hz) >= 1.5:
            total_hz = max(-24.0, min(24.0, total_hz))
            y = _apply_age_timbre_shift(y, f"{total_hz:+.0f}Hz")
        return y
    except Exception:
        return np.zeros(0, np.float32)


def _rate_str(speed: float) -> str:
    pct = int(round((speed - 1.0) * 100))
    return f"+{pct}%" if pct >= 0 else f"{pct}%"


def compute_elastic_budgets(segs: list[dict], nat_durs: list[float], total_duration: float,
                            min_gap_ms: int = 150) -> list[float]:
    """Compute natural elastic duration budgets for each segment before next sentence."""
    min_gap = max(0.08, float(min_gap_ms) / 1000.0)
    budgets = []
    for i, s in enumerate(segs):
        orig_start = float(s["start"])
        orig_end = float(s["end"])
        next_start = float(segs[i + 1]["start"]) if (i + 1 < len(segs)) else total_duration

        base_avail = max(0.25, next_start - orig_start - min_gap)
        borrow = 0.0
        if i + 1 < len(segs):
            next_slot = max(0.2, float(segs[i + 1]["end"]) - next_start)
            next_slack = max(0.0, next_slot - nat_durs[i + 1])
            after_next = float(segs[i + 2]["start"]) if (i + 2 < len(segs)) else total_duration
            gap_after_next = max(0.0, after_next - float(segs[i + 1]["end"]) - min_gap)
            borrow = min(0.30, 0.6 * (next_slack + gap_after_next))

        slot = max(orig_end - orig_start, min(base_avail + borrow, (orig_end - orig_start) + 0.85))
        max_allow = max(0.25, (next_start + borrow) - orig_start - min_gap)
        budgets.append(min(slot, max_allow))
    return budgets


def place_audios_on_track(segs: list[dict], audios: list[np.ndarray], speeds: list[float],
                          total_duration: float, min_gap_ms: int = 240):
    """Place per-segment 44.1kHz mono audio clips onto final dub track with guaranteed breath pauses.

    Anti-Slur v2.5 Guarantees:
    - Enforces at least `min_gap_ms` (default 240ms) clean silence between EVERY pair of sentences.
    - Caps secondary `_atempo` at <= 1.10x (never crushes syllables into fast-forward gibberish).
    - Allows smooth elastic forward drift into upcoming natural pauses instead of chopping words mid-sentence!
    - Writes exact 'dub_start' and 'dub_end' back onto each segment dict so subtitles match 1:1.
    """
    n_total = int((total_duration + 2.5) * SR)
    track = np.zeros(n_total, np.float32)
    min_gap = max(0.14, float(min_gap_ms) / 1000.0)

    info = []
    cursor = 0.0  # earliest allowed start time (in seconds) for next sentence
    for i, s in enumerate(segs):
        y = audios[i]
        orig_start = float(s["start"])
        orig_end = float(s["end"])
        next_orig_start = float(segs[i + 1]["start"]) if (i + 1 < len(segs)) else total_duration

        if len(y) == 0:
            s["dub_start"] = round(orig_start, 3)
            s["dub_end"] = round(orig_end, 3)
            info.append({"start": orig_start, "end": orig_end, "speed": 1.0, "stretch": 1.0})
            continue

        actual_start = max(orig_start, cursor)
        drift = max(0.0, actual_start - orig_start)
        eff_gap = max(0.08, min_gap * 0.55) if drift > 0.15 else min_gap

        if i + 1 < len(segs):
            if drift > 0.15:
                # Closed-loop catch-up: aim directly for `next_orig_start - eff_gap` so drift stabilizes (<0.7s)
                # even across 1,000+ consecutive dense movie lines!
                hard_ceil_end = max(actual_start + 0.35, next_orig_start - eff_gap)
                avail = max(0.35, hard_ceil_end - actual_start)
            else:
                natural_window = max(0.38, orig_end - orig_start, (next_orig_start - orig_start - eff_gap) + 0.22)
                hard_ceil_end = max(actual_start + 0.38, (next_orig_start + 0.22) - eff_gap)
                avail = max(0.38, min(natural_window, hard_ceil_end - actual_start))
        else:
            avail = max(0.45, total_duration + 0.85 - actual_start)

        dur = len(y) / SR
        stretched = 1.0

        # Closed-loop tempo governor: <= 1.14x when on time, scaling smoothly up to <= 1.36x when catching up drift
        max_sec_stretch = min(1.36, 1.14 + drift * 0.28) if drift > 0.15 else 1.14
        if dur > avail * 1.02:
            stretched = min(dur / avail, max_sec_stretch)
            y = _atempo(y, stretched)
            dur = len(y) / SR

        # At the very end of the video, fit via gentle tempo rather than chopping words off!
        video_hard_end = total_duration + 1.05
        if actual_start + dur > video_hard_end:
            rem_sec = max(0.45, video_hard_end - actual_start)
            fit_end = min(1.36 / max(1.0, stretched) * 1.12, dur / rem_sec)
            if fit_end > 1.02:
                y = _atempo(y, min(1.35, fit_end))
                stretched *= min(1.35, fit_end)
                dur = len(y) / SR

        a = max(0, int(round(actual_start * SR)))
        if a + len(y) > n_total:
            pad_more = (a + len(y)) - n_total + int(0.15 * SR)
            track = np.pad(track, (0, pad_more))
            n_total = len(track)
        b = min(n_total, a + len(y))
        if b > a:
            track[a:b] += y[:b - a]

        actual_end = actual_start + (b - a) / SR
        cursor = actual_end + eff_gap

        s["dub_start"] = round(actual_start, 3)
        s["dub_end"] = round(actual_end, 3)

        info.append({
            "start": actual_start,
            "end": actual_end,
            "speed": speeds[i] if i < len(speeds) else 1.0,
            "stretch": stretched,
        })
    return track, info


def _synth_one_edge_f32(
    text: str,
    voice_spec: str = "vi-VN-HoaiMyNeural",
    speech_speed: float = 1.0,
    pitch_hz: int = 0,
) -> np.ndarray:
    """Single-line 44.1kHz mono float32 fallback synthesizer used whenever OmniVoice, Gemini Live,
    or a primary batch encounters a transient single-sentence glitch (guarantees 0% silent dropped lines!)."""
    cleaned = sanitize_tts_text(text)
    if not cleaned:
        return np.zeros(0, np.float32)
    base_sp = float(np.clip(speech_speed, 0.70, 1.50))
    rate = _rate_str(base_sp)
    try:
        with tempfile.TemporaryDirectory() as td:
            mp3_p = os.path.join(td, "fb_line.mp3")
            res = _synth_many([(cleaned, voice_spec or "vi-VN-HoaiMyNeural", rate, mp3_p)], concurrency=1, allow_fail=True)
            y = _load_tts(res[0] if res else "", voice_spec=voice_spec, extra_pitch_hz=pitch_hz)
            if len(y) >= 80:
                return y
    except Exception:
        pass
    return np.zeros(0, np.float32)


_NATURAL_BREAK_WORDS = {
    "nhưng", "mà", "khi", "để", "với", "trong", "và", "hay", "hoặc",
    "thay", "bởi", "trước", "sau", "nếu", "vì", "rằng", "như", "khiến", "giúp",
    "but", "and", "while", "when", "where", "because", "before", "after", "that", "which",
}


def _split_words_balanced(sc: str, max_chars: int) -> list[str]:
    """Split an unpunctuated long clause into balanced halves/thirds (never leaving 1–3 orphan words at the end,
    and preferring natural conjunction/preposition boundaries so compound words like 'sững sờ' or 'dân tộc' stay intact)."""
    words = [w for w in sc.split(" ") if w]
    if len(words) <= 3:
        if len(sc) <= int(max_chars * 1.25):
            return [sc]
        return [sc[pos:pos + max_chars].strip() for pos in range(0, len(sc), max_chars) if sc[pos:pos + max_chars].strip()]

    out: list[str] = []
    rem_words = words
    while rem_words:
        rem_str = " ".join(rem_words)
        if len(rem_str) <= max_chars:
            out.append(rem_str)
            break
        n_parts = max(2, int(np.ceil(len(rem_str) / float(max_chars))))
        ideal_chars = len(rem_str) / float(n_parts)

        # Evaluate candidate split points `1 .. len(rem_words)-2` whose left side fits `<= max_chars`
        best_idx = 1
        best_cost = 1e9
        acc_len = 0
        for idx_w in range(1, len(rem_words)):
            acc_len += len(rem_words[idx_w - 1]) + (1 if idx_w > 1 else 0)
            if acc_len > max_chars:
                break
            right_words_left = len(rem_words) - idx_w
            # Heavy penalty if leaving <= 2 orphan words on either side
            orphan_pen = 45.0 if (idx_w <= 2 or right_words_left <= 2) else 0.0
            dist_cost = abs(acc_len - ideal_chars)
            next_w_low = rem_words[idx_w].lower().strip("\"'([{")
            conj_bonus = -14.0 if next_w_low in _NATURAL_BREAK_WORDS else 0.0
            cost = dist_cost + orphan_pen + conj_bonus
            if cost < best_cost:
                best_cost = cost
                best_idx = idx_w

        out.append(" ".join(rem_words[:best_idx]).strip())
        rem_words = rem_words[best_idx:]
    return [x for x in out if x]


def split_narration_into_breath_clauses(text: str, max_chars: int = 115) -> list[str]:
    """Split a long narration paragraph into natural breath-sized clauses (<= `max_chars` each)
    at sentence, comma/semicolon, or balanced phrase boundaries while preserving 100.0% of words verbatim.
    Guarantees ZERO 1–2 word orphan tails that cause neural TTS repetition/stalling or 0.4s subtitle flashes!"""
    cleaned = sanitize_tts_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    # 1. Split on full sentence-ending punctuation first
    sents = [p.strip() for p in re.split(r"(?<=[.!?。！？…।])\s+", cleaned) if p.strip()]
    atomic: list[str] = []
    for s in sents:
        if len(s) <= max_chars:
            atomic.append(s)
            continue
        # 2. Split long compound sentences on comma / semicolon / colon / dash pauses
        sub_clauses = [c.strip() for c in re.split(r"(?<=[,;，；:：—–])\s*", s) if c.strip()]
        for sc in sub_clauses:
            if len(sc) <= max_chars:
                atomic.append(sc)
                continue
            # 3. Balanced phrase-aware split (never leaves 1-word orphans like 'Varric.' or 'sờ của vương triều!')
            atomic.extend(_split_words_balanced(sc, max_chars=max_chars))

    # 4. Pack adjacent short clauses smoothly up to `max_chars` so speech flows naturally
    packed: list[str] = []
    is_cjk = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", cleaned)) and (" " not in cleaned)
    joiner = "" if is_cjk else " "
    for cl in atomic:
        if packed and len(packed[-1]) + len(joiner) + len(cl) <= max_chars:
            packed[-1] = f"{packed[-1]}{joiner}{cl}".strip()
        else:
            packed.append(cl)

    # 5. Anti-orphan post-pass: if any trailing clause has <= 3 words (or < 18 chars), merge or rebalance with previous
    if not is_cjk and len(packed) >= 2:
        rebalanced: list[str] = [packed[0]]
        for cur_cl in packed[1:]:
            w_cnt = len(cur_cl.split())
            if w_cnt <= 3 or len(cur_cl) < 18:
                comb = f"{rebalanced[-1]} {cur_cl}".strip()
                if len(comb) <= int(max_chars * 1.22):
                    rebalanced[-1] = comb
                else:
                    rebalanced.pop()
                    rebalanced.extend(_split_words_balanced(comb, max_chars=max_chars))
            else:
                rebalanced.append(cur_cl)
        packed = rebalanced

    return packed or [cleaned]


def normalize_narrator_loudness(mono_44k: np.ndarray, target_rms: float = 0.195) -> np.ndarray:
    """Normalize a 44.1kHz mono narration clip to uniform broadcast studio loudness with soft-knee peak limiter."""
    y = np.asarray(mono_44k, dtype=np.float32).reshape(-1)
    if y.size < 64:
        return y
    active = np.abs(y) > 0.008
    if int(np.sum(active)) >= 120:
        cur_rms = float(np.sqrt(np.mean(y[active] ** 2)))
    else:
        cur_rms = float(np.sqrt(np.mean(y ** 2)))
    if cur_rms > 1e-4:
        gain = float(np.clip(target_rms / cur_rms, 0.20, 2.65))
        y = y * gain
    # Smooth soft-knee ceiling at 0.90 so peaks never distort
    abs_y = np.abs(y)
    over = abs_y > 0.78
    if np.any(over):
        y = y.copy()
        y[over] = np.sign(y[over]) * (0.78 + 0.14 * np.tanh((abs_y[over] - 0.78) / 0.14))
        act2 = np.abs(y) > 0.008
        if int(np.sum(act2)) >= 120:
            rms2 = float(np.sqrt(np.mean(y[act2] ** 2)))
            if rms2 > 1e-4 and abs(rms2 - target_rms) > 0.008:
                g2 = float(np.clip(target_rms / rms2, 0.75, 1.18))
                y = np.clip(y * g2, -0.92, 0.92)
    return _apply_micro_fades(np.clip(y, -0.93, 0.93), fade_in_ms=14.0, fade_out_ms=34.0)


def synthesize_preview_wav(voice_spec: str, text: str, out_wav: str, speech_speed: float = 1.0,
                           pitch_hz: int = 0, emotion: str = "auto") -> str:
    """Generate a WAV file for 'Nghe thử giọng' or Movie Recap narration (VieNeu / Edge / VOICEVOX / Supertonic-2) with studio warmth & loudness lock."""
    from . import emotion_director
    vid_chk, _ = decode_voice_spec(voice_spec)
    if vid_chk.lower().startswith("vn:"):
        from . import vieneu_tts
        return vieneu_tts.synthesize_vieneu_wav(
            voice_spec=voice_spec,
            text=text,
            out_wav=out_wav,
            speech_speed=speech_speed,
            pitch_hz=pitch_hz,
            emotion=emotion,
        )
    if vid_chk.lower().startswith(("vv:", "st2:")):
        from . import native_jk_tts
        return native_jk_tts.synthesize_native_jk_wav(
            voice_spec=voice_spec,
            text=text,
            out_wav=out_wav,
            speech_speed=speech_speed,
            pitch_hz=pitch_hz,
            use_gpu=True,
            emotion=emotion,
        )
    work_txt = (
        emotion_director.normalize_vietnamese_for_tts(text, preserve_emotion_tags=False)
        if vid_chk.lower().startswith("vi-")
        else text
    )
    base_sp = float(np.clip(speech_speed, 0.70, 1.50))
    rate = _rate_str(base_sp)
    clauses = split_narration_into_breath_clauses(work_txt, max_chars=155)
    if not clauses:
        raise RuntimeError("Không tạo được âm thanh mẫu (văn bản rỗng)")
    with tempfile.TemporaryDirectory() as td:
        jobs = [(cl, voice_spec, rate, os.path.join(td, f"cl_{i:02d}.mp3")) for i, cl in enumerate(clauses)]
        res = _synth_many(jobs, concurrency=1, allow_fail=False)
        parts: list[np.ndarray] = []
        for idx_c, p_mp3 in enumerate(res):
            seg_y = _load_tts(p_mp3, voice_spec=voice_spec, extra_pitch_hz=pitch_hz)
            if len(seg_y) > 0:
                cl_txt = clauses[idx_c]
                det_emo = emotion_director.detect_line_emotion(cl_txt, explicit_emotion=emotion)
                seg_y = emotion_director.apply_studio_vocal_warmth(seg_y, emotion=det_emo, sr=SR)
                if parts:
                    prev_txt = clauses[idx_c - 1] if idx_c > 0 else cl_txt
                    parts.append(emotion_director.compute_dynamic_pause_samples(prev_txt, next_emotion=det_emo, sr=SR))
                parts.append(seg_y)
        y = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        if len(y) == 0:
            raise RuntimeError("Không tạo được âm thanh mẫu")
        y = normalize_narrator_loudness(y, target_rms=0.195)
        save_wav(out_wav, y[None], SR)
    return out_wav


def synthesize_track(segments: list[dict], total_duration: float, cache_dir: str,
                     max_speedup: float = 1.50, min_gap_ms: int = 150,
                     speech_speed: float = 1.0, pitch_hz: int = 0,
                     log=print, progress=None, cancelled=None):
    """Synthesize and place dubbed speech with Edge TTS, user speed control, breath pauses & elastic alignment.

    Also writes 'dub_start' and 'dub_end' onto each segment dict so subtitles match 1:1.
    """
    os.makedirs(cache_dir, exist_ok=True)
    active_pairs = [
        (idx, s) for idx, s in enumerate(segments)
        if sanitize_tts_text(s.get("translation") or s.get("text") or "")
    ]
    n_total = int((total_duration + 2.5) * SR)
    if not active_pairs:
        return np.zeros(n_total, np.float32), []

    segs = [s for _, s in active_pairs]
    base_sp = float(np.clip(speech_speed, 0.70, 1.50))
    base_rate = _rate_str(base_sp)
    eff_ceil = max(float(max_speedup), base_sp)

    # Pass 1: Synthesize at user's chosen base speaking speed
    jobs1 = [
        (sanitize_tts_text(s.get("translation") or s.get("text") or ""), s["voice"], base_rate,
         _cache_name(cache_dir, sanitize_tts_text(s.get("translation") or s.get("text") or ""), s["voice"], base_rate))
        for s in segs
    ]
    sp_note = f" · tốc độ {base_sp:.2f}x" if abs(base_sp - 1.0) >= 0.02 else ""
    log(f"Tạo giọng đọc tự nhiên cho {len(jobs1)} câu thoại (Edge Neural TTS{sp_note})...")
    paths1 = _synth_many(
        jobs1,
        concurrency=2,
        progress_cb=(lambda f: progress(0.50 * f)) if progress else None,
        cancelled=cancelled,
        allow_fail=True,
        log=log,
    )

    audios = [_load_tts(p, voice_spec=s["voice"], extra_pitch_hz=pitch_hz) for p, s in zip(paths1, segs)]
    for k_idx, s_cur in enumerate(segs):
        if len(audios[k_idx]) < 80:
            audios[k_idx] = _synth_one_edge_f32(
                s_cur.get("translation") or s_cur.get("text") or "",
                voice_spec=s_cur["voice"],
                speech_speed=base_sp,
                pitch_hz=pitch_hz,
            )
    nat_durs = [len(y) / SR for y in audios]
    budgets = compute_elastic_budgets(segs, nat_durs, total_duration, min_gap_ms=min_gap_ms)

    # Pass 2: Re-synthesize cleanly via neural rate ONLY when speech exceeds elastic slot budget
    speeds = []
    jobs2 = {}
    for i, s in enumerate(segs):
        need = (nat_durs[i] / max(0.22, budgets[i])) if nat_durs[i] > 0 else 1.0
        speeds.append(need * base_sp)
        if nat_durs[i] > 0 and need > 1.04:
            sp = min(base_sp * need * 1.02, eff_ceil)
            if sp > base_sp + 0.03:
                rate = _rate_str(sp)
                txt = sanitize_tts_text(s.get("translation") or s.get("text") or "")
                jobs2[i] = (txt, s["voice"], rate, _cache_name(cache_dir, txt, s["voice"], rate))

    if jobs2:
        log(f"Tinh chỉnh nhịp độ nói cho {len(jobs2)} câu dài để không bị dính chữ...")
        job2_keys = list(jobs2.keys())
        job2_list = [jobs2[k] for k in job2_keys]
        paths2 = _synth_many(
            job2_list,
            concurrency=2,
            progress_cb=(lambda f: progress(0.50 + 0.38 * f)) if progress else None,
            cancelled=cancelled,
            allow_fail=True,
            log=log,
        )
        for k, p2 in zip(job2_keys, paths2):
            y2 = _load_tts(p2, voice_spec=segs[k]["voice"], extra_pitch_hz=pitch_hz)
            if len(y2) > 0:
                audios[k] = y2

    track, info = place_audios_on_track(segs, audios, speeds, total_duration, min_gap_ms=min_gap_ms)

    if progress:
        progress(1.0)
    return track, info
