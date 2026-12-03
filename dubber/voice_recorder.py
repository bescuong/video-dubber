"""Built-in Microphone Voice Recorder & Personal Voice Vault (`🎙 Thu giọng của tôi...`).

Uses Windows native `winmm.dll` (`waveInOpen` / `waveInGetDevCapsW` via `ctypes`) so it works on
100% of Windows 10/11 PCs with zero external C-extension dependencies!

Features (surpassing K-Media Downloader):
- Lists all Windows Microphones, records 44.1 kHz 16-bit PCM with real-time VU level feedback.
- Automatic audio diagnostics right after recording:
  * Too short (< 3.5s) warning
  * Clipping / distortion (> 0.98 peak) warning
  * Too quiet (< 0.08 peak) automatic gain boost & normalization
  * High background noise (SNR < 12 dB) warning
- Saves named voice profiles in `%APPDATA%\\VideoDubber\\saved_voices\\` (`voices_index.json` + `.wav`).
- Works with **OmniVoice AI** across **Vietnamese AND 600+ languages** (not restricted to Vietnamese only!).
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
import re
import threading
import time
import wave
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

APP_DATA_DIR = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "VideoDubber"
VOICES_DIR = APP_DATA_DIR / "saved_voices"
VOICES_INDEX = VOICES_DIR / "voices_index.json"

SAMPLE_READING_PASSAGE_VI = (
    "Xin chào các bạn! Hôm nay trời rất đẹp và quang đãng. "
    "Tôi đang đọc đoạn văn mẫu dài khoảng mười giây này để hệ thống trí tuệ nhân tạo "
    "ghi nhớ chất giọng tự nhiên, nhịp điệu và âm sắc riêng của tôi."
)

# =============================================================================
# SAVED VOICES VAULT MANAGEMENT
# =============================================================================
def list_saved_voices() -> List[dict]:
    """Return list of `[{'id', 'name', 'wav_path', 'duration', 'created_at'}]`."""
    if not VOICES_INDEX.is_file():
        return []
    try:
        items = json.loads(VOICES_INDEX.read_text(encoding="utf-8"))
        valid = [x for x in items if isinstance(x, dict) and os.path.isfile(x.get("wav_path", ""))]
        return valid
    except Exception:
        return []


def get_saved_voice_by_id(voice_id: str) -> Optional[dict]:
    vid = (voice_id or "").replace("myvoice:", "").strip()
    for v in list_saved_voices():
        if v.get("id") == vid:
            return v
    return None


def save_voice_profile(name: str, pcm_float: np.ndarray, sr: int = 44100) -> dict:
    """Save normalized mono float32 recording to `%APPDATA%/VideoDubber/saved_voices`."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Vui lòng đặt tên cho giọng thu âm của bạn.")

    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", clean_name).strip("_") or "voice"
    vid = f"{slug}_{int(time.time())}"
    wav_path = VOICES_DIR / f"{vid}.wav"

    # Trim leading/trailing dead silence gently (keep 150ms natural room pad)
    y = np.asarray(pcm_float, dtype=np.float32).reshape(-1)
    abs_y = np.abs(y)
    thr = max(0.012, float(np.percentile(abs_y, 20)) * 2.2)
    idx = np.where(abs_y > thr)[0]
    if idx.size > int(0.5 * sr):
        pad = int(0.15 * sr)
        s0 = max(0, int(idx[0]) - pad)
        s1 = min(y.size, int(idx[-1]) + pad)
        y = y[s0:s1]

    # Auto-normalize quiet recordings cleanly to -1.5 dBFS (~0.84 peak)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if 0.005 < peak < 0.82:
        y = y * (0.84 / peak)
    y = np.clip(y, -0.99, 0.99)

    pcm16 = (y * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    entry = {
        "id": vid,
        "name": clean_name,
        "wav_path": str(wav_path),
        "duration": round(len(y) / float(sr), 2),
        "created_at": int(time.time()),
    }
    items = [x for x in list_saved_voices() if x.get("name", "").lower() != clean_name.lower()]
    items.insert(0, entry)
    VOICES_INDEX.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


def delete_saved_voice(voice_id: str) -> bool:
    vid = (voice_id or "").replace("myvoice:", "").strip()
    items = list_saved_voices()
    kept = []
    removed = False
    for x in items:
        if x.get("id") == vid:
            removed = True
            try:
                Path(x["wav_path"]).unlink(missing_ok=True)
            except Exception:
                pass
            # Also purge cached OmniVoice prompt if any
            try:
                anchor_dir = APP_DATA_DIR / "omni_anchors"
                for pt in anchor_dir.glob(f"*{vid}*.pt"):
                    pt.unlink(missing_ok=True)
            except Exception:
                pass
        else:
            kept.append(x)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    VOICES_INDEX.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
    return removed


def analyze_recording_quality(pcm_float: np.ndarray, sr: int = 44100) -> Tuple[bool, List[str], np.ndarray]:
    """Check recording duration, volume, clipping, and noise floor; auto-boost if quiet.

    Returns `(is_usable, messages, processed_audio)`.
    """
    y = np.asarray(pcm_float, dtype=np.float32).reshape(-1)
    dur = y.size / float(max(1, sr))
    msgs: List[str] = []

    if dur < 3.2:
        return False, [f"⚠ Bản thu quá ngắn ({dur:.1f} giây). Hãy đọc tối thiểu 5–12 giây để AI học chuẩn giọng nhé!"], y

    peak = float(np.max(np.abs(y)))
    if peak < 0.008:
        return False, ["⚠ Không nhận được tín hiệu giọng nói từ Micro (âm lượng gần bằng 0). Hãy kiểm tra lại Micro!"], y

    clip_ratio = float(np.mean(np.abs(y) >= 0.985))
    if clip_ratio > 0.015:
        msgs.append("⚠ Bản thu hơi quá to (bị rè đỉnh âm). Bạn nên để Micro xa miệng hơn một chút.")

    # Frame-wise RMS for SNR estimation
    win = int(0.05 * sr)
    n_frames = max(1, y.size // win)
    frames = y[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    noise_floor = float(np.percentile(rms, 15))
    speech_lvl = float(np.percentile(rms, 88))
    snr_db = 20.0 * np.log10(max(speech_lvl, 1e-6) / max(noise_floor, 1e-6))

    if snr_db < 10.5:
        msgs.append(f"⚠ Phòng thu có khá nhiều tiếng ồn nền (SNR ~ {snr_db:.1f} dB). Nên thu ở nơi yên tĩnh hơn để giọng trong nhất.")

    if peak < 0.22:
        gain = min(6.0, 0.82 / peak)
        y = np.clip(y * gain, -0.98, 0.98)
        msgs.append(f"ℹ Bản thu hơi nhỏ — hệ thống đã tự động nâng chuẩn âm lượng lên (x{gain:.1f} lần).")

    if not msgs:
        msgs.append(f"✅ Chất lượng bản thu tuyệt vời ({dur:.1f} giây, độ trong SNR {snr_db:.0f} dB) — sẵn sàng lưu!")
    else:
        msgs.insert(0, f"🎙 Thời lượng thu: {dur:.1f} giây (SNR {snr_db:.0f} dB).")

    return True, msgs, y


# =============================================================================
# WINDOWS NATIVE WINMM MICROPHONE RECORDER (ZERO EXTERNAL DEPENDENCIES)
# =============================================================================
WAVE_MAPPER = 0xFFFFFFFF
WAVE_FORMAT_PCM = 1
CALLBACK_NULL = 0
WHDR_DONE = 0x00000001


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_char_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


class WAVEINCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * 32),
        ("dwFormats", wintypes.DWORD),
        ("wChannels", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
    ]


def list_microphones() -> List[Tuple[int, str]]:
    """Return `[(device_id, device_name), ...]` for all active Windows audio input devices."""
    if os.name != "nt":
        return [(0, "Default Microphone")]
    winmm = ctypes.windll.winmm
    n_devs = winmm.waveInGetNumDevs()
    devices: List[Tuple[int, str]] = [(-1, "🎙 Micro mặc định của Windows")]
    caps = WAVEINCAPSW()
    for i in range(n_devs):
        if winmm.waveInGetDevCapsW(i, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
            devices.append((i, caps.szPname))
    return devices


class WinMMRecorder:
    """Thread-safe live 44.1 kHz mono PCM microphone recorder using Windows `winmm.dll`."""

    def __init__(self, device_id: int = -1, sr: int = 44100):
        self.device_id = WAVE_MAPPER if device_id < 0 else int(device_id)
        self.sr = sr
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._chunks: List[np.ndarray] = []
        self.current_level: float = 0.0  # 0..1 live VU level
        self.elapsed_sec: float = 0.0

    def start(self, on_level: Optional[Callable[[float, float], None]] = None):
        if self._running:
            return
        self._chunks = []
        self.current_level = 0.0
        self.elapsed_sec = 0.0
        self._running = True
        self._thread = threading.Thread(target=self._record_loop, args=(on_level,), daemon=True)
        self._thread.start()

    def stop(self) -> np.ndarray:
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self._chunks, axis=0)

    def _record_loop(self, on_level: Optional[Callable[[float, float], None]]):
        winmm = ctypes.windll.winmm
        wfx = WAVEFORMATEX(
            wFormatTag=WAVE_FORMAT_PCM,
            nChannels=1,
            nSamplesPerSec=self.sr,
            nAvgBytesPerSec=self.sr * 2,
            nBlockAlign=2,
            wBitsPerSample=16,
            cbSize=0,
        )
        h_wave_in = wintypes.HANDLE()
        res = winmm.waveInOpen(
            ctypes.byref(h_wave_in),
            wintypes.UINT(self.device_id),
            ctypes.byref(wfx),
            0,
            0,
            CALLBACK_NULL,
        )
        if res != 0:
            self._running = False
            return

        buf_samples = int(self.sr * 0.08)  # 80ms chunks for responsive VU meter
        buf_bytes = buf_samples * 2
        n_bufs = 6
        raw_buffers = [ctypes.create_string_buffer(buf_bytes) for _ in range(n_bufs)]
        headers = []
        for rb in raw_buffers:
            hdr = WAVEHDR()
            hdr.lpData = ctypes.cast(rb, ctypes.c_char_p)
            hdr.dwBufferLength = buf_bytes
            hdr.dwFlags = 0
            winmm.waveInPrepareHeader(h_wave_in, ctypes.byref(hdr), ctypes.sizeof(hdr))
            winmm.waveInAddBuffer(h_wave_in, ctypes.byref(hdr), ctypes.sizeof(hdr))
            headers.append((hdr, rb))

        winmm.waveInStart(h_wave_in)
        t0 = time.time()
        try:
            while self._running:
                any_ready = False
                for hdr, rb in headers:
                    if hdr.dwFlags & WHDR_DONE:
                        any_ready = True
                        n_rec = int(hdr.dwBytesRecorded)
                        if n_rec > 0:
                            arr = np.frombuffer(rb.raw[:n_rec], dtype=np.int16).astype(np.float32) / 32768.0
                            self._chunks.append(arr)
                            lvl = min(1.0, float(np.sqrt(np.mean(arr * arr)) * 4.5))
                            self.current_level = lvl
                            self.elapsed_sec = time.time() - t0
                            if on_level:
                                on_level(lvl, self.elapsed_sec)
                        hdr.dwBytesRecorded = 0
                        hdr.dwFlags &= ~WHDR_DONE
                        winmm.waveInAddBuffer(h_wave_in, ctypes.byref(hdr), ctypes.sizeof(hdr))
                if not any_ready:
                    time.sleep(0.015)
        finally:
            winmm.waveInReset(h_wave_in)
            for hdr, _rb in headers:
                winmm.waveInUnprepareHeader(h_wave_in, ctypes.byref(hdr), ctypes.sizeof(hdr))
            winmm.waveInClose(h_wave_in)
