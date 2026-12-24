"""Native Japanese (VOICEVOX) & Korean (Supertone Supertonic-2) ONNX TTS Engines (`dubber/native_jk_tts.py`).

1. 🇯🇵 Japanese Market (`VOICEVOX` — `vv:<style_id>`):
   - Dual-mode execution:
     a) Instant HTTP bridge to local VOICEVOX Desktop/Engine (`http://127.0.0.1:50021`) if already running.
     b) Zero-install Embedded `voicevox_core 0.17.1` (`cp310-abi3` binary) + `voicevox_onnxruntime 1.17.3 (DirectML/CPU)`
        + `Open JTalk 1.11` Japanese pitch-accent dictionary + on-demand `.vvm` voice packs downloaded automatically into
        `%APPDATA%/VideoDubber/models/voicevox/`.
   - Curated Japanese Movie Review & Explainer lineup: 青山龍星 (Aoyama Ryusei), 剣崎雌雄, 玄野武宏, 四国めたん,
     No.7 (アナウンス), 冥鳴ひまり, 春日部つむぎ, ずんだもん, ちび式じい.

2. 🇰🇷 Korean Market (`Supertone Supertonic-2` — `st2:<M1..M5|F1..F5>`):
   - Pure ONNX Runtime 44.1 kHz inference (`Supertone/supertonic-2` by Supertone Inc. Seoul / HYBE) with zero extra pip deps.
   - Auto-downloads compact ONNX modules (~263 MB total) + 10 studio Korean voice style embeddings (`M1..M5`, `F1..F5`)
     into `%APPDATA%/VideoDubber/models/supertonic2/`.
   - Native Korean Hangul liaison/prosody (`<ko>...</ko>`), 25x–160x faster than real-time on DirectML / CUDA / CPU.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shutil
import ssl
import sys
import tarfile
import tempfile
import threading
import urllib.parse
import urllib.request
import wave
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from unicodedata import normalize as _uni_normalize

import numpy as np

from . import emotion_director, media, tts

SR_OUT = 44100
APP_MODELS_DIR = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "VideoDubber" / "models"
VOICEVOX_DIR = APP_MODELS_DIR / "voicevox"
SUPERTONIC2_DIR = APP_MODELS_DIR / "supertonic2"

_VV_LOCK = threading.RLock()
_ST_LOCK = threading.RLock()

# =============================================================================
# 1. VOICE CATALOGS & 7-AGE ROLE MAPPINGS (JAPANESE VOICEVOX & KOREAN SUPERTONIC-2)
# =============================================================================
# style_id -> vvm filename in VOICEVOX/voicevox_vvm release 0.17.1
VOICEVOX_STYLE_TO_VVM: Dict[int, str] = {
    2: "0.vvm",    # 四国めたん (ノーマル)
    0: "0.vvm",    # 四国めたん (あまあま)
    3: "0.vvm",    # ずんだもん (ノーマル)
    1: "0.vvm",    # ずんだもん (あまあま)
    8: "0.vvm",    # 春日部つむぎ (ノーマル)
    10: "0.vvm",   # 雨晴はう (ノーマル)
    14: "1.vvm",   # 冥鳴ひまり (ノーマル)
    16: "2.vvm",   # 九州そら (ノーマル)
    11: "4.vvm",   # 玄野武宏 (ノーマル)
    21: "4.vvm",   # 剣崎雌雄 (ノーマル)
    29: "6.vvm",   # No.7 (ノーマル)
    30: "6.vvm",   # No.7 (アナウンス — TV Announcer)
    31: "6.vvm",   # No.7 (読み聞かせ — Storytelling)
    23: "8.vvm",   # WhiteCUL (ノーマル)
    12: "9.vvm",   # 白上虎太郎 (ふつう)
    42: "10.vvm",  # ちび式じい (ノーマル — Elderly male)
    13: "15.vvm",  # 青山龍星 (ノーマル — #1 Deep Male Movie Review Narrator!)
    81: "15.vvm",  # 青山龍星 (熱血 — Dramatic/Action)
    84: "15.vvm",  # 青山龍星 (しっとり — Calm/Mystery Review)
    20: "15.vvm",  # もち子さん (ノーマル)
    46: "15.vvm",  # 小夜/SAYO (ノーマル)
}

VOICEVOX_PRESETS: List[Tuple[str, str, str]] = [
    ("vv:auto_roles", "🎭 Tự động phân vai VOICEVOX 7 độ tuổi (青山龍星 · 四国めたん · 剣崎雌雄 · No.7...)", "auto"),
    ("vv:13", "🇯🇵 青山龍星 (Aoyama Ryusei) — Nam trầm điện ảnh #1 kênh Review Phim Nhật", "male"),
    ("vv:84", "🇯🇵 青山龍星 · しっとり — Nam trầm sâu lắng (Phim tâm lý / Trinh thám / Giải mã)", "male"),
    ("vv:21", "🇯🇵 剣崎雌雄 (Kenzaki Mesuo) — Nam trưởng thành, đĩnh đạc & sắc bén", "male"),
    ("vv:11", "🇯🇵 玄野武宏 (Kurono Takehiro) — Nam trẻ sáng rõ, nhịp nhanh hiện đại", "male"),
    ("vv:30", "🇯🇵 No.7 (アナウンス) — Nữ phát thanh viên truyền hình chuẩn Nhật", "female"),
    ("vv:31", "🇯🇵 No.7 (読み聞かせ) — Nữ kể chuyện điện ảnh truyền cảm", "female"),
    ("vv:2", "🇯🇵 四国めたん (Shikoku Metan) — Nữ bình luận sắc sảo, rõ từng âm tiết", "female"),
    ("vv:14", "🇯🇵 冥鳴ひまり (Meimei Himari) — Nữ trầm dịu, chiều sâu cảm xúc", "female"),
    ("vv:8", "🇯🇵 春日部つむぎ (Kasukabe Tsumugi) — Nữ trẻ tự nhiên, gần gũi (Vlog / Đời thường)", "female"),
    ("vv:3", "🇯🇵 ずんだもん (Zundamon) — Giọng quốc dân YouTube Shorts / Giải thích Nhật Bản", "child"),
    ("vv:42", "🇯🇵 ちび式じい (Chibishiki Jii) — Ông lão Nhật Bản cổ kính", "male"),
]

ROLE_TO_VOICEVOX: Dict[str, str] = {
    "NAM_1": "vv:11",      # 玄野武宏 — Young male lead
    "NAM_2": "vv:13",      # 青山龍星 — Deep male 2
    "NAM_3": "vv:12",      # 白上虎太郎
    "NAM_TRUNG": "vv:21",  # 剣崎雌雄 — Mature male
    "ONG_LAO": "vv:42",    # ちび式じい — Elderly male
    "NU_1": "vv:2",        # 四国めたん — Young female lead
    "NU_2": "vv:8",        # 春日部つむぎ — Young female 2
    "NU_3": "vv:46",       # 小夜/SAYO
    "NU_TRUNG": "vv:30",   # No.7 アナウンス — Mature female
    "BA_LAO": "vv:14",     # 冥鳴ひまり — Calm mature female
    "TRE_1": "vv:3",       # ずんだもん — Child / lively character
    "SUB_1": "vv:13",      # 青山龍星 — Default narrator
}

SUPERTONIC_KO_PRESETS: List[Tuple[str, str, str]] = [
    ("st2:auto_roles", "🎭 Tự động phân vai Supertonic Hàn Quốc (10 giọng Nam M1–M5 & Nữ F1–F5)", "auto"),
    ("st2:M1", "🇰🇷 Supertone M1 — Nam Hàn trầm ấm điện ảnh #1 kênh 영화 리뷰 (Chuẩn G-Movie)", "male"),
    ("st2:M2", "🇰🇷 Supertone M2 — Nam Hàn trẻ trung, nhịp nhanh cuốn hút (Shorts / Hành động)", "male"),
    ("st2:M3", "🇰🇷 Supertone M3 — Nam Hàn chững chạc, thuyết minh & phân tích sâu", "male"),
    ("st2:M4", "🇰🇷 Supertone M4 — Nam Hàn tự nhiên, kể chuyện tâm lý / đời thường", "male"),
    ("st2:M5", "🇰🇷 Supertone M5 — Nam Hàn dày trầm, uy lực (Tội phạm / Giật gân / Lịch sử)", "male"),
    ("st2:F1", "🇰🇷 Supertone F1 — Nữ Hàn chuẩn Seoul, trong sáng & sắc nét (Đề xuất)", "female"),
    ("st2:F2", "🇰🇷 Supertone F2 — Nữ Hàn dịu dàng, kể chuyện cảm xúc / chữa lành", "female"),
    ("st2:F3", "🇰🇷 Supertone F3 — Nữ Hàn biên tập viên chuyên nghiệp, rõ chữ", "female"),
    ("st2:F4", "🇰🇷 Supertone F4 — Nữ Hàn trầm ấm, chín chắn (Phê bình / Tài liệu)", "female"),
    ("st2:F5", "🇰🇷 Supertone F5 — Nữ Hàn tươi sáng, hoạt bát (Hài hước / Giải trí)", "female"),
]

ROLE_TO_SUPERTONIC_KO: Dict[str, str] = {
    "NAM_1": "st2:M2",
    "NAM_2": "st2:M1",
    "NAM_3": "st2:M4",
    "NAM_TRUNG": "st2:M3",
    "ONG_LAO": "st2:M5",
    "NU_1": "st2:F1",
    "NU_2": "st2:F2",
    "NU_3": "st2:F5",
    "NU_TRUNG": "st2:F3",
    "BA_LAO": "st2:F4",
    "TRE_1": "st2:F5",
    "SUB_1": "st2:M1",
}


def is_voicevox_spec(voice_spec: str) -> bool:
    vid = (voice_spec or "").split("|", 1)[0].strip().lower()
    return vid.startswith("vv:")


def is_supertonic_spec(voice_spec: str) -> bool:
    vid = (voice_spec or "").split("|", 1)[0].strip().lower()
    return vid.startswith("st2:")


def is_native_jk_spec(voice_spec: str) -> bool:
    return is_voicevox_spec(voice_spec) or is_supertonic_spec(voice_spec)


def _ssl_ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return None


def _download_file_atomic(url: str, dest: Path, label: str = "", log: Optional[Callable[[str], None]] = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 64:
        return dest
    tmp = dest.with_suffix(dest.suffix + f".{os.getpid()}.part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) VideoDubber/4.3"})
    last_pct = -1
    try:
        with urllib.request.urlopen(req, timeout=90, context=_ssl_ctx()) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            got = 0
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if log and total > 4 * 1024 * 1024:
                        pct = int(got * 100 // total)
                        if pct >= last_pct + 25:
                            last_pct = pct
                            log(f"  ⬇ Đang tải {label or dest.name}: {pct}% ({got / 1e6:.1f}/{total / 1e6:.1f} MB)")
        os.replace(str(tmp), str(dest))
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return dest


def _resample_linear_f32(y: np.ndarray, sr_in: int, sr_out: int = SR_OUT) -> np.ndarray:
    if sr_in == sr_out or len(y) == 0:
        return y.astype(np.float32, copy=False)
    n_out = max(1, int(round(len(y) * float(sr_out) / float(sr_in))))
    x_old = np.linspace(0.0, 1.0, len(y), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, y.astype(np.float32)).astype(np.float32)


def _decode_wav_bytes_to_f32(wav_bytes: bytes) -> Tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    return arr, sr


# =============================================================================
# 2. 🇯🇵 VOICEVOX NATIVE JAPANESE ENGINE (HTTP 50021 + EMBEDDED voicevox_core 0.17.1)
# =============================================================================
_VV_CORE_WHL_URL = (
    "https://github.com/VOICEVOX/voicevox_core/releases/download/0.17.1/"
    "voicevox_core-0.17.1-cp310-abi3-win_amd64.whl"
)
_VV_ORT_DML_URL = (
    "https://github.com/VOICEVOX/onnxruntime-builder/releases/download/"
    "voicevox_onnxruntime-1.17.3/voicevox_onnxruntime-win-x64-dml-1.17.3.tgz"
)
_VV_OPENJTALK_URL = (
    "https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz"
)
_VV_VVM_BASE_URL = "https://github.com/VOICEVOX/voicevox_vvm/releases/download/0.17.1"

_VV_SYNTH_SINGLETON = None
_VV_LOADED_VVMS: set[str] = set()


def _try_voicevox_http_engine(
    text: str,
    style_id: int,
    speed_scale: float,
    pitch_hz: int,
    intonation_scale: float = 1.12,
    pre_phoneme_s: float = 0.06,
    post_phoneme_s: float = 0.10,
) -> Optional[np.ndarray]:
    """If the user has VOICEVOX Desktop/Engine running locally on port 50021, use it with 0 setup latency."""
    base = os.environ.get("VOICEVOX_ENGINE_URL", "http://127.0.0.1:50021").rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/version", timeout=0.45) as r:
            if r.status != 200:
                return None
        q_url = f"{base}/audio_query?speaker={int(style_id)}&text={urllib.parse.quote(text)}"
        req_q = urllib.request.Request(q_url, data=b"", method="POST")
        with urllib.request.urlopen(req_q, timeout=12) as rq:
            aq = json.loads(rq.read().decode("utf-8"))
        aq["speedScale"] = float(np.clip(speed_scale, 0.65, 1.65))
        aq["intonationScale"] = float(np.clip(intonation_scale, 0.70, 1.50))
        aq["prePhonemeLength"] = float(pre_phoneme_s)
        aq["postPhonemeLength"] = float(post_phoneme_s)
        if abs(pitch_hz) >= 2:
            aq["pitchScale"] = float(np.clip(pitch_hz * 0.0045, -0.12, 0.12))
        aq["outputSamplingRate"] = 48000
        req_s = urllib.request.Request(
            f"{base}/synthesis?speaker={int(style_id)}",
            data=json.dumps(aq).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_s, timeout=30) as rs:
            wav_bytes = rs.read()
        y, sr = _decode_wav_bytes_to_f32(wav_bytes)
        return _resample_linear_f32(y, sr, SR_OUT)
    except Exception:
        return None


def _ensure_voicevox_embedded_synthesizer(style_id: int, use_gpu: bool = True, log: Optional[Callable[[str], None]] = None):
    """Download on-demand & initialize embedded `voicevox_core 0.17.1` + DirectML ONNX Runtime + OpenJTalk + `.vvm`."""
    global _VV_SYNTH_SINGLETON
    with _VV_LOCK:
        VOICEVOX_DIR.mkdir(parents=True, exist_ok=True)
        site_dir = VOICEVOX_DIR / "site"
        ort_dir = VOICEVOX_DIR / "onnxruntime"
        dict_root = VOICEVOX_DIR / "dict"
        dict_dir = dict_root / "open_jtalk_dic_utf_8-1.11"
        vvm_dir = VOICEVOX_DIR / "vvms"
        vvm_dir.mkdir(parents=True, exist_ok=True)

        # 1. Extract voicevox_core cp310-abi3 wheel into site_dir (works in both venv & frozen VideoDubber.exe!)
        if not (site_dir / "voicevox_core").is_dir():
            if log:
                log("🇯🇵 Lần đầu kích hoạt giọng Nhật VOICEVOX: đang tải nhân VOICEVOX Core ONNX (~34 MB)...")
            whl_p = _download_file_atomic(_VV_CORE_WHL_URL, VOICEVOX_DIR / "voicevox_core.whl", "VOICEVOX Core", log=log)
            site_tmp = VOICEVOX_DIR / "site_tmp"
            if site_tmp.exists():
                shutil.rmtree(site_tmp, ignore_errors=True)
            with zipfile.ZipFile(whl_p, "r") as zf:
                zf.extractall(site_tmp)
            if site_dir.exists():
                shutil.rmtree(site_dir, ignore_errors=True)
            site_tmp.rename(site_dir)

        # 2. Extract VOICEVOX DirectML/CPU ONNX Runtime DLL
        ort_dlls = list(ort_dir.rglob("*.dll")) if ort_dir.exists() else []
        if not ort_dlls:
            tgz_p = _download_file_atomic(_VV_ORT_DML_URL, VOICEVOX_DIR / "vv_ort_dml.tgz", "VOICEVOX DirectML Runtime", log=log)
            ort_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tgz_p, "r:gz") as tf:
                tf.extractall(ort_dir)
            ort_dlls = list(ort_dir.rglob("*.dll"))
        if not ort_dlls:
            raise RuntimeError("Không tìm thấy thư viện ONNX Runtime cho VOICEVOX.")
        # Pick primary voicevox_onnxruntime.dll or onnxruntime.dll
        ort_dll = next((p for p in ort_dlls if "onnxruntime" in p.name.lower()), ort_dlls[0])

        # 3. Extract Open JTalk UTF-8 Japanese Accent Dictionary
        if not (dict_dir / "sys.dic").is_file():
            oj_p = _download_file_atomic(_VV_OPENJTALK_URL, VOICEVOX_DIR / "open_jtalk_dic.tar.gz", "Từ điển ngữ điệu Nhật OpenJTalk", log=log)
            dict_root.mkdir(parents=True, exist_ok=True)
            with tarfile.open(oj_p, "r:gz") as tf:
                tf.extractall(dict_root)

        # 4. Register DLL & Python module paths
        site_str = str(site_dir)
        if site_str not in sys.path:
            sys.path.insert(0, site_str)
        if hasattr(os, "add_dll_directory"):
            for d_cand in {ort_dll.parent, site_dir / "voicevox_core"}:
                if d_cand.is_dir():
                    try:
                        os.add_dll_directory(str(d_cand))
                    except OSError:
                        pass

        from voicevox_core.blocking import Onnxruntime, OpenJtalk, Synthesizer, VoiceModelFile  # type: ignore

        if _VV_SYNTH_SINGLETON is None:
            ort_inst = Onnxruntime.load_once(filename=str(ort_dll))
            accel = "AUTO" if use_gpu else "CPU"
            _VV_SYNTH_SINGLETON = Synthesizer(
                ort_inst,
                OpenJtalk(str(dict_dir)),
                acceleration_mode=accel,
                cpu_num_threads=max(2, min(8, os.cpu_count() or 4)),
            )

        # 5. Ensure the required `.vvm` voice file for `style_id` is downloaded & loaded
        vvm_name = VOICEVOX_STYLE_TO_VVM.get(int(style_id), "15.vvm")
        if vvm_name not in _VV_LOADED_VVMS:
            vvm_path = vvm_dir / vvm_name
            if not vvm_path.is_file():
                if log:
                    log(f"🇯🇵 Đang tải gói giọng nhân vật Nhật Bản VOICEVOX ({vvm_name} ~60 MB, chỉ tải 1 lần)...")
                _download_file_atomic(f"{_VV_VVM_BASE_URL}/{vvm_name}", vvm_path, f"VOICEVOX {vvm_name}", log=log)
            with VoiceModelFile.open(str(vvm_path)) as vmodel:
                _VV_SYNTH_SINGLETON.load_voice_model(vmodel)
            _VV_LOADED_VVMS.add(vvm_name)

        return _VV_SYNTH_SINGLETON


def _split_ja_clauses(text: str, max_chars: int = 95) -> List[str]:
    s = tts.sanitize_tts_text(text)
    if not s:
        return []
    raw_parts = re.split(r"(?<=[。！？!?\n])", s)
    out: List[str] = []
    cur = ""
    for p in raw_parts:
        p = p.strip()
        if not p:
            continue
        if len(cur) + len(p) <= max_chars:
            cur += p
        else:
            if cur:
                out.append(cur)
            if len(p) <= max_chars:
                cur = p
            else:
                # Sub-split long Japanese clause on読点 (、)
                sub_parts = re.split(r"(?<=[、,])", p)
                for sp in sub_parts:
                    sp = sp.strip()
                    if not sp:
                        continue
                    if len(cur) + len(sp) <= max_chars:
                        cur += sp
                    else:
                        if cur:
                            out.append(cur)
                        cur = sp
    if cur:
        out.append(cur)
    return out


def synthesize_voicevox_f32(
    text: str,
    style_id: int = 13,
    speech_speed: float = 1.0,
    pitch_hz: int = 0,
    emotion: str = "auto",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
) -> np.ndarray:
    """Synthesize expressive Japanese speech (`SR_OUT = 44100` float32 mono) via VOICEVOX
    with automatic character emotion style-ID switching & mora intonation sculpting."""
    clauses = _split_ja_clauses(text, max_chars=92)
    if not clauses:
        return np.zeros(0, dtype=np.float32)

    spd = float(np.clip(speech_speed, 0.70, 1.55))
    parts: List[np.ndarray] = []
    clause_emos = [emotion_director.detect_line_emotion(cl, explicit_emotion=emotion) for cl in clauses]

    # Probe if external local VOICEVOX Engine (port 50021) responds on clause 0
    s0, in0, sm0, pr0, po0 = emotion_director.resolve_voicevox_emotion_params(style_id, clause_emos[0])
    use_http = _try_voicevox_http_engine(clauses[0], s0, spd * sm0, pitch_hz, in0, pr0, po0)
    if use_http is not None and len(use_http) > 64:
        parts.append(emotion_director.apply_studio_vocal_warmth(tts._trim_silence(use_http), emotion=clause_emos[0], sr=SR_OUT))
        for idx_c in range(1, len(clauses)):
            cl, cl_emo = clauses[idx_c], clause_emos[idx_c]
            si, ini, smi, pri, poi = emotion_director.resolve_voicevox_emotion_params(style_id, cl_emo)
            y_i = _try_voicevox_http_engine(cl, si, spd * smi, pitch_hz, ini, pri, poi)
            if y_i is not None and len(y_i) > 64:
                parts.append(emotion_director.compute_dynamic_pause_samples(clauses[idx_c - 1], next_emotion=cl_emo, sr=SR_OUT))
                parts.append(emotion_director.apply_studio_vocal_warmth(tts._trim_silence(y_i), emotion=cl_emo, sr=SR_OUT))
    else:
        synth = _ensure_voicevox_embedded_synthesizer(style_id=style_id, use_gpu=use_gpu, log=log)
        for idx_c, (cl, cl_emo) in enumerate(zip(clauses, clause_emos)):
            eff_sid, inton, sp_mul, pre_p, post_p = emotion_director.resolve_voicevox_emotion_params(style_id, cl_emo)
            # Ensure target VVM is loaded (for same-VVM styles like 青山龍星 13/81/84/85/86, 0 extra load!)
            _ensure_voicevox_embedded_synthesizer(style_id=eff_sid, use_gpu=use_gpu, log=None)
            with _VV_LOCK:
                aq = synth.create_audio_query(cl, int(eff_sid))
                aq.speed_scale = float(np.clip(spd * sp_mul, 0.68, 1.55))
                aq.intonation_scale = float(inton)
                aq.pre_phoneme_length = float(pre_p)
                aq.post_phoneme_length = float(post_p)
                if abs(pitch_hz) >= 2:
                    aq.pitch_scale = float(np.clip(pitch_hz * 0.0045, -0.12, 0.12))
                wav_bytes = synth.synthesis(aq, int(eff_sid))
            y_i, sr_i = _decode_wav_bytes_to_f32(wav_bytes)
            y_i = _resample_linear_f32(y_i, sr_i, SR_OUT)
            y_i = tts._trim_silence(y_i)
            if len(y_i) > 64:
                if parts:
                    parts.append(emotion_director.compute_dynamic_pause_samples(clauses[idx_c - 1], next_emotion=cl_emo, sr=SR_OUT))
                parts.append(emotion_director.apply_studio_vocal_warmth(y_i, emotion=cl_emo, sr=SR_OUT))

    if not parts:
        return np.zeros(0, dtype=np.float32)
    full = np.concatenate(parts)
    return tts.normalize_narrator_loudness(full, target_rms=0.195)


# =============================================================================
# 3. 🇰🇷 SUPERTONE SUPERTONIC-2 NATIVE KOREAN ENGINE (PURE ONNX 44.1 kHz)
# =============================================================================
_ST2_REV = "75e6727618a02f323c720cba9478152d4bc16ca4"
_ST2_HF_BASE = f"https://huggingface.co/Supertone/supertonic-2/resolve/{_ST2_REV}"
_ST2_CORE_FILES = [
    ("onnx/tts.json", "Cấu hình Supertonic-2"),
    ("onnx/unicode_indexer.json", "Bộ mã âm vị Hàn Quốc Hangul"),
    ("onnx/duration_predictor.onnx", "Supertonic-2 Duration Predictor (1.5 MB)"),
    ("onnx/text_encoder.onnx", "Supertonic-2 Text Encoder (27 MB)"),
    ("onnx/vector_estimator.onnx", "Supertonic-2 Acoustic Diffusion (132 MB)"),
    ("onnx/vocoder.onnx", "Supertonic-2 44.1kHz Studio Vocoder (101 MB)"),
]
_ST2_VOICES = ("M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5")

_ST2_ENGINE_CACHE: Optional[dict] = None

_ST_SYM_MAP = {
    "\u2013": "-", "\u2011": "-", "\u2014": "-", "\u00af": " ", "_": " ",
    "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'", "\u00b4": "'", "`": "'",
    "[": " ", "]": " ", "|": " ", "/": " ", "#": " ", "→": " ", "←": " ",
}
_ST_END_PUNCT_RE = re.compile(r"[.!?;:,'\"')\]}…。」』】〉》›»]$")


def _ensure_supertonic2_engine(voice_name: str = "M1", use_gpu: bool = True, log: Optional[Callable[[str], None]] = None) -> dict:
    """Download on-demand & load Supertone Supertonic-2 44.1kHz ONNX sessions + voice style vectors."""
    global _ST2_ENGINE_CACHE
    v_clean = voice_name.strip().upper()
    if v_clean not in _ST2_VOICES:
        v_clean = "M1"

    with _ST_LOCK:
        SUPERTONIC2_DIR.mkdir(parents=True, exist_ok=True)
        missing_core = [rel for rel, _ in _ST2_CORE_FILES if not (SUPERTONIC2_DIR / rel).is_file()]
        if missing_core and log:
            log("🇰🇷 Lần đầu kích hoạt giọng Hàn Quốc Supertone Supertonic-2: đang tải gói ONNX 44.1kHz (~263 MB, chỉ tải 1 lần)...")
        for rel, desc in _ST2_CORE_FILES:
            dest = SUPERTONIC2_DIR / rel
            if not dest.is_file():
                _download_file_atomic(f"{_ST2_HF_BASE}/{rel}", dest, desc, log=log)

        v_rel = f"voice_styles/{v_clean}.json"
        v_dest = SUPERTONIC2_DIR / v_rel
        if not v_dest.is_file():
            _download_file_atomic(f"{_ST2_HF_BASE}/{v_rel}", v_dest, f"Giọng Hàn {v_clean}", log=log)

        if _ST2_ENGINE_CACHE is None:
            import onnxruntime as ort

            cfgs = json.loads((SUPERTONIC2_DIR / "onnx/tts.json").read_text(encoding="utf-8"))
            indexer = json.loads((SUPERTONIC2_DIR / "onnx/unicode_indexer.json").read_text(encoding="utf-8"))

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = max(2, min(8, os.cpu_count() or 4))

            # Determine providers: prefer CPUExecutionProvider for tiny latency-bound sequential steps unless CUDA/DML cleanly supports all ops
            provs = ["CPUExecutionProvider"]
            if use_gpu:
                try:
                    from . import gpu_accel
                    cand_p = gpu_accel.get_ort_gpu_providers(use_gpu=True)
                    avail = ort.get_available_providers()
                    provs = [p for p in cand_p if p in avail] or ["CPUExecutionProvider"]
                    if "CPUExecutionProvider" not in provs:
                        provs.append("CPUExecutionProvider")
                except Exception:
                    provs = ["CPUExecutionProvider"]

            def _mk_sess(rel_p: str):
                p_str = str(SUPERTONIC2_DIR / rel_p)
                try:
                    return ort.InferenceSession(p_str, sess_options=opts, providers=provs)
                except Exception:
                    return ort.InferenceSession(p_str, sess_options=opts, providers=["CPUExecutionProvider"])

            _ST2_ENGINE_CACHE = {
                "cfgs": cfgs,
                "indexer": indexer,
                "dp_ort": _mk_sess("onnx/duration_predictor.onnx"),
                "te_ort": _mk_sess("onnx/text_encoder.onnx"),
                "ve_ort": _mk_sess("onnx/vector_estimator.onnx"),
                "voc_ort": _mk_sess("onnx/vocoder.onnx"),
                "styles": {},
            }

        if v_clean not in _ST2_ENGINE_CACHE["styles"]:
            s_json = json.loads(v_dest.read_text(encoding="utf-8"))
            ttl = np.array(s_json["style_ttl"]["data"], dtype=np.float32).reshape(*s_json["style_ttl"]["dims"])
            dp = np.array(s_json["style_dp"]["data"], dtype=np.float32).reshape(*s_json["style_dp"]["dims"])
            _ST2_ENGINE_CACHE["styles"][v_clean] = (ttl, dp)

        return _ST2_ENGINE_CACHE


def _preprocess_supertonic_text(raw_text: str, indexer: list, lang: str = "ko") -> str:
    s = tts.sanitize_tts_text(raw_text)
    if not s:
        return ""
    try:
        s = _uni_normalize("NFKD", s)
    except Exception:
        pass
    for old, new in _ST_SYM_MAP.items():
        s = s.replace(old, new)
    # Keep only characters supported by Supertonic's unicode_indexer so synthesis NEVER crashes on rare symbols!
    max_idx = len(indexer)
    filtered_chars = []
    for ch in s:
        code = ord(ch)
        if 0 <= code < max_idx and indexer[code] != -1:
            filtered_chars.append(ch)
        elif ch.isspace():
            filtered_chars.append(" ")
    s = re.sub(r"\s+", " ", "".join(filtered_chars)).strip()
    if not s:
        return ""
    if not _ST_END_PUNCT_RE.search(s):
        s += "."
    eff_lang = lang if lang in ("ko", "en", "es", "pt", "fr") else "ko"
    return f"<{eff_lang}>{s}</{eff_lang}>"


def _split_ko_clauses(text: str, max_chars: int = 108) -> List[str]:
    s = tts.sanitize_tts_text(text)
    if not s:
        return []
    raw_parts = re.split(r"(?<=[.!?。！？\n])\s*", s)
    out: List[str] = []
    cur = ""
    for p in raw_parts:
        p = p.strip()
        if not p:
            continue
        if len(cur) + len(p) + 1 <= max_chars:
            cur = f"{cur} {p}".strip() if cur else p
        else:
            if cur:
                out.append(cur)
            if len(p) <= max_chars:
                cur = p
            else:
                sub_p = re.split(r"(?<=[,，])\s*", p)
                for sp in sub_p:
                    sp = sp.strip()
                    if not sp:
                        continue
                    if len(cur) + len(sp) + 1 <= max_chars:
                        cur = f"{cur} {sp}".strip() if cur else sp
                    else:
                        if cur:
                            out.append(cur)
                        # Hard-slice on whitespace if single unpunctuated clause > max_chars
                        if len(sp) > max_chars:
                            words = sp.split()
                            w_cur = ""
                            for w in words:
                                if len(w_cur) + len(w) + 1 <= max_chars:
                                    w_cur = f"{w_cur} {w}".strip() if w_cur else w
                                else:
                                    if w_cur:
                                        out.append(w_cur)
                                    w_cur = w[:max_chars]
                            cur = w_cur
                        else:
                            cur = sp
    if cur:
        out.append(cur)
    return out


def synthesize_supertonic_ko_f32(
    text: str,
    voice_name: str = "M1",
    speech_speed: float = 1.0,
    pitch_hz: int = 0,
    emotion: str = "auto",
    total_steps: int = 12,
    lang: str = "ko",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
) -> np.ndarray:
    """Synthesize expressive studio 44.1kHz Korean speech via Supertone Supertonic-2 ONNX
    with latent style-vector emotional micro-blending & dynamic conversational cadence."""
    v_clean = (voice_name or "M1").strip().upper()
    if v_clean not in _ST2_VOICES:
        v_clean = "M1"
    is_female = v_clean.startswith("F")
    eng = _ensure_supertonic2_engine(voice_name=v_clean, use_gpu=use_gpu, log=log)

    clauses = _split_ko_clauses(text, max_chars=104)
    if not clauses:
        return np.zeros(0, dtype=np.float32)

    cfgs = eng["cfgs"]
    indexer = eng["indexer"]
    sr_model = int(cfgs["ae"]["sample_rate"])
    base_chunk = int(cfgs["ae"]["base_chunk_size"])
    comp_factor = int(cfgs["ttl"]["chunk_compress_factor"])
    ldim = int(cfgs["ttl"]["latent_dim"])
    base_ttl, base_dp = eng["styles"][v_clean]

    spd = float(np.clip(speech_speed * 1.02, 0.72, 1.85))
    steps = max(6, min(20, int(total_steps or 12)))

    parts: List[np.ndarray] = []
    rng = np.random.RandomState(42)
    clause_emos = [emotion_director.detect_line_emotion(cl, explicit_emotion=emotion) for cl in clauses]

    for idx_c, (cl, cl_emo) in enumerate(zip(clauses, clause_emos)):
        prep = _preprocess_supertonic_text(cl, indexer, lang=lang)
        if not prep:
            continue

        # Subtle latent emotional color blend (keeps >=80% primary speaker identity while shifting vocal energy!)
        partner_v, alpha, emo_sp_mul = emotion_director.SUPERTONIC_EMOTION_BLEND.get(
            (is_female, cl_emo), (v_clean, 0.0, 1.0)
        )
        if alpha > 0.01 and partner_v != v_clean:
            _ensure_supertonic2_engine(voice_name=partner_v, use_gpu=use_gpu, log=None)
            p_ttl, p_dp = eng["styles"][partner_v]
            style_ttl = ((1.0 - alpha) * base_ttl + alpha * p_ttl).astype(np.float32)
            style_dp = ((1.0 - alpha) * base_dp + alpha * p_dp).astype(np.float32)
        else:
            style_ttl, style_dp = base_ttl, base_dp

        eff_spd = float(np.clip(spd * emo_sp_mul, 0.72, 1.85))
        u_vals = [ord(c) for c in prep]
        ids_arr = np.array([[indexer[v] for v in u_vals]], dtype=np.int64)
        t_len = np.array([len(u_vals)], dtype=np.int64)
        t_mask = (np.arange(0, len(u_vals)) < t_len[:, None]).astype(np.float32).reshape(1, 1, len(u_vals))

        with _ST_LOCK:
            dur_onnx, *_ = eng["dp_ort"].run(
                None, {"text_ids": ids_arr, "style_dp": style_dp, "text_mask": t_mask}
            )
            dur_onnx = np.maximum(0.18, dur_onnx / eff_spd)
            text_emb, *_ = eng["te_ort"].run(
                None, {"text_ids": ids_arr, "style_ttl": style_ttl, "text_mask": t_mask}
            )

            wav_len = int(round(float(dur_onnx.max()) * sr_model))
            chunk_sz = base_chunk * comp_factor
            lat_len = max(1, (wav_len + chunk_sz - 1) // chunk_sz)
            lat_mask = np.ones((1, 1, lat_len), dtype=np.float32)
            xt = rng.randn(1, ldim * comp_factor, lat_len).astype(np.float32) * lat_mask

            tot_np = np.array([steps], dtype=np.float32)
            for st_i in range(steps):
                cur_np = np.array([st_i], dtype=np.float32)
                xt, *_ = eng["ve_ort"].run(
                    None,
                    {
                        "noisy_latent": xt,
                        "text_emb": text_emb,
                        "style_ttl": style_ttl,
                        "text_mask": t_mask,
                        "latent_mask": lat_mask,
                        "current_step": cur_np,
                        "total_step": tot_np,
                    },
                )
            wav_out, *_ = eng["voc_ort"].run(None, {"latent": xt})

        y_i = np.asarray(wav_out, dtype=np.float32).squeeze()
        if y_i.ndim > 1:
            y_i = y_i[0]
        exact_n = min(len(y_i), int(round(float(dur_onnx.reshape(-1)[0]) * sr_model)))
        if exact_n > 64:
            y_i = y_i[:exact_n]
        y_i = _resample_linear_f32(y_i, sr_model, SR_OUT)
        if abs(pitch_hz) >= 2:
            y_i = tts._apply_age_timbre_shift(y_i, f"{pitch_hz:+d}Hz")
        y_i = tts._trim_silence(y_i)
        if len(y_i) > 64:
            if parts:
                parts.append(emotion_director.compute_dynamic_pause_samples(clauses[idx_c - 1], next_emotion=cl_emo, sr=SR_OUT))
            parts.append(emotion_director.apply_studio_vocal_warmth(y_i, emotion=cl_emo, sr=SR_OUT))

    if not parts:
        return np.zeros(0, dtype=np.float32)
    full = np.concatenate(parts)
    return tts.normalize_narrator_loudness(full, target_rms=0.195)


# =============================================================================
# 4. UNIFIED FILE & FULL-TRACK ADAPTERS FOR DUBBING, PREVIEW & REVIEW STUDIO
# =============================================================================
def resolve_role_to_native_spec(engine_mode: str, preset_spec: str, role_id: str, gender: str = "") -> str:
    """Resolve a 7-age character role (`NAM_1`, `NU_1`, `ONG_LAO`...) to a concrete `vv:<id>` or `st2:<id>`."""
    p = (preset_spec or "").strip()
    r = (role_id or "").strip().upper()
    g = (gender or "").strip().lower()

    if engine_mode == "voicevox" or p.lower().startswith("vv:"):
        if p and p.lower() != "vv:auto_roles":
            return p
        if r in ROLE_TO_VOICEVOX:
            return ROLE_TO_VOICEVOX[r]
        if g == "female":
            return "vv:2"
        if g == "child":
            return "vv:3"
        return "vv:13"

    # Korean Supertonic-2
    if p and p.lower() != "st2:auto_roles":
        return p if p.lower().startswith("st2:") else f"st2:{p}"
    if r in ROLE_TO_SUPERTONIC_KO:
        return ROLE_TO_SUPERTONIC_KO[r]
    if g == "female":
        return "st2:F1"
    return "st2:M1"


def synthesize_native_jk_f32(
    voice_spec: str,
    text: str,
    speech_speed: float = 1.0,
    pitch_hz: int = 0,
    emotion: str = "auto",
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
) -> np.ndarray:
    """Unified dispatcher accepting `vv:<style_id>` or `st2:<M1..M5|F1..F5>` (with optional `|+5Hz` pitch suffix)."""
    vid, spec_pitch = tts.decode_voice_spec(voice_spec)
    eff_pitch = int(pitch_hz or 0)
    if spec_pitch and spec_pitch != "+0Hz":
        m = re.search(r"([+-]?\d+)", spec_pitch)
        if m:
            eff_pitch += int(m.group(1))

    low = vid.lower()
    if low.startswith("vv:"):
        raw_id = vid.split(":", 1)[1].strip()
        style_id = int(raw_id) if raw_id.isdigit() else 13
        return synthesize_voicevox_f32(
            text=text, style_id=style_id, speech_speed=speech_speed, pitch_hz=eff_pitch, emotion=emotion, use_gpu=use_gpu, log=log
        )
    if low.startswith("st2:"):
        v_nm = vid.split(":", 1)[1].strip().upper()
        if v_nm == "AUTO_ROLES":
            v_nm = "M1"
        return synthesize_supertonic_ko_f32(
            text=text, voice_name=v_nm, speech_speed=speech_speed, pitch_hz=eff_pitch, emotion=emotion, use_gpu=use_gpu, log=log
        )
    raise ValueError(f"Không nhận diện được mã giọng Nhật/Hàn: {voice_spec}")


def synthesize_native_jk_wav(
    voice_spec: str,
    text: str,
    out_wav: str,
    speech_speed: float = 1.0,
    pitch_hz: int = 0,
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    emotion: str = "auto",
) -> str:
    y = synthesize_native_jk_f32(
        voice_spec=voice_spec,
        text=text,
        speech_speed=speech_speed,
        pitch_hz=pitch_hz,
        emotion=emotion,
        use_gpu=use_gpu,
        log=log,
    )
    if len(y) == 0:
        raise RuntimeError("Không tạo được âm thanh giọng bản xứ (văn bản rỗng).")
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    media.save_wav(out_wav, y[None, :], SR_OUT)
    return out_wav


def synthesize_native_jk_track(
    segments: list[dict],
    total_duration: float,
    cache_dir: str,
    engine_mode: str = "voicevox",   # "voicevox" | "supertonic_ko"
    preset_spec: str = "vv:auto_roles",
    diarization_mode: str = "auto_multi",
    max_speedup: float = 1.32,
    min_gap_ms: int = 220,
    speech_speed: float = 1.0,
    pitch_hz: int = 0,
    use_gpu: bool = True,
    log: Callable[[str], None] = print,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[np.ndarray, list]:
    """Full multi-character timeline synthesis for Tab 1 & Batch Dubbing using VOICEVOX (JP) or Supertonic-2 (KR)."""
    os.makedirs(cache_dir, exist_ok=True)
    active_pairs = [
        (idx, s) for idx, s in enumerate(segments)
        if tts.sanitize_tts_text(s.get("translation") or s.get("text") or "")
    ]
    n_total = int((total_duration + 2.5) * SR_OUT)
    if not active_pairs:
        return np.zeros(n_total, np.float32), []

    segs = [s for _, s in active_pairs]
    base_sp = float(np.clip(speech_speed, 0.70, 1.50))
    eff_ceil = max(float(max_speedup), base_sp)
    eng_label = "🇯🇵 VOICEVOX Native ONNX" if engine_mode == "voicevox" else "🇰🇷 Supertone Supertonic-2 ONNX"
    log(f"🎙 Đang tạo giọng bản xứ cho {len(segs)} câu thoại bằng {eng_label}...")

    audios: List[np.ndarray] = []
    chosen_specs: List[str] = []

    for i, s in enumerate(segs):
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy")
        txt = tts.sanitize_tts_text(s.get("translation") or s.get("text") or "")
        role_id = str(s.get("speaker") or s.get("role") or "")
        gender = str(s.get("gender") or "")
        if diarization_mode == "force_male":
            v_spec = "vv:13" if engine_mode == "voicevox" else "st2:M1"
        elif diarization_mode == "force_female":
            v_spec = "vv:2" if engine_mode == "voicevox" else "st2:F1"
        elif diarization_mode in ("custom_fixed", "single_auto") and not preset_spec.endswith("auto_roles"):
            v_spec = preset_spec
        else:
            v_spec = resolve_role_to_native_spec(engine_mode, preset_spec, role_id, gender=gender)
        chosen_specs.append(v_spec)
        s["voice"] = v_spec

        h = hashlib.md5(f"njk1|{v_spec}|{base_sp:.2f}|{pitch_hz}|{txt}".encode("utf-8")).hexdigest()[:16]
        c_wav = os.path.join(cache_dir, f"njk_{h}.wav")
        if os.path.isfile(c_wav) and os.path.getsize(c_wav) > 256:
            y_i = media.load_audio(c_wav, SR_OUT, 1)[0]
        else:
            y_i = synthesize_native_jk_f32(
                voice_spec=v_spec,
                text=txt,
                speech_speed=base_sp,
                pitch_hz=pitch_hz,
                use_gpu=use_gpu,
                log=log if i == 0 else None,
            )
            if len(y_i) > 64:
                media.save_wav(c_wav, y_i[None, :], SR_OUT)
        audios.append(y_i)
        if progress:
            progress(0.65 * ((i + 1) / len(segs)))

    nat_durs = [len(y) / SR_OUT for y in audios]
    budgets = tts.compute_elastic_budgets(segs, nat_durs, total_duration, min_gap_ms=min_gap_ms)

    speeds: List[float] = []
    for i, s in enumerate(segs):
        need = (nat_durs[i] / max(0.22, budgets[i])) if nat_durs[i] > 0 else 1.0
        speeds.append(need * base_sp)
        if nat_durs[i] > 0 and need > 1.06:
            sp2 = min(base_sp * need * 1.02, eff_ceil)
            if sp2 > base_sp + 0.04:
                factor = float(np.clip(sp2 / base_sp, 1.02, 1.42))
                audios[i] = tts._atempo(audios[i], factor)

    track, info = tts.place_audios_on_track(segs, audios, speeds, total_duration, min_gap_ms=min_gap_ms)
    if progress:
        progress(1.0)
    return track, info
