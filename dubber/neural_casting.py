"""Ultra-Lightweight Audio-Visual Neural Character & Age-Gender Casting Engine (v3.4).

Combines 5 compact CPU-ONNX models (~47 MB total, 0 MB GPU VRAM) with acoustic & script context:
1. `pyannote_seg_int8.onnx` (1.5 MB) — sub-second speaker turn change detection for word-boundary splitting.
2. `campplus.onnx` (27.0 MB, 3D-Speaker CAM++ 200k speakers) — 192-D biometric voiceprint clustering.
3. `ecapa_gender_q8.onnx` (15.0 MB, ECAPA-TDNN 1024-ch) — vocal-tract neural gender classification (immune to pitch overlap).
4. `det_500m.onnx` (2.4 MB, InsightFace SCRFD) — 5-landmark face & mouth localization on active video frames.
5. `genderage.onnx` (1.3 MB, InsightFace) — visual face age (0..100) + gender on lip-moving active speaker.

Accurately assigns every dialogue line to its matching age & gender role:
- `TRE_1`     : 🧒 Trẻ em (< 13 tuổi)
- `NAM_1..3`  : 👨 Nam trẻ (14–38 tuổi)
- `NAM_TRUNG` : 🧔 Nam trung niên (39–58 tuổi)
- `ONG_LAO`   : 👴 Ông lão (>= 59 tuổi)
- `NU_1..3`   : 👩 Nữ trẻ (14–38 tuổi)
- `NU_TRUNG`  : 👩‍💼 Nữ trung niên (39–58 tuổi)
- `BA_LAO`    : 👵 Bà lão (>= 59 tuổi)
"""
from __future__ import annotations

import os
import re
import sys
import tarfile
import threading
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

_SESSION_LOCK = threading.Lock()
_ONNX_SESSIONS: Dict[str, object] = {}
_MEL_FB_80: Optional[np.ndarray] = None
_SCRFD_ANCHORS_640: Dict[int, np.ndarray] = {}

_MODEL_URLS: Dict[str, str] = {
    "det_500m.onnx": (
        "https://github.com/yakhyo/facial-analysis/releases/download/v0.0.1/det_500m.onnx"
    ),
    "genderage.onnx": (
        "https://github.com/yakhyo/facial-analysis/releases/download/v0.0.1/genderage.onnx"
    ),
    "campplus.onnx": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
        "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
    ),
    "ecapa_gender_q8.onnx": (
        "https://huggingface.co/Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8/resolve/main/"
        "onnx/model_quantized.onnx"
    ),
    "pyannote_seg_int8.onnx": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
        "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
    ),
}

# Explicit kinship / self-address cues across CN / EN / JP / KR / VI
_ELDERLY_SELF_RE = re.compile(
    r"(老夫|老朽|老身|老头子|老婆子|哀家|老衲|老道|ta đã già|lão phu|lão thân|bà đã già|ông đã già)",
    re.IGNORECASE,
)
_GRANDPA_CALL_RE = re.compile(
    r"(爷爷|外公|姥爷|大爷|老爷子|\bgrandpa\b|\bgrandfather\b|\bgramps\b|おじいちゃん|おじいさん|할아버지|\bông nội\b|\bông ngoại\b|\bông ơi\b|\bcụ ông\b)",
    re.IGNORECASE,
)
_GRANDMA_CALL_RE = re.compile(
    r"(奶奶|外婆|姥姥|老太太|老夫人|\bgrandma\b|\bgrandmother\b|\bgranny\b|おばあちゃん|おばあさん|할머니|\bbà nội\b|\bbà ngoại\b|\bbà ơi\b|\bcụ bà\b)",
    re.IGNORECASE,
)
_CHILD_CALL_RE = re.compile(
    r"(小朋友|小家伙|乖孩子|好孩子|\bkiddo\b|\blittle boy\b|\blittle girl\b|坊や|お嬢ちゃん|꼬마야|\bcháu ngoan\b|\bbé ngoan\b)",
    re.IGNORECASE,
)
_PARENT_CALL_BY_CHILD_RE = re.compile(
    r"(爸爸|妈妈|爹爹|娘亲|\bmommy\b|\bdaddy\b|\bmama\b|\bpapa\b|パパ|ママ|엄마|아빠|\bmẹ ơi\b|\bbố ơi\b|\bba ơi\b)",
    re.IGNORECASE,
)


# =============================================================================
# 1. CACHE-FIRST ONNX MODEL LOADER (0 MB GPU VRAM, THREAD-SAFE)
# =============================================================================
def _candidate_model_dirs() -> List[Path]:
    dirs: List[Path] = []
    if getattr(sys, "frozen", False):
        exe_d = Path(sys.executable).resolve().parent
        dirs.append(exe_d / "models" / "onnx_casting")
        dirs.append(exe_d / "_internal" / "models" / "onnx_casting")
    repo_d = Path(__file__).resolve().parent.parent / "models" / "onnx_casting"
    dirs.append(repo_d)
    appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    dirs.append(appdata / "VideoDubber" / "models" / "onnx_casting")
    return dirs


def _resolve_or_download_onnx(filename: str, log: Optional[Callable[[str], None]] = None) -> Optional[Path]:
    for d in _candidate_model_dirs():
        p = d / filename
        if p.is_file() and p.stat().st_size > 10_000:
            return p

    url = _MODEL_URLS.get(filename)
    if not url:
        return None

    cache_dir = _candidate_model_dirs()[-1]
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / filename
    tmp = cache_dir / f"{filename}.{os.getpid()}.tmp"
    try:
        if log:
            log(f"  ⬇ Đang tải mô hình phân vai siêu nhẹ {filename} (chỉ tải 1 lần đầu)...")
        req = urllib.request.Request(url, headers={"User-Agent": "VideoDubber-Studio/3.4"})
        with urllib.request.urlopen(req, timeout=35) as resp:
            raw = resp.read()
        if url.endswith(".tar.bz2"):
            tmp_bz = cache_dir / f"seg_{os.getpid()}.tar.bz2"
            tmp_bz.write_bytes(raw)
            try:
                with tarfile.open(tmp_bz, "r:bz2") as tf:
                    for m in tf.getmembers():
                        if m.name.endswith("model.int8.onnx"):
                            fobj = tf.extractfile(m)
                            if fobj is not None:
                                tmp.write_bytes(fobj.read())
                                break
            finally:
                tmp_bz.unlink(missing_ok=True)
        else:
            tmp.write_bytes(raw)

        if tmp.is_file() and tmp.stat().st_size > 10_000:
            os.replace(tmp, dst)
            return dst
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
    return None


def _get_onnx_session(filename: str, log: Optional[Callable[[str], None]] = None):
    if filename in _ONNX_SESSIONS:
        return _ONNX_SESSIONS[filename]
    with _SESSION_LOCK:
        if filename in _ONNX_SESSIONS:
            return _ONNX_SESSIONS[filename]
        p = _resolve_or_download_onnx(filename, log=log)
        if p is None:
            return None
        try:
            from . import gpu_accel
            from .hw_profile import get_hw_profile
            gpu_accel.activate_cached_directml_ort()
            import onnxruntime as ort

            prof = get_hw_profile()
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            if prof.low_cpu_mode:
                opts.intra_op_num_threads = max(1, min(2, prof.cpu_threads - 1))
            else:
                opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 4) // 2))
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # Use CUDAExecutionProvider when available (0.05ms launch overhead); for tiny <27MB / INT8 casting models
            # on DirectML, CPU AVX2 is 3x-7x faster than DX12 command-fence roundtrips while capped to <=2 threads!
            avail = ort.get_available_providers()
            is_int8 = "q8" in filename or "int8" in filename
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ("CUDAExecutionProvider" in avail and not is_int8) else ["CPUExecutionProvider"]
            sess = ort.InferenceSession(str(p), sess_options=opts, providers=providers)
            _ONNX_SESSIONS[filename] = sess
            return sess
        except Exception:
            return None


# =============================================================================
# 2. AUDIO NEURAL EMBEDDING (CAM++ 192-D) & NEURAL GENDER (ECAPA-TDNN Q8)
# =============================================================================
def _get_mel_fb_80(sr: int = 16000) -> np.ndarray:
    global _MEL_FB_80
    if _MEL_FB_80 is not None:
        return _MEL_FB_80
    hz2mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (np.exp(m / 1127.0) - 1.0)
    mel_pts = np.linspace(hz2mel(20.0), hz2mel(min(7600.0, sr * 0.48)), 82)
    hz_pts = mel2hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, 257)
    fb = np.zeros((80, 257), dtype=np.float32)
    for m in range(80):
        fl, fc, fr = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - fl) / max(1e-5, fc - fl)
        dn = (fr - fft_freqs) / max(1e-5, fr - fc)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    _MEL_FB_80 = fb
    return fb


def _extract_kaldi_fbank_80(wav16k: np.ndarray, sr: int = 16000) -> np.ndarray:
    x = np.asarray(wav16k, dtype=np.float32).reshape(-1)
    if len(x) < 480:
        x = np.pad(x, (0, 480 - len(x)))
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    frame_len, shift = 400, 160
    n_frames = 1 + max(0, (len(x) - frame_len) // shift)
    idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * shift
    frames = x[idx]
    frames = frames - np.mean(frames, axis=1, keepdims=True)
    povey = ((0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(frame_len) / (frame_len - 1))) ** 0.85).astype(np.float32)
    pow_spec = np.abs(np.fft.rfft(frames * povey[None, :], n=512, axis=1)) ** 2
    fb = _get_mel_fb_80(sr)
    log_mel = np.log(np.maximum(pow_spec @ fb.T, 1e-10)).astype(np.float32)
    log_mel -= np.mean(log_mel, axis=0, keepdims=True)
    return log_mel


def extract_voiceprint_192(wav16k: np.ndarray, sr: int = 16000, log=None) -> Optional[np.ndarray]:
    """Extract L2-normalized 192-D CAM++ speaker voiceprint from 16kHz mono waveform."""
    if wav16k is None or len(wav16k) < int(0.32 * sr):
        return None
    rms = float(np.sqrt(np.mean(wav16k.astype(np.float32) ** 2)))
    if rms < 0.002:
        return None
    sess = _get_onnx_session("campplus.onnx", log=log)
    if sess is None:
        return None
    try:
        # Keep active voiced portion up to 6.0s for crispest voiceprint
        clip = wav16k[: int(6.0 * sr)].astype(np.float32)
        clip = clip / (float(np.max(np.abs(clip))) + 1e-6) * 0.5
        fb = _extract_kaldi_fbank_80(clip, sr=sr)[None, :, :]
        emb = sess.run(None, {"x": fb})[0][0].astype(np.float32)
        norm = float(np.linalg.norm(emb))
        return (emb / norm) if norm > 1e-6 else None
    except Exception:
        return None


def predict_neural_gender_prob(wav16k: np.ndarray, sr: int = 16000, log=None) -> Optional[float]:
    """Return P(female) in [0.0, 1.0] using 1024-channel ECAPA-TDNN ONNX model."""
    if wav16k is None or len(wav16k) < int(0.40 * sr):
        return None
    sess = _get_onnx_session("ecapa_gender_q8.onnx", log=log)
    if sess is None:
        return None
    try:
        clip = wav16k[: int(10.0 * sr)].astype(np.float32)
        std = float(np.std(clip))
        if std < 1e-4:
            return None
        y_norm = ((clip - float(np.mean(clip))) / (std + 1e-7)).astype(np.float32)
        logits = sess.run(None, {"input_values": y_norm[None, :]})[0][0].astype(np.float64)
        ex = np.exp(logits - np.max(logits))
        probs = ex / np.sum(ex)
        return float(probs[1])  # label 0 = male, label 1 = female
    except Exception:
        return None


# =============================================================================
# 3. WORD-LEVEL SUB-SEGMENT SPEAKER TURN SPLITTER (PYANNOTE-SEG + CAM++)
# =============================================================================
def _find_internal_speaker_change(
    seg_wav: np.ndarray,
    sr: int = 16000,
    log=None,
) -> Optional[float]:
    """Return relative timestamp (seconds inside `seg_wav`) if 2 distinct speakers talk back-to-back."""
    dur = len(seg_wav) / float(sr)
    if dur < 2.1:
        return None

    cand_rel: Optional[float] = None
    sess_seg = _get_onnx_session("pyannote_seg_int8.onnx", log=log)
    if sess_seg is not None and dur <= 10.0:
        try:
            win_len = 160000  # 10.0s @ 16kHz
            padded = np.zeros((1, 1, win_len), dtype=np.float32)
            n_copy = min(len(seg_wav), win_len)
            padded[0, 0, :n_copy] = seg_wav[:n_copy]
            # Output shape (1, T_frames, 7): 0=silence, 1=spk0, 2=spk1, 3=spk2, 4..6=overlap
            logits = sess_seg.run(None, {"x": padded})[0][0]
            n_valid = max(4, int(round(logits.shape[0] * (n_copy / float(win_len)))))
            probs = np.exp(logits[:n_valid] - np.max(logits[:n_valid], axis=1, keepdims=True))
            probs /= np.sum(probs, axis=1, keepdims=True)
            # Active single-speaker probabilities (columns 1, 2, 3)
            spk_p = probs[:, 1:4]
            active_mask = np.max(spk_p, axis=1) > 0.38
            dom_spk = np.argmax(spk_p, axis=1)

            # Look for a clean transition point inside [0.75s .. dur - 0.75s]
            min_f = max(2, int(round(0.75 / dur * n_valid)))
            max_f = min(n_valid - 2, int(round((dur - 0.75) / dur * n_valid)))
            best_contrast = 0.0
            for f_i in range(min_f, max_f):
                left_m = active_mask[:f_i]
                right_m = active_mask[f_i:]
                if np.sum(left_m) < 4 or np.sum(right_m) < 4:
                    continue
                l_counts = np.bincount(dom_spk[:f_i][left_m], minlength=3)
                r_counts = np.bincount(dom_spk[f_i:][right_m], minlength=3)
                l_top = int(np.argmax(l_counts))
                r_top = int(np.argmax(r_counts))
                if l_top != r_top:
                    l_pur = l_counts[l_top] / max(1, np.sum(l_counts))
                    r_pur = r_counts[r_top] / max(1, np.sum(r_counts))
                    contrast = l_pur * r_pur
                    if contrast > best_contrast and contrast >= 0.62:
                        best_contrast = contrast
                        cand_rel = (f_i / float(n_valid)) * dur
        except Exception:
            cand_rel = None

    if cand_rel is None:
        return None

    # Verify with CAM++ 192-D voiceprint that Left and Right are genuinely DIFFERENT people!
    sp_idx = int(cand_rel * sr)
    emb_l = extract_voiceprint_192(seg_wav[:sp_idx], sr=sr, log=log)
    emb_r = extract_voiceprint_192(seg_wav[sp_idx:], sr=sr, log=log)
    if emb_l is None or emb_r is None:
        return None
    cos_sim = float(np.dot(emb_l, emb_r))
    if cos_sim < 0.38:
        return cand_rel
    return None


def split_multi_speaker_segments(
    wav16k: np.ndarray,
    segments: List[dict],
    sr: int = 16000,
    log: Optional[Callable[[str], None]] = None,
) -> List[dict]:
    """Split Whisper segments at exact word boundaries when two speakers talk back-to-back."""
    if not segments or wav16k is None or len(wav16k) < sr:
        return segments

    from .hw_profile import get_hw_profile
    low_cpu = get_hw_profile().low_cpu_mode
    mid_punct = set(".?!。？！…;；—-")

    out: List[dict] = []
    split_count = 0
    for seg in segments:
        st = float(seg["start"])
        en = float(seg["end"])
        dur = en - st
        words = seg.get("words") or []
        if dur < 2.1 or len(words) < 4:
            out.append(seg)
            continue

        # On <=6-thread CPUs (low_cpu_mode), skip expensive 76ms neural segmentation on smooth single-clause sentences
        # that have neither internal sentence punctuation nor an internal breath pause >= 0.08s!
        if low_cpu and dur < 3.5:
            has_turn_cue = False
            for wi in range(1, len(words)):
                w_p, w_c = words[wi - 1], words[wi]
                bt = 0.5 * (float(w_p["e"]) + float(w_c["s"]))
                if bt - st < 0.60 or en - bt < 0.60:
                    continue
                if (float(w_c["s"]) - float(w_p["e"])) >= 0.08 or str(w_p["w"]).strip()[-1:] in mid_punct:
                    has_turn_cue = True
                    break
            if not has_turn_cue:
                out.append(seg)
                continue

        a = max(0, int(st * sr))
        b = min(len(wav16k), int(en * sr))
        rel_split = _find_internal_speaker_change(wav16k[a:b], sr=sr, log=log)
        if rel_split is None:
            out.append(seg)
            continue

        abs_split = st + rel_split
        # Snap to the best word boundary near abs_split (prefer punctuation or wider pause!)
        best_wi = -1
        best_cost = 1e9
        punct_chars = set(".?!。？！…;；,，")
        for wi in range(1, len(words)):
            w_prev = words[wi - 1]
            w_curr = words[wi]
            boundary_t = 0.5 * (float(w_prev["e"]) + float(w_curr["s"]))
            if boundary_t - st < 0.65 or en - boundary_t < 0.65:
                continue
            dist = abs(boundary_t - abs_split)
            if dist > 0.85:
                continue
            gap_bonus = min(0.35, max(0.0, float(w_curr["s"]) - float(w_prev["e"]))) * 0.8
            punct_bonus = 0.28 if str(w_prev["w"]).strip()[-1:] in punct_chars else 0.0
            cost = dist - gap_bonus - punct_bonus
            if cost < best_cost:
                best_cost = cost
                best_wi = wi

        if best_wi <= 0 or best_wi >= len(words):
            out.append(seg)
            continue

        left_words = words[:best_wi]
        right_words = words[best_wi:]
        txt_l = "".join(w["w"] for w in left_words).strip()
        txt_r = "".join(w["w"] for w in right_words).strip()
        if not txt_l or not txt_r:
            out.append(seg)
            continue

        left_end = max(st + 0.35, round(float(left_words[-1]["e"]), 3))
        right_start = max(left_end + 0.02, round(float(right_words[0]["s"]), 3))
        if en - right_start < 0.35:
            out.append(seg)
            continue

        out.append({"start": round(st, 3), "end": left_end, "text": txt_l, "words": left_words})
        out.append({"start": right_start, "end": round(en, 3), "text": txt_r, "words": right_words})
        split_count += 1

    if split_count > 0 and log:
        log(f"  ✂ Đã tự động tách {split_count} câu đối đáp nhanh nhiều người nói theo ranh giới từng từ.")
    return out


# =============================================================================
# 4. VISUAL ACTIVE-SPEAKER FACE + LIP-MOTION + AGE/GENDER (SCRFD + GENDERAGE)
# =============================================================================
def _get_scrfd_anchors_640(stride: int) -> np.ndarray:
    if stride in _SCRFD_ANCHORS_640:
        return _SCRFD_ANCHORS_640[stride]
    grid_h, grid_w = 640 // stride, 640 // stride
    yv, xv = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
    centers = np.stack([xv, yv], axis=-1).reshape(-1, 2).astype(np.float32) * stride
    centers = np.repeat(centers, 2, axis=0)  # 2 anchors per spatial location
    _SCRFD_ANCHORS_640[stride] = centers
    return centers


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.40) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thr)[0]
        order = order[inds + 1]
    return keep


def _detect_faces_scrfd(frame_bgr: np.ndarray, score_thr: float = 0.45, log=None) -> List[dict]:
    """Detect faces & 5-point landmarks (`left_eye`, `right_eye`, `nose`, `mouth_l`, `mouth_r`)."""
    sess = _get_onnx_session("det_500m.onnx", log=log)
    if sess is None or frame_bgr is None or frame_bgr.size == 0:
        return []
    h0, w0 = frame_bgr.shape[:2]
    scale = min(640.0 / w0, 640.0 / h0)
    nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((640, 640, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized

    blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (640, 640), (127.5, 127.5, 127.5), swapRB=True)
    outs = sess.run(None, {sess.get_inputs()[0].name: blob})

    all_boxes, all_scores, all_kps = [], [], []
    for idx, stride in enumerate((8, 16, 32)):
        sc = outs[idx].reshape(-1)
        bb = outs[idx + 3].reshape(-1, 4) * stride
        kp = outs[idx + 6].reshape(-1, 10) * stride
        mask = sc >= score_thr
        if not np.any(mask):
            continue
        anc = _get_scrfd_anchors_640(stride)[mask]
        sc_m = sc[mask]
        bb_m = bb[mask]
        kp_m = kp[mask]

        x1 = (anc[:, 0] - bb_m[:, 0]) / scale
        y1 = (anc[:, 1] - bb_m[:, 1]) / scale
        x2 = (anc[:, 0] + bb_m[:, 2]) / scale
        y2 = (anc[:, 1] + bb_m[:, 3]) / scale
        boxes_s = np.stack([x1, y1, x2, y2], axis=-1)

        kps_s = kp_m.reshape(-1, 5, 2)
        kps_s[:, :, 0] = (kps_s[:, :, 0] + anc[:, 0:1]) / scale
        kps_s[:, :, 1] = (kps_s[:, :, 1] + anc[:, 1:2]) / scale

        all_boxes.append(boxes_s)
        all_scores.append(sc_m)
        all_kps.append(kps_s)

    if not all_boxes:
        return []
    boxes_cat = np.concatenate(all_boxes, axis=0)
    scores_cat = np.concatenate(all_scores, axis=0)
    kps_cat = np.concatenate(all_kps, axis=0)
    keep = _nms_boxes(boxes_cat, scores_cat, iou_thr=0.40)

    faces = []
    for i in keep[:5]:
        bx = boxes_cat[i]
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        if bw < 22 or bh < 22:
            continue
        faces.append({
            "bbox": bx,
            "score": float(scores_cat[i]),
            "kps": kps_cat[i],  # (5, 2): leye, reye, nose, lmouth, rmouth
        })
    return faces


def _predict_face_gender_age(frame_bgr: np.ndarray, bbox: np.ndarray, kps: np.ndarray, log=None) -> Optional[Tuple[float, float]]:
    """Run InsightFace `genderage.onnx` on 1.5x padded aligned 96x96 face crop.
    Returns `(p_female in 0..1, age_years in 2..95)`."""
    sess = _get_onnx_session("genderage.onnx", log=log)
    if sess is None:
        return None
    h, w = frame_bgr.shape[:2]
    cx, cy = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
    box_sz = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * 1.5
    if box_sz < 16:
        return None

    # Compute roll angle from left_eye (kps[0]) -> right_eye (kps[1])
    dx = float(kps[1, 0] - kps[0, 0])
    dy = float(kps[1, 1] - kps[0, 1])
    angle = float(np.degrees(np.arctan2(dy, dx))) if abs(dx) > 2.0 else 0.0
    scale = 96.0 / box_sz
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, scale)
    M[0, 2] += 48.0 - cx
    M[1, 2] += 48.0 - cy
    aligned = cv2.warpAffine(frame_bgr, M, (96, 96), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    blob = cv2.dnn.blobFromImage(aligned, 1.0, (96, 96), (0.0, 0.0, 0.0), swapRB=True)
    raw = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0].astype(np.float64)
    # raw[:2] = [female_logit, male_logit], raw[2] = age / 100.0
    lg = raw[:2]
    ex = np.exp(lg - np.max(lg))
    p_fem = float(ex[0] / np.sum(ex))
    age_yr = float(np.clip(raw[2] * 100.0, 3.0, 92.0))
    return p_fem, age_yr


def _measure_mouth_activity(frames_gray: List[np.ndarray], face: dict) -> float:
    """Measure isolated lip/jaw motion across consecutive frames while canceling global camera motion."""
    if len(frames_gray) < 2:
        return 0.0
    h, w = frames_gray[0].shape[:2]
    kps = face["kps"]
    bx = face["bbox"]
    fw, fh = max(12.0, bx[2] - bx[0]), max(12.0, bx[3] - bx[1])

    # Mouth box centered around landmarks 3 & 4 (left/right mouth corners)
    mx = 0.5 * (kps[3, 0] + kps[4, 0])
    my = 0.5 * (kps[3, 1] + kps[4, 1])
    mx1, mx2 = int(np.clip(mx - 0.28 * fw, 0, w - 2)), int(np.clip(mx + 0.28 * fw, 2, w))
    my1, my2 = int(np.clip(my - 0.16 * fh, 0, h - 2)), int(np.clip(my + 0.20 * fh, 2, h))

    # Upper-face reference box (eyes/forehead) to subtract camera pan/head nod!
    ex = 0.5 * (kps[0, 0] + kps[1, 0])
    ey = 0.5 * (kps[0, 1] + kps[1, 1])
    ex1, ex2 = int(np.clip(ex - 0.28 * fw, 0, w - 2)), int(np.clip(ex + 0.28 * fw, 2, w))
    ey1, ey2 = int(np.clip(ey - 0.18 * fh, 0, h - 2)), int(np.clip(ey + 0.10 * fh, 2, h))

    if mx2 - mx1 < 6 or my2 - my1 < 5 or ex2 - ex1 < 6 or ey2 - ey1 < 5:
        return 0.0

    mouth_diffs = []
    upper_diffs = []
    for g0, g1 in zip(frames_gray[:-1], frames_gray[1:]):
        m_d = float(np.mean(np.abs(g1[my1:my2, mx1:mx2].astype(np.float32) - g0[my1:my2, mx1:mx2].astype(np.float32))))
        u_d = float(np.mean(np.abs(g1[ey1:ey2, ex1:ex2].astype(np.float32) - g0[ey1:ey2, ex1:ex2].astype(np.float32))))
        mouth_diffs.append(m_d)
        upper_diffs.append(u_d)

    # Active talking moves lips/jaw significantly more than forehead!
    net_lip = float(np.mean(mouth_diffs)) - 0.65 * float(np.mean(upper_diffs))
    return max(0.0, net_lip)


def analyze_visual_active_speakers(
    video_path: Optional[str | Path],
    segments: List[dict],
    cluster_ids: List[int],
    log: Optional[Callable[[str], None]] = None,
) -> Dict[int, dict]:
    """Inspect video frames around spoken utterances to detect the active lip-moving face's age & gender."""
    if not video_path or not os.path.isfile(str(video_path)) or not segments:
        return {}
    if _get_onnx_session("det_500m.onnx", log=log) is None or _get_onnx_session("genderage.onnx", log=log) is None:
        return {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}

    from .hw_profile import get_hw_profile
    low_cpu = get_hw_profile().low_cpu_mode
    max_segs_per_cluster = 3 if low_cpu else 5
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if not (5.0 <= vid_fps <= 120.0):
        vid_fps = 25.0

    visual_by_cluster: Dict[int, dict] = {}
    try:
        unique_cids = sorted(set(cluster_ids))
        for cid in unique_cids:
            # Select cleanest segments of this speaker cluster
            c_idxs = [i for i, c in enumerate(cluster_ids) if c == cid and (float(segments[i]["end"]) - float(segments[i]["start"])) >= 0.80]
            c_idxs.sort(key=lambda i: -(float(segments[i]["end"]) - float(segments[i]["start"])))
            c_idxs = c_idxs[:max_segs_per_cluster]

            p_fems: List[float] = []
            ages: List[float] = []
            weights: List[float] = []

            for seg_i in c_idxs:
                st = float(segments[seg_i]["start"])
                en = float(segments[seg_i]["end"])
                mid = 0.5 * (st + en)
                half_span = min(0.24, 0.28 * (en - st))
                sample_ts = np.linspace(mid - half_span, mid + half_span, 4)

                frames_bgr: List[np.ndarray] = []
                frames_gray: List[np.ndarray] = []
                # Single-Seek GOP Stepping: seek ONCE to sample_ts[0], then step forward with fast cap.grab()
                # instead of forcing 4 separate H.264/HEVC GOP keyframe decodes on CPU!
                t_start = max(0.0, float(sample_ts[0]))
                cap.set(cv2.CAP_PROP_POS_MSEC, t_start * 1000.0)
                cur_t = t_start
                for idx_t, ts_sec in enumerate(sample_ts):
                    target_t = max(t_start, float(ts_sec))
                    if idx_t > 0:
                        n_skip = max(0, int(round((target_t - cur_t) * vid_fps)) - 1)
                        for _ in range(min(24, n_skip)):
                            if not cap.grab():
                                break
                    ok, frm = cap.read()
                    cur_t = target_t
                    if ok and frm is not None:
                        # Downscale >960p frames before detection for speed
                        fh, fw = frm.shape[:2]
                        max_w = 768 if low_cpu else 960
                        if fw > max_w:
                            nh = int(round(fh * float(max_w) / fw))
                            frm = cv2.resize(frm, (max_w, nh), interpolation=cv2.INTER_AREA)
                        frames_bgr.append(frm)
                        frames_gray.append(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY))

                if len(frames_bgr) < 2:
                    continue

                mid_frame = frames_bgr[len(frames_bgr) // 2]
                faces = _detect_faces_scrfd(mid_frame, score_thr=0.46, log=log)
                if not faces:
                    continue

                # Rank detected faces by lip-sync mouth motion + central prominence
                best_face = None
                best_act = 0.0
                for fc in faces:
                    lip_m = _measure_mouth_activity(frames_gray, fc)
                    bx = fc["bbox"]
                    area_bonus = np.sqrt(max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))) / 240.0
                    # Require meaningful mouth movement (> 1.45 gray levels net) so static B-roll / listener faces are ignored!
                    if lip_m < 1.45:
                        continue
                    act_score = lip_m * (0.75 + 0.25 * min(1.5, area_bonus))
                    if act_score > best_act:
                        best_act = act_score
                        best_face = fc

                if best_face is None:
                    continue

                ga = _predict_face_gender_age(mid_frame, best_face["bbox"], best_face["kps"], log=log)
                if ga is not None:
                    pf, ag = ga
                    p_fems.append(pf)
                    ages.append(ag)
                    weights.append(min(4.0, best_act))

            if p_fems:
                w_arr = np.array(weights, dtype=np.float64)
                w_arr /= np.sum(w_arr)
                visual_by_cluster[cid] = {
                    "p_female": float(np.sum(np.array(p_fems) * w_arr)),
                    "age": float(np.median(ages)),
                    "hits": len(p_fems),
                }
    finally:
        cap.release()

    return visual_by_cluster


# =============================================================================
# 5. ACOUSTIC VOCAL-AGING BIOMARKERS + KINSHIP CONTEXT + 7-AGE ROLE ASSIGNMENT
# =============================================================================
def compute_vocal_aging_metrics(wav16k: np.ndarray, sr: int = 16000) -> Tuple[float, float]:
    """Compute `(shimmer_local, breathiness_idx)` from voiced speech to detect elderly presbyphonia."""
    if wav16k is None or len(wav16k) < int(0.45 * sr):
        return 0.04, 0.0
    x = wav16k.astype(np.float32)
    # Peak-envelope cycle-to-cycle amplitude shimmer across 12ms glottal windows
    win = max(64, int(0.012 * sr))
    n_w = len(x) // win
    if n_w < 8:
        return 0.04, 0.0
    peaks = np.max(np.abs(x[: n_w * win].reshape(n_w, win)), axis=1)
    voiced = peaks > (0.18 * float(np.max(peaks)) + 1e-5)
    vp = peaks[voiced]
    if len(vp) < 6:
        return 0.04, 0.0
    shimmer = float(np.mean(np.abs(vp[1:] - vp[:-1])) / (float(np.mean(vp)) + 1e-6))

    # High-frequency aspiration / breathiness ratio (2.8..6.5 kHz noise vs 0.15..1.8 kHz harmonic core)
    spec = np.abs(np.fft.rfft(x[: int(4.0 * sr)])) ** 2
    freqs = np.fft.rfftfreq(min(len(x), int(4.0 * sr)), 1.0 / sr)
    e_harm = float(np.mean(spec[(freqs >= 140) & (freqs <= 1800)])) + 1e-9
    e_asp = float(np.mean(spec[(freqs >= 2800) & (freqs <= 6500)])) + 1e-9
    breathiness = float(np.clip(np.log10(e_asp / e_harm) + 2.5, 0.0, 2.5))
    return shimmer, breathiness


def estimate_acoustic_age(
    p_female: float,
    f0_med: float,
    f0_p25: float,
    vtl_tilt: float,
    hnr_mean: float,
    shimmer: float,
    breathiness: float,
    total_dur: float,
) -> float:
    """Estimate speaker biological age (years) from acoustic vocal-tract & glottal aging cues."""
    # 1. Child signature: short vocal tract (high upper formants) + high resting & median pitch
    if f0_med >= 292.0 and f0_p25 >= 242.0 and vtl_tilt >= -0.35:
        return 9.0

    # Presbyphonia aging index: higher shimmer + lower HNR periodicity + aspiration breathiness
    hnr_drop = max(0.0, 0.66 - hnr_mean) * 2.2
    shim_excess = max(0.0, shimmer - 0.105) * 3.2
    aging_idx = hnr_drop + shim_excess + 0.18 * breathiness

    if p_female >= 0.50:
        # Elderly woman hallmark: neural vocal-tract is Female, BUT pitch dropped into 135..174 Hz (vocal fold edema/atrophy)
        # OR strong vocal tremor/shimmer!
        if (0 < f0_med <= 173.0 and total_dur >= 1.5) or aging_idx >= 0.78:
            return 66.0
        if (173.0 < f0_med <= 190.0 and vtl_tilt < -0.38) or aging_idx >= 0.52:
            return 45.0
        return 25.0
    else:
        # Male age progression: Young (crisp 118..165 Hz) -> Middle-aged (settled chest <114 Hz) -> Elderly (tremor/shimmer/creak)
        if aging_idx >= 0.76 or (aging_idx >= 0.56 and (f0_med >= 152.0 or f0_p25 <= 96.0) and total_dur >= 1.8):
            return 67.0
        if (0 < f0_med <= 113.0 and f0_p25 <= 104.0) or aging_idx >= 0.48:
            return 46.0
        return 26.0


def split_kinship_call_response_clusters(
    segments: List[dict],
    cluster_ids: List[int],
) -> List[int]:
    """If a single acoustic cluster accidentally merged a young relative calling 'Ông ơi / 爷爷 / Grandpa!'
    with the elderly relative answering immediately after, separate Caller vs Elderly Responder cleanly."""
    out = list(cluster_ids)
    next_cid = (max(out) + 1) if out else 1

    for cid in sorted(set(cluster_ids)):
        c_idxs = [i for i, c in enumerate(out) if c == cid]
        if len(c_idxs) < 2:
            continue
        callers = set()
        elders = set()
        for idx in c_idxs:
            txt = f"{segments[idx].get('text', '')} {segments[idx].get('translation', '')}"
            is_call = bool(_GRANDPA_CALL_RE.search(txt) or _GRANDMA_CALL_RE.search(txt))
            is_self_elder = bool(_ELDERLY_SELF_RE.search(txt))
            if is_self_elder:
                elders.add(idx)
            elif is_call:
                callers.add(idx)
                # If next segment is in the same cluster within 1.5s and doesn't call Grandpa/Grandma itself, it's the elder replying!
                if idx + 1 < len(segments) and out[idx + 1] == cid:
                    gap = float(segments[idx + 1]["start"]) - float(segments[idx]["end"])
                    nxt_txt = f"{segments[idx + 1].get('text', '')} {segments[idx + 1].get('translation', '')}"
                    if 0.0 <= gap <= 1.5 and not (_GRANDPA_CALL_RE.search(nxt_txt) or _GRANDMA_CALL_RE.search(nxt_txt)):
                        elders.add(idx + 1)

        if callers and elders:
            for e_i in elders:
                out[e_i] = next_cid
            next_cid += 1
    return out


def infer_dialogue_kinship_hint(
    cid: int,
    segments: List[dict],
    cluster_ids: List[int],
) -> Tuple[Optional[str], Optional[str]]:
    """Inspect speaker's own lines & direct-response neighbor lines for explicit kinship cues.
    Returns `(gender_hint, age_group_hint)` where age_group_hint in `{'child', 'elderly'}`."""
    elder_votes = 0
    grandpa_votes = 0
    grandma_votes = 0
    child_votes = 0

    for i, seg in enumerate(segments):
        if cluster_ids[i] != cid:
            continue
        txt = f"{seg.get('text', '')} {seg.get('translation', '')}"
        if _ELDERLY_SELF_RE.search(txt):
            elder_votes += 2
        if _PARENT_CALL_BY_CHILD_RE.search(txt):
            child_votes += 1

        # If immediately preceding speaker (< 1.2s gap) called out "Grandpa!" / "Grandma!" / "Kiddo!"
        # and this speaker immediately answered:
        if i > 0 and cluster_ids[i - 1] != cid:
            gap = float(seg["start"]) - float(segments[i - 1]["end"])
            if 0.0 <= gap <= 1.35:
                prev_txt = f"{segments[i - 1].get('text', '')} {segments[i - 1].get('translation', '')}"
                if _GRANDPA_CALL_RE.search(prev_txt):
                    grandpa_votes += 2
                elif _GRANDMA_CALL_RE.search(prev_txt):
                    grandma_votes += 2
                elif _CHILD_CALL_RE.search(prev_txt):
                    child_votes += 2

    if grandpa_votes >= 2:
        return "male", "elderly"
    if grandma_votes >= 2:
        return "female", "elderly"
    if elder_votes >= 2:
        return None, "elderly"
    if child_votes >= 2:
        return "child", "child"
    return None, None


def map_role_code_and_label(
    gender: str,
    age_group: str,
    young_male_rank: int,
    young_female_rank: int,
) -> Tuple[str, str, str]:
    """Map `(gender, age_group)` to `(base_gender, speaker_code, vietnamese_role_label)`."""
    if gender == "child" or age_group == "child":
        return "child", "TRE_1", "🧒 Trẻ em"

    if gender == "female":
        if age_group == "elderly":
            return "female", "BA_LAO", "👵 Bà lão"
        if age_group == "middle":
            return "female", "NU_TRUNG", "👩‍💼 Nữ trung niên"
        rk = min(max(1, young_female_rank), 3)
        return "female", f"NU_{rk}", f"👩 Nữ trẻ {rk}" if rk > 1 else "👩 Nữ trẻ"

    if age_group == "elderly":
        return "male", "ONG_LAO", "👴 Ông lão"
    if age_group == "middle":
        return "male", "NAM_TRUNG", "🧔 Nam trung niên"
    rk = min(max(1, young_male_rank), 3)
    return "male", f"NAM_{rk}", f"👨 Nam trẻ {rk}" if rk > 1 else "👨 Nam trẻ"
