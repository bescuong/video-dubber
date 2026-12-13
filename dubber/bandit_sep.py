"""3-Stem Audio Separation (`speech`, `music`, `sfx`) powered by BandIt v2 ONNX + PyTorch STFT.

Allows:
1. Standalone Tool: Separate any video/audio file or URL into 3 crisp tracks:
   - `speech` (Lời nói sạch để lồng tiếng / làm phụ đề)
   - `music`  (Nhạc nền tách riêng lời nói)
   - `sfx`    (Hiệu ứng tiếng động: bước chân, va chạm, cháy nổ — không dính nhạc bản quyền!)
2. Integrated Dubbing Pipeline Mode:
   - Keep `music + sfx` (full cinema mix) OR keep `sfx` ONLY (100% copyright-music-free action dubbing!).
"""
from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

from . import ext_tools, media

BANDIT_SR = 48000
N_FFT = 2048
HOP_LEN = 512
WIN_LEN = 2048
CHUNK_SEC = 8.0
HOP_SEC = 4.0


def _resample_channels(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav.astype(np.float32, copy=False)
    import torch
    import torchaudio.functional as AF
    t = torch.from_numpy(wav.astype(np.float32, copy=False))
    out = AF.resample(t, orig_sr, target_sr)
    return out.numpy()


def separate_3stems_array(
    audio_44k: np.ndarray,
    orig_sr: int = 44100,
    use_gpu: bool = True,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, np.ndarray]:
    """Separate stereo/mono `audio` `(C, N)` into `{'speech': ..., 'music': ..., 'sfx': ...}` at `orig_sr`."""
    from . import gpu_accel
    providers = gpu_accel.get_ort_gpu_providers(use_gpu=use_gpu, log=log)
    import onnxruntime as ort
    import torch

    onnx_path = ext_tools.ensure_bandit_model(
        log=log,
        progress=(lambda f: progress(0.15 * f)) if progress else None,
        cancelled=cancelled,
    )

    if audio_44k.ndim == 1:
        audio_44k = audio_44k[None, :]
    orig_len = audio_44k.shape[-1]

    wav48 = _resample_channels(audio_44k, orig_sr, BANDIT_SR)
    ch_count, total_samples = wav48.shape

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = max(2, min(8, (os.cpu_count() if "os" in globals() else 4) or 4))
    has_dml = any(
        (pr[0] if isinstance(pr, tuple) else str(pr)) == "DmlExecutionProvider"
        for pr in providers
    )
    if has_dml:
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    try:
        session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
    except Exception:
        session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    if log:
        active_lbl = gpu_accel.provider_display_name(session.get_providers())
        log(f"🎵 BandIt v2 đang tách 3 kênh (Lời nói · Nhạc nền · Hiệu ứng SFX) [{active_lbl}]...")
    window = torch.hann_window(WIN_LEN, dtype=torch.float32)

    chunk_samples = int(CHUNK_SEC * BANDIT_SR)
    hop_samples = int(HOP_SEC * BANDIT_SR)

    # Smooth triangular crossfade window for overlap-add
    fade = np.ones(chunk_samples, dtype=np.float32)
    ov = chunk_samples - hop_samples
    if ov > 0 and total_samples > chunk_samples:
        ramp = np.linspace(0.0, 1.0, ov, dtype=np.float32)
        fade[:ov] = ramp
        fade[-ov:] = ramp[::-1]

    padded_len = max(chunk_samples, int(np.ceil(max(0, total_samples - chunk_samples) / hop_samples)) * hop_samples + chunk_samples)
    pad_right = padded_len - total_samples
    wav_pad = np.pad(wav48, ((0, 0), (0, pad_right)), mode="reflect" if total_samples > pad_right else "constant")

    acc = {k: np.zeros((ch_count, padded_len), dtype=np.float32) for k in ("speech", "music", "sfx")}
    w_sum = np.zeros(padded_len, dtype=np.float32)

    starts = list(range(0, padded_len - chunk_samples + 1, hop_samples))
    if not starts:
        starts = [0]

    for idx, st in enumerate(starts):
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy tách âm thanh 3 kênh")
        en = st + chunk_samples
        piece = torch.from_numpy(wav_pad[:, st:en])  # (C, chunk_samples)

        with torch.no_grad():
            spec_c = torch.stft(
                piece,
                n_fft=N_FFT,
                hop_length=HOP_LEN,
                win_length=WIN_LEN,
                window=window,
                center=True,
                pad_mode="reflect",
                normalized=True,
                onesided=True,
                return_complex=True,
            )  # (C, 1025, T)
            spec_r = torch.view_as_real(spec_c).contiguous().numpy()  # (C, 1025, T, 2)
            masks = session.run(["masks"], {"spec": spec_r})[0]       # (C, 3, 1025, T, 2)
            masks_t = torch.from_numpy(masks)

            w_cur = fade if idx > 0 else np.ones(chunk_samples, dtype=np.float32)
            if idx < len(starts) - 1 and ov > 0:
                w_cur = w_cur.copy()
                w_cur[-ov:] = np.linspace(1.0, 0.0, ov, dtype=np.float32)

            for s_i, stem_name in enumerate(("speech", "music", "sfx")):
                m_c = torch.view_as_complex(masks_t[:, s_i].contiguous())
                est = torch.istft(
                    spec_c * m_c,
                    n_fft=N_FFT,
                    hop_length=HOP_LEN,
                    win_length=WIN_LEN,
                    window=window,
                    center=True,
                    normalized=True,
                    onesided=True,
                    length=chunk_samples,
                ).numpy()
                acc[stem_name][:, st:en] += est * w_cur[None, :]

            w_sum[st:en] += w_cur

        if progress:
            progress(0.15 + 0.80 * ((idx + 1) / len(starts)))

    w_sum = np.maximum(w_sum, 1e-6)
    out_stems: Dict[str, np.ndarray] = {}
    for stem_name in ("speech", "music", "sfx"):
        normed = acc[stem_name][:, :total_samples] / w_sum[None, :total_samples]
        res = _resample_channels(normed, BANDIT_SR, orig_sr)
        if res.shape[-1] > orig_len:
            res = res[:, :orig_len]
        elif res.shape[-1] < orig_len:
            res = np.pad(res, ((0, 0), (0, orig_len - res.shape[-1])))
        out_stems[stem_name] = res.astype(np.float32)

    del session
    gc.collect()
    if progress:
        progress(1.0)
    return out_stems


def export_3stems_files(
    input_media_path: str,
    out_dir: str,
    fmt: str = "wav",  # wav | mp3 | m4a | flac
    sr: int = 44100,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, str]:
    """Standalone tool: split a local video/audio file into 3 separate stem files."""
    src_p = Path(input_media_path).resolve()
    dest_dir = Path(out_dir).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    if log:
        log(f"📂 Đang đọc âm thanh từ: {src_p.name}")
    audio = media.load_audio(str(src_p), sr, 2)
    stems = separate_3stems_array(audio, orig_sr=sr, log=log, progress=progress, cancelled=cancelled)

    labels = {
        "speech": "1_Loi_noi_Speech",
        "music": "2_Nhac_nen_Music",
        "sfx": "3_Hieu_ung_am_thanh_SFX",
    }
    saved_paths: Dict[str, str] = {}
    fmt = fmt.lower().strip(".")
    for k, suffix in labels.items():
        wav_tmp = dest_dir / f"{src_p.stem}_{suffix}.wav"
        media.save_wav(str(wav_tmp), stems[k], sr)
        if fmt == "wav":
            saved_paths[k] = str(wav_tmp)
        else:
            final_f = dest_dir / f"{src_p.stem}_{suffix}.{fmt}"
            codec_args = {
                "mp3": ["-c:a", "libmp3lame", "-b:a", "256k"],
                "m4a": ["-c:a", "aac", "-b:a", "256k"],
                "flac": ["-c:a", "flac"],
            }.get(fmt, ["-c:a", "libmp3lame", "-b:a", "256k"])
            media.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav_tmp)] + codec_args + [str(final_f)])
            try:
                wav_tmp.unlink()
            except OSError:
                pass
            saved_paths[k] = str(final_f)
    if log:
        log(f"✔ Đã xuất đủ 3 tệp âm thanh (Lời nói / Nhạc nền / SFX) vào: {dest_dir}")
    return saved_paths
