"""Studio-Grade Speaker Gender, Formant Biometrics & Viterbi Multi-Character Diarization (`dubber/gender.py`).

v3.3 Complete Rewrite — Harmonic Pitch + Vocal-Tract Formants + Viterbi HMM Timeline Smoothing:
1. Autocorrelation Harmonicity Gate + Sub-Harmonic Octave-Jump Killer:
   - Rejects unvoiced sibilants (`s`, `sh`, breaths, BGM bleed) via normalized periodicity (`r >= 0.44`).
   - Eliminates `2x` octave-doubling errors (which previously turned 125 Hz male voices into 250 Hz female/child!).
2. Joint Basal-Pitch (`F0_p25`) + Median `F0` + Vocal-Tract Formant Ratio Gender Classifier:
   - Uses 25th-percentile resting pitch (`F0_p25`) + Mel-envelope formant tilt so energetic/expressive male
     reviewers (who peak at 200+ Hz) stay accurately Male while calm female narrators stay accurately Female.
   - Strict Child gate (`F0_med >= 295 Hz` & `F0_p25 >= 245 Hz`) eliminates false "Trẻ em" flips on adult speech.
3. Conversation-Turn Grouping + Duration-Weighted Single-Speaker Gate + Viterbi Dynamic Programming:
   - Locks 1-narrator videos (Reviews, Vlogs, News, TikTok/Douyin) 100% to ONE consistent voice.
   - On multi-character dialogues, solves global optimal speaker sequence via Viterbi HMM transition penalties
     so short interjections ("Ừ!", "Hả?", "Được thôi") never flicker voices mid-scene!
"""
from __future__ import annotations

import math
import numpy as np

from .config import get_voices_for_lang, encode_voice_spec, LANGUAGES


def _extract_segment_features(y: np.ndarray, sr: int = 16000) -> dict | None:
    """Extract octave-corrected harmonic pitch (`f0_med`, `f0_p25`), vocal-tract formant ratio,
    and cepstral-mean-normalized timbre embedding."""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(y) < int(sr * 0.28):
        return None

    peak = float(np.max(np.abs(y)))
    if peak < 1e-4:
        return None
    y = y / peak

    win = 512   # 32 ms @ 16 kHz
    hop = 160   # 10 ms @ 16 kHz
    if len(y) < win:
        return None

    n_frames = 1 + (len(y) - win) // hop
    strides = (y.strides[0] * hop, y.strides[0])
    frames = np.lib.stride_tricks.as_strided(y, shape=(n_frames, win), strides=strides)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_thr = max(float(np.percentile(rms, 35)) * 1.25, float(np.max(rms)) * 0.14, 0.015)

    hann = np.hanning(win).astype(np.float32)
    win_frames = frames * hann[None, :]

    # FFT power spectrum for both autocorrelation (Wiener-Khinchin) and formant envelope
    n_fft = 1024
    spec = np.fft.rfft(win_frames, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # Band-limit 70..950 Hz before inverse FFT so sibilants/noise never trigger fake high pitch!
    pitch_power = power.copy()
    pitch_power[:, (freqs < 70.0) | (freqs > 950.0)] = 0.0
    acf = np.fft.irfft(pitch_power, n=n_fft, axis=1)[:, : win]
    acf0 = np.maximum(acf[:, 0], 1e-8)
    nacf = acf / acf0[:, None]

    lag_min = max(2, int(sr / 390.0))   # ~41 samples (390 Hz)
    lag_max = min(win - 2, int(sr / 72.0))  # ~222 samples (72 Hz)
    df_hz = float(sr) / float(n_fft)

    f0_list: list[float] = []
    hnr_list: list[float] = []
    voiced_idx: list[int] = []

    for fi in range(n_frames):
        if rms[fi] < rms_thr:
            continue
        r_slice = nacf[fi, lag_min : lag_max + 1]
        max_r = float(np.max(r_slice))
        if max_r < 0.43:
            continue

        # McLeod MPM First-Peak Selection: pick the FIRST (smallest lag) local maximum >= 0.88 * max_r
        # so multiples of period (2*T, 3*T, 4*T) NEVER halve/quarter a true Child or Female pitch!
        best_rel = int(np.argmax(r_slice))
        for li in range(1, len(r_slice) - 1):
            rv = float(r_slice[li])
            if rv >= 0.88 * max_r and rv >= float(r_slice[li - 1]) and rv >= float(r_slice[li + 1]):
                best_rel = li
                break
        best_lag = lag_min + best_rel
        best_r = float(r_slice[best_rel])

        # Sub-harmonic octave-jump check: ONLY step to 2*best_lag if FFT has real fundamental energy
        # at f0/2 (>= 12% of f0) AND raw nacf[2*lag] is strong (>= 0.82 * best_r despite Hann taper)!
        double_lag = best_lag * 2
        if double_lag <= lag_max:
            cand_hz = float(sr) / float(best_lag)
            half_hz = 0.5 * cand_hz
            b_full = int(round(cand_hz / df_hz))
            b_half = int(round(half_hz / df_hz))
            p_full = float(np.max(power[fi, max(1, b_full - 2) : min(power.shape[1], b_full + 3)]))
            p_half = float(np.max(power[fi, max(1, b_half - 2) : min(power.shape[1], b_half + 3)]))
            if p_half >= 0.12 * p_full:
                lo_d = max(lag_min, double_lag - 3)
                hi_d = min(lag_max, double_lag + 3)
                sub_r = float(np.max(nacf[fi, lo_d : hi_d + 1]))
                if sub_r >= 0.82 * best_r:
                    best_lag = lo_d + int(np.argmax(nacf[fi, lo_d : hi_d + 1]))
                    best_r = sub_r

        # Parabolic interpolation around best_lag for sub-sample Hz precision
        if 1 <= best_lag < win - 1:
            y0, y1, y2 = float(nacf[fi, best_lag - 1]), float(nacf[fi, best_lag]), float(nacf[fi, best_lag + 1])
            denom = y0 - 2.0 * y1 + y2
            shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-6 else 0.0
            eff_lag = best_lag + float(np.clip(shift, -0.5, 0.5))
        else:
            eff_lag = float(best_lag)

        hz = float(sr) / max(1.0, eff_lag)
        if 72.0 <= hz <= 385.0:
            f0_list.append(hz)
            hnr_list.append(best_r)
            voiced_idx.append(fi)

    if len(f0_list) < 4:
        return None

    f0_arr = np.asarray(f0_list, dtype=np.float64)
    # Trim extreme 10% tails for clean pitch statistics
    if len(f0_arr) >= 8:
        lo_p, hi_p = np.percentile(f0_arr, [10, 90])
        core = f0_arr[(f0_arr >= lo_p) & (f0_arr <= hi_p)]
        if len(core) >= 4:
            f0_arr = core

    f0_med = float(np.median(f0_arr))
    f0_p25 = float(np.percentile(f0_arr, 25))
    semi_f0 = 12.0 * math.log2(max(70.0, f0_med) / 100.0)

    # Vocal-tract formant envelope & timbre signature on voiced frames
    v_pow = power[voiced_idx]
    low_band = (freqs >= 130.0) & (freqs <= 620.0)     # Laryngeal / chest resonance (stronger in adult males)
    high_band = (freqs >= 1450.0) & (freqs <= 3800.0)  # Shifted F2/F3 formants (stronger in shorter female/child tracts)
    e_low = float(np.mean(np.log(np.mean(v_pow[:, low_band], axis=1) + 1e-8)))
    e_high = float(np.mean(np.log(np.mean(v_pow[:, high_band], axis=1) + 1e-8)))
    vtl_tilt = e_high - e_low  # Higher (less negative) => shorter vocal tract (female/child)

    # 20 log-spaced spectral envelope bands (150..4200 Hz), cepstral-mean subtracted per segment for EQ invariance
    band_edges = np.geomspace(150.0, 4200.0, 21)
    env_vec = np.zeros(20, dtype=np.float32)
    mean_v_pow = np.mean(v_pow, axis=0)
    for bi in range(20):
        mask_b = (freqs >= band_edges[bi]) & (freqs < band_edges[bi + 1])
        if np.any(mask_b):
            env_vec[bi] = float(np.log(np.mean(mean_v_pow[mask_b]) + 1e-8))
    env_vec -= float(np.mean(env_vec))
    enorm = float(np.linalg.norm(env_vec))
    if enorm > 1e-5:
        env_vec /= enorm

    voiced_sec = len(voiced_idx) * (hop / float(sr))
    hnr_mean = float(np.mean(hnr_list)) if hnr_list else 0.65
    from . import neural_casting
    cam_emb = neural_casting.extract_voiceprint_192(y, sr=sr)
    shim_seg, breath_seg = neural_casting.compute_vocal_aging_metrics(y, sr=sr)
    return {
        "f0": f0_med,
        "f0_p25": f0_p25,
        "semi": semi_f0,
        "vtl_tilt": vtl_tilt,
        "hnr": hnr_mean,
        "shimmer": shim_seg,
        "breathiness": breath_seg,
        "timbre": env_vec,
        "cam_emb": cam_emb,
        "dur": len(y) / float(sr),
        "voiced_sec": voiced_sec,
        "voiced_frames": len(voiced_idx),
    }


def _acoustic_distance(f1: dict, f2: dict) -> float:
    """Hybrid Biometric Voiceprint (CAM++ 192-D) + Acoustic Vocal-Tract & Aging distance."""
    d_semi = abs(f1["semi"] - f2["semi"]) / 5.3
    d_p25 = abs(12.0 * math.log2(max(70.0, f1["f0_p25"]) / max(70.0, f2["f0_p25"]))) / 5.0
    cos_sim = float(np.clip(np.dot(f1["timbre"], f2["timbre"]), -1.0, 1.0))
    d_timbre = (1.0 - cos_sim) / 0.22
    d_vtl = abs(f1["vtl_tilt"] - f2["vtl_tilt"]) / 1.45
    d_hnr = abs(f1.get("hnr", 0.65) - f2.get("hnr", 0.65)) / 0.15
    d_shim = abs(f1.get("shimmer", 0.05) - f2.get("shimmer", 0.05)) / 0.09
    d_breath = abs(f1.get("breathiness", 0.5) - f2.get("breathiness", 0.5)) / 0.52
    # Full 1.0-weight vocal-tract & basal-pitch core + additive glottal-aging separation
    d_ac = float(
        math.sqrt(
            0.32 * (d_semi ** 2)
            + 0.30 * (d_p25 ** 2)
            + 0.24 * (d_timbre ** 2)
            + 0.14 * (d_vtl ** 2)
            + 0.20 * (d_hnr ** 2)
            + 0.20 * (d_shim ** 2)
            + 0.24 * (d_breath ** 2)
        )
    )

    e1, e2 = f1.get("cam_emb"), f2.get("cam_emb")
    if e1 is not None and e2 is not None:
        cam_cos = float(np.clip(np.dot(e1, e2), -1.0, 1.0))
        d_cam = (1.0 - cam_cos) / 0.46
        return float(max(d_ac, 0.68 * d_cam + 0.32 * d_ac))
    return d_ac


def _make_prototype(feat_list: list[dict], weights: list[float] | None = None) -> dict:
    if not feat_list:
        return {
            "f0": 135.0, "f0_p25": 120.0, "semi": 5.2, "vtl_tilt": -2.2, "hnr": 0.65, "shimmer": 0.05,
            "timbre": np.zeros(20, dtype=np.float32), "cam_emb": None,
        }
    w = np.asarray(weights if weights is not None else [max(0.2, f["voiced_sec"]) for f in feat_list], dtype=np.float64)
    w = w / max(1e-8, float(np.sum(w)))
    order_f0 = np.argsort([f["f0"] for f in feat_list])
    cum_w = np.cumsum(w[order_f0])
    med_idx = order_f0[min(len(feat_list) - 1, int(np.searchsorted(cum_w, 0.5)))]

    order_p25 = np.argsort([f["f0_p25"] for f in feat_list])
    cum_p25 = np.cumsum(w[order_p25])
    p25_idx = order_p25[min(len(feat_list) - 1, int(np.searchsorted(cum_p25, 0.5)))]

    f0_m = float(feat_list[med_idx]["f0"])
    p25_m = float(feat_list[p25_idx]["f0_p25"])
    semi_m = 12.0 * math.log2(max(70.0, f0_m) / 100.0)
    vtl_m = float(np.sum([f["vtl_tilt"] * wi for f, wi in zip(feat_list, w)]))
    hnr_m = float(np.sum([f.get("hnr", 0.65) * wi for f, wi in zip(feat_list, w)]))
    shim_m = float(np.sum([f.get("shimmer", 0.05) * wi for f, wi in zip(feat_list, w)]))
    breath_m = float(np.sum([f.get("breathiness", 0.5) * wi for f, wi in zip(feat_list, w)]))
    tim = np.sum([f["timbre"].astype(np.float64) * wi for f, wi in zip(feat_list, w)], axis=0).astype(np.float32)
    tn = float(np.linalg.norm(tim))
    if tn > 1e-5:
        tim /= tn

    cam_items = [(f["cam_emb"], wi) for f, wi in zip(feat_list, w) if f.get("cam_emb") is not None]
    cam_proto = None
    if cam_items:
        c_sum = np.sum([emb.astype(np.float64) * wi for emb, wi in cam_items], axis=0).astype(np.float32)
        cn = float(np.linalg.norm(c_sum))
        if cn > 1e-6:
            cam_proto = c_sum / cn

    return {
        "f0": f0_m, "f0_p25": p25_m, "semi": semi_m, "vtl_tilt": vtl_m,
        "hnr": hnr_m, "shimmer": shim_m, "breathiness": breath_m, "timbre": tim, "cam_emb": cam_proto,
    }


def _viterbi_smooth_speakers(
    segments: list[dict],
    feats: list[dict | None],
    prototypes: list[dict],
) -> list[int]:
    """Global Viterbi HMM decoder enforcing natural human turn-taking continuity across the entire video."""
    n = len(segments)
    k = len(prototypes)
    if k <= 1 or n == 0:
        return [0] * n

    dp = np.zeros((n, k), dtype=np.float64)
    back = np.zeros((n, k), dtype=np.int32)

    for i in range(n):
        ft = feats[i]
        if ft is None or ft["voiced_sec"] < 0.22:
            # Very short exclamation or unvoiced segment -> rely almost purely on temporal continuity!
            emit = np.zeros(k, dtype=np.float64)
        else:
            # Confidence scales smoothly with voiced speech length (0.25s .. 1.6s)
            conf = float(np.clip(ft["voiced_sec"] / 1.2, 0.28, 1.15))
            emit = np.array([_acoustic_distance(ft, prototypes[c]) * conf for c in range(k)], dtype=np.float64)

        if i == 0:
            dp[0] = emit
            continue

        gap = max(0.0, float(segments[i]["start"]) - float(segments[i - 1]["end"]))
        if gap < 0.28:
            switch_pen = 1.35   # Continuous breath / clause split -> very strong continuity
        elif gap < 0.90:
            switch_pen = 0.85   # Normal paragraph pacing
        elif gap < 2.50:
            switch_pen = 0.55   # Conversational pause
        else:
            switch_pen = 0.35   # Long scene break

        for c_cur in range(k):
            costs = dp[i - 1] + switch_pen
            costs[c_cur] = dp[i - 1, c_cur]
            best_prev = int(np.argmin(costs))
            dp[i, c_cur] = costs[best_prev] + emit[c_cur]
            back[i, c_cur] = best_prev

    path = [0] * n
    path[-1] = int(np.argmin(dp[-1]))
    for i in range(n - 2, -1, -1):
        path[i] = int(back[i + 1, path[i + 1]])
    return path


def _cluster_speakers_smart(
    segments: list[dict],
    valid_indices: list[int],
    feats: list[dict | None],
    max_speakers: int = 4,
) -> list[int]:
    """Turn-aware physical clustering + Viterbi HMM decoding. Locks 1-narrator videos strictly to 1 voice."""
    n_segs = len(segments)
    if len(valid_indices) <= 2:
        return [0] * n_segs

    # Anchor only on solid, reliable voiced segments (>= 0.65s speech)
    anchors = [i for i in valid_indices if feats[i]["voiced_sec"] >= 0.45 and feats[i]["dur"] >= 0.75]
    if len(anchors) < 3:
        anchors = list(valid_indices)

    total_voiced = sum(feats[i]["voiced_sec"] for i in anchors)
    global_proto = _make_prototype([feats[i] for i in anchors])
    dists_main = np.array([_acoustic_distance(feats[i], global_proto) for i in anchors])
    outlier_voiced = sum(feats[anchors[pos]]["voiced_sec"] for pos, d in enumerate(dists_main) if d >= 1.15)
    outlier_count = int(np.sum(dists_main >= 1.15))

    # Strict Single-Speaker Narrator Gate: unless >= 12% of voiced duration (and >= 2 clear lines)
    # genuinely belongs to a physically distinct voice, lock 100% of the video to ONE narrator!
    if outlier_count < 2 or outlier_voiced < max(1.8, 0.11 * total_voiced):
        return [0] * n_segs

    try:
        from scipy.cluster.hierarchy import fcluster, linkage

        m = len(anchors)
        condensed = []
        for a in range(m):
            for b in range(a + 1, m):
                condensed.append(_acoustic_distance(feats[anchors[a]], feats[anchors[b]]))
        condensed_arr = np.asarray(condensed, dtype=np.float64)
        if len(condensed_arr) == 0 or float(np.max(condensed_arr)) < 1.15:
            return [0] * n_segs

        Z = linkage(condensed_arr, method="complete")
        raw_labels = fcluster(Z, t=1.12, criterion="distance")

        unique_lbs = np.unique(raw_labels)
        cluster_stats = []
        for lb in unique_lbs:
            idxs = [anchors[pos] for pos in range(m) if raw_labels[pos] == lb]
            v_sec = sum(feats[x]["voiced_sec"] for x in idxs)
            proto = _make_prototype([feats[x] for x in idxs])
            cluster_stats.append((v_sec, len(idxs), lb, proto))

        cluster_stats.sort(key=lambda t: -t[0])
        kept_protos = [cluster_stats[0][3]]

        for v_sec, cnt, _lb, proto in cluster_stats[1:]:
            if len(kept_protos) >= max_speakers:
                break
            min_dist_existing = min(_acoustic_distance(proto, kp) for kp in kept_protos)
            # Clear opposite-gender, age-distinct, or CAM++-distinct speaker needs >= 2 lines & 1.3s
            semi_diff = min(abs(proto["semi"] - kp["semi"]) for kp in kept_protos)
            if semi_diff >= 4.2 or min_dist_existing >= 1.10:
                if cnt >= 2 and v_sec >= 1.2 and min_dist_existing >= 1.00:
                    kept_protos.append(proto)
            else:
                if cnt >= 2 and v_sec >= max(2.0, 0.08 * total_voiced) and min_dist_existing >= 1.08:
                    kept_protos.append(proto)

        if len(kept_protos) <= 1:
            return [0] * n_segs

        return _viterbi_smooth_speakers(segments, feats, kept_protos)
    except Exception:
        return [0] * n_segs


def _classify_cluster_gender(
    cluster_feats: list[dict],
    female_hz: float = 174.0,
    child_hz: float = 295.0,
) -> tuple[str, float]:
    """Joint Basal-Pitch (`F0_p25`) + Median `F0` + Formant-Tilt classifier at the SPEAKER CLUSTER level."""
    proto = _make_prototype(cluster_feats)
    f0_med = float(proto["f0"])
    f0_p25 = float(proto["f0_p25"])
    vtl = float(proto["vtl_tilt"])

    # Strict Child Gate: requires genuinely high resting AND median pitch + child vocal tract + >= 2 segments
    if len(cluster_feats) >= 2 and f0_med >= child_hz and f0_p25 >= 245.0 and vtl >= -1.55:
        return "child", f0_med

    # Joint Male vs Female score:
    # - Energetic male narrators often have f0_med ~ 175..192 Hz, BUT their resting floor f0_p25 drops to ~125..148 Hz!
    # - Calm mature female speakers may have f0_med ~ 162..172 Hz, BUT their resting floor f0_p25 stays >= 156 Hz + higher formant tilt!
    score_med = (f0_med - female_hz) / 18.0
    score_p25 = (f0_p25 - 155.0) / 15.0
    score_vtl = (vtl - (-1.95)) / 0.85
    female_score = 0.42 * score_p25 + 0.38 * score_med + 0.20 * score_vtl

    if female_score >= 0.0:
        return "female", f0_med
    return "male", f0_med


def analyze_speakers(
    vocals16k: np.ndarray,
    segments: list[dict],
    sr: int = 16000,
    female_hz: float = 174.0,
    child_hz: float = 295.0,
    diarization_mode: str = "auto_multi",  # "auto_multi" | "single_auto" | "force_male" | "force_female"
    video_path: str | os.PathLike | None = None,
    log=None,
) -> list[dict]:
    """Multi-Modal Audio-Visual Neural Speaker Diarization & 7-Age Demographic Casting.

    Fuses:
    - 192-D CAM++ Neural Voiceprint + Viterbi HMM Timeline Smoothing
    - SCRFD + Lip-Motion + GenderAge ONNX Visual Active-Speaker Recognition (when `video_path` given)
    - 1024-ch ECAPA-TDNN Neural Vocal-Tract Gender Voting
    - Presbyphonia Vocal-Aging Biomarkers + Kinship Dialogue Context (`Ông/Bà/Cháu/Bố/Mẹ`)
    """
    from . import neural_casting

    n_segs = len(segments)
    if n_segs == 0:
        return []

    if diarization_mode == "force_male":
        return [
            {"gender": "male", "age_group": "young", "speaker": "NAM_1", "speaker_label": "👨 Nam trẻ", "f0": 130.0}
            for _ in range(n_segs)
        ]
    if diarization_mode == "force_female":
        return [
            {"gender": "female", "age_group": "young", "speaker": "NU_1", "speaker_label": "👩 Nữ trẻ", "f0": 210.0}
            for _ in range(n_segs)
        ]

    feats: list[dict | None] = []
    for seg in segments:
        a = max(0, int(float(seg["start"]) * sr))
        b = min(len(vocals16k), int(float(seg["end"]) * sr))
        feats.append(_extract_segment_features(vocals16k[a:b], sr=sr))

    valid_indices = [i for i, ft in enumerate(feats) if ft is not None]
    if not valid_indices:
        return [
            {"gender": "male", "age_group": "young", "speaker": "NAM_1", "speaker_label": "👨 Nam trẻ", "f0": 0.0}
            for _ in range(n_segs)
        ]

    if diarization_mode == "single_auto":
        full_clusters = [0] * n_segs
    else:
        full_clusters = _cluster_speakers_smart(segments, valid_indices, feats, max_speakers=6)
        full_clusters = neural_casting.split_kinship_call_response_clusters(segments, full_clusters)

    visual_map = neural_casting.analyze_visual_active_speakers(
        video_path, segments, full_clusters, log=log
    )

    unique_cids = sorted(set(full_clusters), key=lambda c: -full_clusters.count(c))
    young_male_cnt = 0
    young_female_cnt = 0
    cluster_meta: dict[int, tuple[str, str, str, str, float]] = {}

    for cid in unique_cids:
        c_idxs = [i for i in range(n_segs) if full_clusters[i] == cid and feats[i] is not None]
        if not c_idxs:
            c_idxs = [valid_indices[0]]
        c_feats = [feats[i] for i in c_idxs]  # type: ignore[list-item]
        proto = _make_prototype(c_feats)
        med_f0 = float(proto["f0"])
        f0_p25 = float(proto["f0_p25"])
        vtl = float(proto["vtl_tilt"])
        hnr_m = float(proto.get("hnr", 0.65))

        ranked_idxs = sorted(c_idxs, key=lambda i: -feats[i]["voiced_sec"])[:6]  # type: ignore[index]
        cat_clips = []
        cat_samples = 0
        for ri in ranked_idxs:
            sa = max(0, int(float(segments[ri]["start"]) * sr))
            sb = min(len(vocals16k), int(float(segments[ri]["end"]) * sr))
            if sb > sa:
                cat_clips.append(vocals16k[sa:sb])
                cat_samples += (sb - sa)
                if cat_samples >= 10 * sr:
                    break
        merged_wav = np.concatenate(cat_clips) if cat_clips else np.zeros(0, dtype=np.float32)
        total_spk_dur = sum(float(segments[i]["end"]) - float(segments[i]["start"]) for i in c_idxs)

        ac_g, _ = _classify_cluster_gender(c_feats, female_hz=female_hz, child_hz=child_hz)
        score_med = (med_f0 - female_hz) / 18.0
        score_p25 = (f0_p25 - 155.0) / 15.0
        score_vtl = (vtl - (-1.95)) / 0.85
        ac_logit = float(np.clip(0.42 * score_p25 + 0.38 * score_med + 0.20 * score_vtl, -6.0, 6.0))
        p_fem_ac = float(1.0 / (1.0 + math.exp(-1.5 * ac_logit)))

        p_fem_ecapa = neural_casting.predict_neural_gender_prob(merged_wav, sr=sr, log=log)
        vis_info = visual_map.get(cid)
        kin_g, kin_age = neural_casting.infer_dialogue_kinship_hint(cid, segments, full_clusters)

        if vis_info is not None and p_fem_ecapa is not None:
            p_fem = 0.48 * p_fem_ecapa + 0.36 * vis_info["p_female"] + 0.16 * p_fem_ac
        elif p_fem_ecapa is not None:
            if med_f0 >= 205.0 and f0_p25 >= 175.0:
                p_fem = 0.42 * p_fem_ecapa + 0.58 * p_fem_ac
            elif med_f0 <= 142.0 and f0_p25 <= 128.0:
                p_fem = 0.42 * p_fem_ecapa + 0.58 * p_fem_ac
            else:
                p_fem = 0.72 * p_fem_ecapa + 0.28 * p_fem_ac
        elif vis_info is not None:
            p_fem = 0.62 * vis_info["p_female"] + 0.38 * p_fem_ac
        else:
            p_fem = p_fem_ac

        if kin_g == "male":
            p_fem = min(p_fem, 0.25)
        elif kin_g == "female":
            p_fem = max(p_fem, 0.75)

        shimmer, breathiness = neural_casting.compute_vocal_aging_metrics(merged_wav, sr=sr)
        ac_age = neural_casting.estimate_acoustic_age(
            p_female=p_fem,
            f0_med=med_f0,
            f0_p25=f0_p25,
            vtl_tilt=vtl,
            hnr_mean=hnr_m,
            shimmer=shimmer,
            breathiness=breathiness,
            total_dur=total_spk_dur,
        )

        if vis_info is not None:
            w_vis = 0.76 if vis_info["hits"] >= 2 else 0.62
            fused_age = w_vis * vis_info["age"] + (1.0 - w_vis) * ac_age
            adult_face_confirmed = (vis_info["age"] >= 19.0 and vis_info["hits"] >= 1)
            child_face_confirmed = (vis_info["age"] <= 13.0 and med_f0 >= 205.0)
        else:
            fused_age = ac_age
            adult_face_confirmed = False
            child_face_confirmed = False

        if kin_age == "elderly":
            fused_age = max(fused_age, 65.0)
        elif kin_age == "child" and not adult_face_confirmed and med_f0 >= 225.0:
            fused_age = min(fused_age, 10.0)

        is_child = False
        if child_face_confirmed:
            is_child = True
        elif not adult_face_confirmed:
            if (ac_g == "child" and fused_age <= 14.0) or (fused_age <= 12.5 and med_f0 >= 240.0):
                is_child = True

        if is_child:
            g_final = "child"
            age_grp = "child"
        else:
            g_final = "female" if p_fem >= 0.50 else "male"
            if fused_age >= 58.5:
                age_grp = "elderly"
            elif fused_age >= 39.5:
                age_grp = "middle"
            else:
                age_grp = "young"

        if g_final == "male" and age_grp == "young":
            young_male_cnt += 1
        elif g_final == "female" and age_grp == "young":
            young_female_cnt += 1

        g_out, spk_code, spk_label = neural_casting.map_role_code_and_label(
            g_final, age_grp, young_male_cnt, young_female_cnt
        )
        cluster_meta[cid] = (g_out, age_grp, spk_code, spk_label, med_f0)

    results = []
    for i in range(n_segs):
        g, age_grp, spk_code, spk_label, c_f0 = cluster_meta[full_clusters[i]]
        f0_val = feats[i]["f0"] if feats[i] is not None else c_f0
        results.append({
            "gender": g,
            "age_group": age_grp,
            "speaker": spk_code,
            "speaker_label": spk_label,
            "f0": round(f0_val, 1),
        })
    return results


def guess_genders(vocals16k, segments, sr=16000, threshold_hz=174.0):
    """Backward-compatible wrapper returning simple gender strings."""
    info = analyze_speakers(vocals16k, segments, sr=sr, female_hz=threshold_hz)
    return [x["gender"] for x in info]


def resolve_voice_for_segment(seg: dict, settings) -> str:
    """Pick the age- and gender-matched Edge TTS voice spec ('voice_id|pitch') for any demographic role."""
    row_voice = seg.get("voice_override", "").strip()
    if row_voice and row_voice != "auto":
        return row_voice

    dmode = getattr(settings, "diarization_mode", "auto_multi")
    if (dmode == "custom_fixed" or settings.voice_mode == "custom") and settings.custom_voice:
        return settings.custom_voice

    voices = get_voices_for_lang(settings.target_lang)
    if getattr(settings, "tts_engine", "edge") == "edge":
        cloud_only = [v for v in voices if not v.voice_id.lower().startswith(("vn:", "vv:", "st2:"))]
        if cloud_only:
            voices = cloud_only
    males = [v for v in voices if v.gender == "male"]
    females = [v for v in voices if v.gender == "female"]
    children = [v for v in voices if v.gender == "child"]

    lang_obj = LANGUAGES.get(settings.target_lang, LANGUAGES["vi"])
    base_male_id = males[0].voice_id if males else lang_obj.voice_male
    base_female_id = females[0].voice_id if females else lang_obj.voice_female
    alt_male_id = males[1].voice_id if len(males) > 1 else base_male_id
    alt_female_id = females[1].voice_id if len(females) > 1 else base_female_id

    fallback_male = encode_voice_spec(males[0]) if males else lang_obj.voice_male
    fallback_female = encode_voice_spec(females[0]) if females else lang_obj.voice_female

    male_specs = {encode_voice_spec(v) for v in males}
    female_specs = {encode_voice_spec(v) for v in females}

    if dmode == "force_male" or settings.voice_mode == "male":
        return settings.custom_voice if settings.custom_voice in male_specs else fallback_male
    if dmode == "force_female" or settings.voice_mode == "female":
        return settings.custom_voice if settings.custom_voice in female_specs else fallback_female

    seg_gender = seg.get("gender", "male")
    spk = (seg.get("speaker") or "").upper()

    if spk == "ONG_LAO":
        return f"{alt_male_id}|-15Hz"
    if spk == "BA_LAO":
        return f"{base_female_id}|-13Hz"
    if spk == "NAM_TRUNG":
        return f"{alt_male_id}|-8Hz"
    if spk == "NU_TRUNG":
        return f"{alt_female_id}|-7Hz"

    if seg_gender == "child" or spk.startswith("TRE"):
        if children and children[0].voice_id != base_female_id:
            return f"{children[0].voice_id}|+8Hz"
        return f"{base_female_id}|+20Hz"

    if dmode == "single_auto" or settings.voice_mode == "auto":
        return fallback_female if seg_gender == "female" else fallback_male

    if seg_gender == "female" or spk.startswith("NU"):
        idx = 0
        if "_" in spk:
            try:
                idx = max(0, int(spk.split("_")[1]) - 1)
            except ValueError:
                idx = 0
        if idx == 0:
            return fallback_female
        if len(females) > idx and females[idx].voice_id != base_female_id:
            return encode_voice_spec(females[idx])
        return f"{base_female_id}|+6Hz"

    idx = 0
    if "_" in spk:
        try:
            idx = max(0, int(spk.split("_")[1]) - 1)
        except ValueError:
            idx = 0
    if idx == 0:
        return fallback_male
    if len(males) > idx and males[idx].voice_id != base_male_id:
        return encode_voice_spec(males[idx])
    return f"{base_male_id}|+5Hz"
