"""Unified Multi-API Gemini Omni-Harness (`dubber/gemini_hub.py` — v3.9.0).

Harnesses EVERY active quota pool in Google AI Studio beyond standard REST text generation:
1. **Decisions API (`POST /v1beta/decisions` · `gemini-decision-1` · 200 RPM / 10,000 RPD / 0 output tokens):**
   - Evaluates dubbing genre (`wuxia_historical`, `movie_drama`, `anime_cartoon`, `docu_news`, `tiktok_vlog`, `review_recap`)
     and disambiguates 7-age character roles (`TRE_1`, `NAM_1`, `NAM_TRUNG`, `ONG_LAO`, `NU_1`, `NU_TRUNG`, `BA_LAO`)
     across the entire script in ONE single ~250ms prefill pass without touching the 20-RPD text models!
2. **Embeddings API (`:batchEmbedContents` · `gemini-embedding-2` + `gemini-embedding-001` · 100 RPM / 2,000 RPD):**
   - Semantic scene-to-narration timestamp anchoring for 1.0x Movie Recap & semantic clip deduplication for Viral Shorts.
3. **Live API WebSocket (`BidiGenerateContent` · `gemini-4-live` / `gemini-3.8-live` / `gemini-3.1-flash-live-preview` /
   `gemini-2.5-flash-native-audio-latest` · UNLIMITED RPM & UNLIMITED RPD!) + REST Flash TTS (`40 RPD`):**
   - Studio-grade 24kHz Neural Multi-Character TTS (`Puck`, `Orus`, `Charon`, `Fenrir`, `Kore`, `Aoede`, `Leda`, `Zephyr`)
     with persistent per-voice TLS WebSockets, 0% local CPU/GPU load, and UNLIMITED daily quota!
   - Emergency Unlimited RPD Script Translation fallback via `outputAudioTranscription` if all REST tiers ever deplete.
4. **Cloud Speech Transcription (`gemini-transcribe-1` 300 RPD + `gemini-3.5-transcribe` 25 RPD +
   `gemini-transcribe-live-1` / `gemini-3.5-transcribe-live` UNLIMITED RPD):**
   - Fast numpy energy VAD + parallel cloud transcription for 4-core / low-VRAM machines (0% local CPU/GPU).
"""
from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import ssl
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import gemini_translate, media

SR_OUT = 44100
SR_LIVE = 24000

# Live API models ordered High -> Low (ALL carry Unlimited RPM & Unlimited RPD on Free Tier!)
LIVE_AUDIO_MODELS: List[Tuple[str, str]] = [
    ("models/gemini-4-live", "Gemini 4 Live (Unlimited)"),
    ("models/gemini-3.8-live", "Gemini 3.8 Live (Unlimited)"),
    ("models/gemini-3.1-flash-live-preview", "Gemini 3 Flash Live (Unlimited)"),
    ("models/gemini-2.5-flash-native-audio-latest", "Gemini 2.5 Flash Native Audio (1M TPM · Unlimited)"),
]

# REST Flash TTS fallback models (4 x 10 RPD = 40 RPD)
REST_TTS_MODELS: List[Tuple[str, str]] = [
    ("gemini-3.8-flash-tts", "Gemini 3.8 Flash TTS"),
    ("gemini-3.8-flash-lite-tts", "Gemini 3.8 Flash Lite TTS"),
    ("gemini-3.1-flash-tts-preview", "Gemini 3.1 Flash TTS"),
    ("gemini-2.5-flash-preview-tts", "Gemini 2.5 Flash TTS"),
]

# Cloud ASR models (300 RPD + 25 RPD + 500 RPD multimodal fallback)
CLOUD_TRANSCRIBE_MODELS: List[Tuple[str, str]] = [
    ("gemini-transcribe-1", "Gemini Transcribe 1 (300 RPD)"),
    ("gemini-3.5-transcribe", "Gemini 3.5 Transcribe"),
    ("gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite Audio"),
    ("gemini-3.1-flash-lite", "Gemini 3.1 Flash Lite Audio"),
]

LIVE_TRANSCRIBE_MODELS: List[Tuple[str, str]] = [
    ("models/gemini-transcribe-live-1", "Gemini Transcribe Live 1 (Unlimited)"),
    ("models/gemini-3.5-transcribe-live", "Gemini 3.5 Transcribe Live (Unlimited)"),
]

EMBEDDING_MODELS: List[Tuple[str, str]] = [
    ("gemini-embedding-2", "Gemini Embedding 2 (1,000 RPD)"),
    ("gemini-embedding-001", "Gemini Embedding 1 (1,000 RPD)"),
]

# 7-Age & Multi-Character Role -> Google Studio Prebuilt Voice Name
ROLE_TO_GEMINI_VOICE: Dict[str, str] = {
    "NAM_1": "Puck",         # Young male lead — bright, energetic, clear
    "NAM_2": "Orus",         # Young male 2 — natural, distinct timbre
    "NAM_3": "Puck",
    "NAM_TRUNG": "Charon",   # Middle-aged male — warm, authoritative baritone
    "ONG_LAO": "Fenrir",     # Elderly man — deep, resonant, mature
    "NU_1": "Kore",          # Young female lead — clear, expressive
    "NU_2": "Aoede",         # Young female 2 — warm, melodic
    "NU_3": "Kore",
    "NU_TRUNG": "Aoede",     # Middle-aged female — composed, rich
    "BA_LAO": "Leda",        # Elderly woman — calm, gentle, mature
    "TRE_1": "Zephyr",       # Child — bright, youthful, lively
    "SUB_1": "Kore",
}

GEMINI_VOICE_PRESETS: List[Tuple[str, str]] = [
    ("auto_roles", "🎭 Tự động phân giọng theo 7 độ tuổi & nhân vật (Puck / Kore / Charon / Fenrir / Leda / Zephyr)"),
    ("Puck", "👨 Nam trẻ sáng rõ — Puck (Thuyết minh / Phim / Vlog)"),
    ("Charon", "🧔 Nam trầm ấm — Charon (Review Phim / Tài liệu)"),
    ("Fenrir", "👴 Nam dày trầm — Fenrir (Cổ trang / Ông lão)"),
    ("Orus", "👨 Nam tự nhiên — Orus (Đối thoại / Tin tức)"),
    ("Kore", "👩 Nữ trẻ truyền cảm — Kore (Phim / Thuyết minh)"),
    ("Aoede", "👩‍💼 Nữ ấm dịu — Aoede (Kể chuyện / Đời thường)"),
    ("Leda", "👵 Nữ điềm đạm — Leda (Tâm lý / Bà lão)"),
    ("Zephyr", "🧒 Giọng tươi sáng — Zephyr (Thiếu nhi / Hoạt hình)"),
]

_ROLE_LABELS_VI: Dict[str, Tuple[str, str]] = {
    "TRE_1": ("child", "🧒 Trẻ em"),
    "NAM_1": ("male", "👨 Nam trẻ"),
    "NAM_2": ("male", "👨 Nam trẻ 2"),
    "NAM_TRUNG": ("male", "🧔 Nam trung niên"),
    "ONG_LAO": ("male", "👴 Ông lão"),
    "NU_1": ("female", "👩 Nữ trẻ"),
    "NU_2": ("female", "👩 Nữ trẻ 2"),
    "NU_TRUNG": ("female", "👩‍💼 Nữ trung niên"),
    "BA_LAO": ("female", "👵 Bà lão"),
}


# =============================================================================
# 1. PURE-STDLIB TLS WEBSOCKET CLIENT FOR GEMINI LIVE API (`BidiGenerateContent`)
# =============================================================================
class _GeminiLiveWS:
    """Lightweight RFC-6455 TLS WebSocket client for `BidiGenerateContent` (zero extra pip deps)."""

    HOST = "generativelanguage.googleapis.com"

    def __init__(self, api_key: str, timeout: float = 25.0):
        self.api_key = api_key
        self.timeout = timeout
        self._tls: Optional[ssl.SSLSocket] = None
        self._recv_buf = bytearray()

    def connect(self, setup_payload: dict) -> bool:
        path = (
            f"/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
            f"?key={urllib.parse.quote(self.api_key)}"
        )
        ctx = gemini_translate._build_ssl_context()
        raw_sock = socket.create_connection((self.HOST, 443), timeout=self.timeout)
        raw_sock.settimeout(self.timeout)
        self._tls = ctx.wrap_socket(raw_sock, server_hostname=self.HOST)
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        hs = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {self.HOST}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._tls.sendall(hs.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self._tls.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed early")
            buf += chunk
        hdr, rem = buf.split(b"\r\n\r\n", 1)
        first_line = hdr.splitlines()[0].decode("latin1", errors="ignore")
        if "101" not in first_line:
            self.close()
            raise ConnectionError(f"WebSocket HTTP {first_line}")
        self._recv_buf = bytearray(rem)

        self.send_json({"setup": setup_payload})
        op, data = self.recv_frame()
        if op == 8:
            reason = data[2:].decode("utf-8", errors="ignore") if len(data) > 2 else "closed"
            self.close()
            raise RuntimeError(f"Live setup rejected: {reason}")
        return True

    def send_json(self, obj: dict) -> None:
        if self._tls is None:
            raise ConnectionError("WebSocket not connected")
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        mask = os.urandom(4)
        n = len(payload)
        head = bytearray([0x81])
        if n < 126:
            head.append(0x80 | n)
        elif n < 65536:
            head.append(0x80 | 126)
            head.extend(struct.pack("!H", n))
        else:
            head.append(0x80 | 127)
            head.extend(struct.pack("!Q", n))
        head.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._tls.sendall(bytes(head) + masked)

    def recv_frame(self) -> Tuple[int, bytes]:
        if self._tls is None:
            return 8, b""
        while True:
            if len(self._recv_buf) >= 2:
                b0, b1 = self._recv_buf[0], self._recv_buf[1]
                opcode = b0 & 0x0F
                is_masked = (b1 & 0x80) != 0
                length = b1 & 0x7F
                idx = 2
                need_more = False
                if length == 126:
                    if len(self._recv_buf) < 4:
                        need_more = True
                    else:
                        length = struct.unpack("!H", self._recv_buf[2:4])[0]
                        idx = 4
                elif length == 127:
                    if len(self._recv_buf) < 10:
                        need_more = True
                    else:
                        length = struct.unpack("!Q", self._recv_buf[2:10])[0]
                        idx = 10
                total_need = idx + (4 if is_masked else 0) + length
                if not need_more and len(self._recv_buf) >= total_need:
                    if is_masked:
                        m = self._recv_buf[idx : idx + 4]
                        idx += 4
                        data = bytes(self._recv_buf[idx + i] ^ m[i & 3] for i in range(length))
                    else:
                        data = bytes(self._recv_buf[idx : idx + length])
                    del self._recv_buf[:total_need]
                    if opcode == 9:  # Ping -> Pong
                        self._send_pong(data)
                        continue
                    return opcode, data
            chunk = self._tls.recv(32768)
            if not chunk:
                return 8, b""
            self._recv_buf.extend(chunk)

    def _send_pong(self, payload: bytes) -> None:
        if self._tls is None:
            return
        try:
            mask = os.urandom(4)
            n = min(125, len(payload))
            head = bytearray([0x8A, 0x80 | n]) + mask
            masked = bytes(payload[i] ^ mask[i & 3] for i in range(n))
            self._tls.sendall(bytes(head) + masked)
        except Exception:
            pass

    def close(self) -> None:
        if self._tls is not None:
            try:
                self._tls.close()
            except Exception:
                pass
            self._tls = None


# =============================================================================
# 2. DECISIONS API (`gemini-decision-1` — 200 RPM | 10,000 RPD | 0 Output Tokens!)
# =============================================================================
def call_decisions_api(
    api_key: str,
    input_text: str,
    questions: Dict[str, dict],
    timeout: int = 18,
) -> Optional[Dict[str, dict]]:
    """Call `POST /v1beta/decisions` (`gemini-decision-1`). Returns `answers` dict or None on failure."""
    if not api_key or not questions or not input_text.strip():
        return None
    url = "https://generativelanguage.googleapis.com/v1beta/decisions"
    body = {
        "model": "gemini-decision-1",
        "input": input_text[:45000],
        "questions": questions,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "VideoDubber-Studio",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=gemini_translate._build_ssl_context()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("answers") or None
    except Exception:
        return None


def analyze_script_decisions(
    segments: List[dict],
    raw_api_keys: str,
    current_style: str = "auto_natural",
    allow_role_refinement: bool = True,
    log: Optional[Callable[[str], None]] = None,
) -> str:
    """Use `Gemini Decision 1` (10,000 RPD, 0 output tokens, ~250ms) to:
    1. Auto-detect exact dubbing genre when `current_style == 'auto_natural'`.
    2. Refine demographic age/gender speaker tags across speaker clusters using semantic kinship/dialogue cues!

    Mutates `segments` in-place when high-confidence role refinements apply, and returns effective `style_code`.
    """
    keys = gemini_translate.parse_api_keys(raw_api_keys)
    if not keys or not segments:
        return current_style

    # Build compact dialogue overview grouped by current speaker clusters + line indices
    preview_lines = []
    cluster_lines: Dict[str, List[int]] = {}
    for idx, s in enumerate(segments[:160]):
        txt = str(s.get("text") or "").strip()
        if not txt:
            continue
        spk = str(s.get("speaker") or "NAM_1")
        cluster_lines.setdefault(spk, []).append(idx)
        preview_lines.append(f"[{idx}] ({spk}): {txt}")

    if not preview_lines:
        return current_style

    questions: Dict[str, dict] = {}
    if current_style == "auto_natural":
        questions["genre"] = {
            "type": "choice",
            "instructions": "Which dubbing translation style best matches this video script?",
            "criteria": {
                "wuxia_historical": "Ancient historical, martial arts, wuxia, xianxia, cultivation, royal court.",
                "anime_cartoon": "Anime, cartoon, game dialogue, fantasy adventure, expressive animated characters.",
                "docu_news": "Documentary, history/science explainer, museum, news, educational commentary.",
                "review_recap": "Third-person movie recap, story summary, narrator explaining a plot.",
                "tiktok_vlog": "Short funny skit, meme, social media vlog, casual humorous street interview.",
                "sales_marketing": "Product review, commercial advertisement, shopping pitch.",
                "movie_drama": "Modern live-action movie, family/romance drama, realistic everyday dialogue.",
            },
        }

    role_criteria = {
        "TRE_1": "Child or young kid under 13 years old (calls adults mom/dad/grandpa/teacher, playful kid speech).",
        "NAM_1": "Young adult male (14-38 years old).",
        "NAM_TRUNG": "Middle-aged mature man (39-58 years old, father, boss, master, veteran).",
        "ONG_LAO": "Elderly man / grandfather / old master (60+ years old).",
        "NU_1": "Young adult female (14-38 years old).",
        "NU_TRUNG": "Middle-aged mature woman (39-58 years old, mother, aunt, senior lady).",
        "BA_LAO": "Elderly woman / grandmother (60+ years old).",
    }

    # Ask Decision-1 to verify each speaker cluster (only 1 question per cluster -> super fast & consistent!)
    tracked_clusters: List[str] = []
    if allow_role_refinement and 1 <= len(cluster_lines) <= 16:
        for spk_code in list(cluster_lines.keys())[:12]:
            sample_ids = cluster_lines[spk_code][:12]
            questions[f"role_{spk_code}"] = {
                "type": "choice",
                "instructions": (
                    f"Based on dialogue context, forms of address, and current acoustic hint '{spk_code}', "
                    f"what is the true demographic role of speaker '{spk_code}' (speaking lines {sample_ids})?"
                ),
                "criteria": role_criteria,
            }
            tracked_clusters.append(spk_code)

    if not questions:
        return current_style

    answers = None
    for k in keys:
        answers = call_decisions_api(k, "\n".join(preview_lines), questions)
        if answers:
            break

    if not answers:
        return current_style

    resolved_style = current_style
    g_ans = answers.get("genre") or {}
    g_choice = str(g_ans.get("choice") or "")
    g_conf = float(g_ans.get("confidence") or 0.0)
    if current_style == "auto_natural" and g_choice in gemini_translate.TRANSLATION_STYLES and g_conf >= 0.56:
        resolved_style = g_choice
        st_name = gemini_translate.TRANSLATION_STYLES[g_choice][0]
        if log:
            log(f"🧠 Gemini Decision 1 (10K RPD): Tự động nhận diện thể loại ➜ {st_name} (độ tin cậy {g_conf*100:.0f}%)")

    # Apply high-confidence demographic age/role upgrades (e.g., NAM_1 -> ONG_LAO / TRE_1 / NAM_TRUNG)
    upgraded_roles = 0
    for spk_code in tracked_clusters:
        ans = answers.get(f"role_{spk_code}") or {}
        new_role = str(ans.get("choice") or "")
        conf = float(ans.get("confidence") or 0.0)
        if not new_role or new_role == spk_code or new_role not in _ROLE_LABELS_VI:
            continue
        new_gender, new_lbl = _ROLE_LABELS_VI[new_role]
        cur_gender = "child" if spk_code.startswith("TRE") else ("female" if spk_code in ("NU_1", "NU_2", "NU_3", "NU_TRUNG", "BA_LAO") else "male")
        # Same-gender age refinement (e.g. NAM_1 -> ONG_LAO / NAM_TRUNG) needs >=0.68 confidence;
        # Cross-gender/child override requires very strong >=0.84 textual certainty so acoustic biometric isn't overridden lightly!
        threshold = 0.68 if (new_gender == cur_gender or new_gender == "child") else 0.84
        if conf >= threshold:
            for s in segments:
                if s.get("speaker") == spk_code:
                    s["speaker"] = new_role
                    s["gender"] = new_gender
                    s["speaker_label"] = new_lbl
            upgraded_roles += 1

    if upgraded_roles and log:
        log(f"🎭 Gemini Decision 1: Đã tinh chỉnh ngữ cảnh độ tuổi/vai vế cho {upgraded_roles} tuyến nhân vật.")

    return resolved_style


# =============================================================================
# 3. EMBEDDINGS API (`gemini-embedding-2` + `gemini-embedding-001` — 2,000 RPD)
# =============================================================================
def embed_texts(
    texts: List[str],
    raw_api_keys: str,
    dim: int = 256,
    timeout: int = 20,
) -> Optional[np.ndarray]:
    """Batch-embed `texts` into L2-normalized `(N, dim)` float32 vectors using `Gemini Embedding 2 -> 1`."""
    keys = gemini_translate.parse_api_keys(raw_api_keys)
    if not keys or not texts:
        return None

    clean_texts = [str(t or "").strip()[:1800] or "." for t in texts]
    ctx = gemini_translate._build_ssl_context()

    for k in keys:
        for mid, _mlbl in EMBEDDING_MODELS:
            try:
                all_vecs: List[List[float]] = []
                ok_all = True
                # batchEmbedContents accepts up to 100 requests per call!
                for st in range(0, len(clean_texts), 90):
                    batch = clean_texts[st : st + 90]
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{mid}:batchEmbedContents"
                    reqs = [
                        {
                            "model": f"models/{mid}",
                            "content": {"parts": [{"text": tx}]},
                            "outputDimensionality": dim,
                        }
                        for tx in batch
                    ]
                    req = urllib.request.Request(
                        url,
                        data=json.dumps({"requests": reqs}, ensure_ascii=False).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "User-Agent": "VideoDubber-Studio",
                            "x-goog-api-key": k,
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    embs = data.get("embeddings") or []
                    if len(embs) != len(batch):
                        ok_all = False
                        break
                    for e in embs:
                        all_vecs.append(e.get("values") or [])
                if ok_all and len(all_vecs) == len(clean_texts):
                    arr = np.asarray(all_vecs, dtype=np.float32)
                    norms = np.linalg.norm(arr, axis=1, keepdims=True)
                    norms = np.maximum(norms, 1e-8)
                    return arr / norms
            except Exception:
                continue
    return None


def anchor_recap_chapters_with_embeddings(
    chapters: List[dict],
    segments: List[dict],
    movie_duration: float,
    raw_api_keys: str,
    log: Optional[Callable[[str], None]] = None,
    min_time: float = 0.0,
) -> List[dict]:
    """Viterbi Global Monotonic Scene Aligner powered by `Gemini Embedding 2` (cross-lingual 256-D vectors).

    Finds the globally optimal, strictly chronological sequence of movie dialogue windows matching all
    narration beats simultaneously — completely immune to single-timestamp outliers snowballing future cuts!
    """
    if not chapters or len(segments) < 6 or not raw_api_keys:
        return chapters

    ep_span = max(30.0, float(movie_duration) - float(min_time))
    win_span = max(16.0, ep_span / 210.0)

    # Group episode transcript into ~180-220 fine-grained semantic scene windows
    windows: List[Tuple[float, float, str]] = []
    cur_txts: List[str] = []
    w_start = float(segments[0]["start"])
    w_end = float(segments[0]["end"])
    for s in segments:
        st, en = float(s["start"]), float(s["end"])
        if cur_txts and (en - w_start > win_span):
            windows.append((w_start, w_end, " ".join(cur_txts)))
            cur_txts = [str(s.get("text") or "")]
            w_start, w_end = st, en
        else:
            cur_txts.append(str(s.get("text") or ""))
            w_end = en
    if cur_txts:
        windows.append((w_start, w_end, " ".join(cur_txts)))

    if len(windows) < 3 or len(windows) > 340:
        return chapters

    combined_inputs = [ch["narration"] for ch in chapters] + [w[2] for w in windows]
    vecs = embed_texts(combined_inputs, raw_api_keys, dim=256)
    if vecs is None:
        return chapters

    n_ch = len(chapters)
    n_win = len(windows)
    ch_vecs = vecs[:n_ch]
    win_vecs = vecs[n_ch:]
    sim_mat = (ch_vecs @ win_vecs.T).astype(np.float64)  # (n_ch, n_win) cross-lingual cosine similarity

    # Normalized timeline coordinates in [0.0, 1.0]
    w_mids = np.array([(0.5 * (ws + we) - min_time) / ep_span for ws, we, _ in windows], dtype=np.float64)
    w_mids = np.clip(w_mids, 0.0, 1.0)

    emit = np.zeros((n_ch, n_win), dtype=np.float64)
    win_lowers = [w[2].lower() for w in windows]
    for i, ch in enumerate(chapters):
        orig_s = float(ch["scene_start"])
        orig_e = float(ch["scene_end"])
        llm_pos = float(np.clip((0.5 * (orig_s + orig_e) - min_time) / ep_span, 0.0, 1.0))
        uni_pos = (i + 0.5) / float(max(1, n_ch))
        # Blend LLM timestamp with uniform narrative progression so 1 outlier timestamp never poisons the prior
        exp_pos = 0.65 * llm_pos + 0.35 * uni_pos
        prior = 0.24 * np.exp(-0.5 * ((w_mids - exp_pos) / 0.20) ** 2)

        # Lexical / Proper-Noun / Number match bonus when transcript & narration share tokens
        toks = [tk.lower() for tk in re.findall(r"[0-9A-Za-zÀ-ỹ]{4,}", ch["narration"])][:10]
        lex_bonus = np.zeros(n_win, dtype=np.float64)
        if toks:
            for j, w_low in enumerate(win_lowers):
                hits = sum(1 for tk in toks if tk in w_low)
                if hits:
                    lex_bonus[j] = min(0.10, hits * 0.035)
        emit[i] = sim_mat[i] + prior + lex_bonus

    # Viterbi Dynamic Programming: find globally optimal monotonic window path `0 <= best_w[0] <= ... <= best_w[n_ch-1]`
    dp = np.full((n_ch, n_win), -1e9, dtype=np.float64)
    back = np.zeros((n_ch, n_win), dtype=np.int32)
    dp[0] = emit[0]

    avg_step = max(1.0, n_win / float(max(1, n_ch)))
    same_win_pen = -0.06 if n_win >= n_ch else -0.01
    max_free_jump = 3.0 * avg_step + 4.0

    j_idx = np.arange(n_win, dtype=np.float64)
    for i in range(1, n_ch):
        prev_dp = dp[i - 1]
        for j in range(n_win):
            steps = j - j_idx[: j + 1]
            trans = np.zeros(j + 1, dtype=np.float64)
            trans[-1] = same_win_pen  # step == 0
            big = steps > max_free_jump
            if np.any(big):
                trans[big] = -0.04 * (steps[big] - max_free_jump) / avg_step
            cand_scores = prev_dp[: j + 1] + trans
            best_jp = int(np.argmax(cand_scores))
            dp[i, j] = emit[i, j] + cand_scores[best_jp]
            back[i, j] = best_jp

    best_path = [0] * n_ch
    best_path[-1] = int(np.argmax(dp[-1]))
    for i in range(n_ch - 1, 0, -1):
        best_path[i - 1] = int(back[i, best_path[i]])

    adjusted = 0
    for i, ch in enumerate(chapters):
        wi = best_path[i]
        ws, we, _ = windows[wi]
        orig_s = float(ch["scene_start"])
        orig_e = float(ch["scene_end"])
        orig_span = max(10.0, min(75.0, orig_e - orig_s))

        # Only snap if semantic match is meaningful (>=0.44) OR original timestamp violated monotonic window order
        next_ws = windows[best_path[i + 1]][0] if (i + 1 < n_ch and best_path[i + 1] > wi) else min(movie_duration, we + 18.0)
        prev_we = chapters[i - 1]["scene_start"] + 1.5 if i > 0 else min_time
        if float(sim_mat[i, wi]) >= 0.44 or orig_s < prev_we or orig_s > next_ws + 20.0:
            new_s = round(max(min_time, prev_we if ws < prev_we else ws), 2)
            natural_hi = max(we, min(movie_duration, max(next_ws, new_s + orig_span)))
            new_e = round(min(movie_duration, max(new_s + 6.0, natural_hi)), 2)
            if abs(new_s - orig_s) >= 2.0:
                adjusted += 1
            ch["scene_start"] = new_s
            ch["scene_end"] = new_e

    if log:
        log(f"🧭 Viterbi + Gemini Embedding 2: Đã căn chỉnh toàn cục {n_ch} phân cảnh ({adjusted} cảnh tinh chỉnh khớp sát lời bình, 0% trượt dây chuyền)!")
    return chapters


def deduplicate_clips_semantically(
    clips: List[dict],
    raw_api_keys: str,
    max_clips: int,
) -> List[dict]:
    """Filter out redundant Viral Shorts candidates whose titles+reasons have >0.90 cosine similarity."""
    if len(clips) <= 2 or not raw_api_keys:
        return clips[:max_clips]
    vecs = embed_texts([f"{c.get('title', '')} — {c.get('reason', '')}" for c in clips], raw_api_keys, dim=256)
    if vecs is None:
        return clips[:max_clips]
    kept_indices: List[int] = []
    for i in range(len(clips)):
        if any(float(np.dot(vecs[i], vecs[j])) > 0.90 for j in kept_indices):
            continue
        kept_indices.append(i)
        if len(kept_indices) >= max_clips:
            break
    return [clips[i] for i in kept_indices]


# =============================================================================
# 4. GEMINI 4 LIVE UNLIMITED TTS (`BidiGenerateContent` + REST Flash TTS Fallback)
# =============================================================================
def _resample_linear(pcm_f32: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or pcm_f32.size == 0:
        return pcm_f32
    new_len = max(1, int(round(pcm_f32.size * target_sr / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, num=pcm_f32.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(x_new, x_old, pcm_f32).astype(np.float32)


def _trim_silence_f32(wav_f32: np.ndarray, sr: int, thresh: float = 0.0020) -> np.ndarray:
    """Adaptive RMS silence trimmer & internal dead-air compressor:
    - Adapts above synthetic Live room-tone hiss (~0.004-0.008) so 10-20s breathing tails are stripped cleanly.
    - Preserves 48ms pre-roll and 135ms trailing consonant release tail.
    - Compresses any internal >0.60s hesitation pause inside a single clause down to a natural 0.26s breath."""
    if wav_f32.size < int(sr * 0.08):
        return wav_f32
    hop = max(1, int(sr * 0.02))  # 20ms window
    n_fr = wav_f32.size // hop
    if n_fr < 4:
        return wav_f32
    frames = wav_f32[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p92 = float(np.percentile(rms, 92))
    eff_th = max(float(thresh), 0.0075, min(0.026, p92 * 0.085))

    act_fr = np.flatnonzero(rms > eff_th)
    if act_fr.size == 0:
        idx_raw = np.flatnonzero(np.abs(wav_f32) > max(thresh, 0.0035))
        if idx_raw.size == 0:
            return wav_f32[: int(sr * 0.12)]
        s0 = max(0, int(idx_raw[0]) - int(sr * 0.048))
        s1 = min(wav_f32.size, int(idx_raw[-1]) + int(sr * 0.135))
        return wav_f32[s0:s1]

    s0 = max(0, int(act_fr[0] * hop) - int(sr * 0.048))
    s1 = min(wav_f32.size, int((act_fr[-1] + 1) * hop) + int(sr * 0.135))
    trimmed = wav_f32[s0:s1]

    # Collapse any abnormal internal dead-air gap (> 0.60s = 30 frames) down to 0.26s (13 frames)
    n_tr = trimmed.size // hop
    if n_tr >= 35:
        fr_tr = trimmed[: n_tr * hop].reshape(n_tr, hop)
        rms_tr = np.sqrt(np.mean(fr_tr * fr_tr, axis=1) + 1e-12)
        is_speech = rms_tr > (eff_th * 0.85)
        kept_chunks: List[np.ndarray] = []
        run_start = 0
        in_sil = not bool(is_speech[0])
        for fi in range(1, n_tr):
            cur_sil = not bool(is_speech[fi])
            if cur_sil != in_sil:
                seg_samples = trimmed[run_start * hop : fi * hop]
                if in_sil and (fi - run_start) > 30:
                    kept_chunks.append(seg_samples[: 13 * hop])
                else:
                    kept_chunks.append(seg_samples)
                run_start = fi
                in_sil = cur_sil
        tail_samples = trimmed[run_start * hop :]
        if in_sil and (n_tr - run_start) > 30:
            kept_chunks.append(tail_samples[: 13 * hop])
        else:
            kept_chunks.append(tail_samples)
        if kept_chunks:
            trimmed = np.concatenate(kept_chunks).astype(np.float32)
    return trimmed


_LEAKED_PROMPT_PATTERNS = (
    "say naturally",
    "climax expression",
    "mysterious expression",
    "sad expression",
    "humorous expression",
    "whisper expression",
    "neutral expression",
    "cinema narrator",
    "deeper secret",
    "emotional weight",
    "concluding segment",
    "heartfelt style",
    "empathetic",
    "director style",
)


def _check_gemini_utterance_completeness(expected_text: str, transcript_text: str, dur_sec: float) -> Tuple[bool, float]:
    """Closed-Loop Two-Sided Verifier (Anti-Word-Drop AND Anti-Repetition / Anti-Prompt-Leak):
    1. Rejects clipped/dropped speech (`dur_sec < min_expected` or `len_ratio < 0.80`).
    2. Rejects repeated/babbled multi-take speech (`dur_sec > max_expected`, `len_ratio > 1.26`, or duplicate 4-grams).
    3. Rejects leaked English director/thinking commentary."""
    exp_clean = re.sub(r"[^\w\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+", " ", expected_text.lower()).strip()
    if not exp_clean:
        return True, 1.0

    cjk_chars = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", exp_clean)
    words = [w for w in exp_clean.split() if w]

    # 1. Strict Acoustic Lower AND Upper Duration Bounds (catches repeats even when transcript is omitted!)
    if len(cjk_chars) >= 4:
        min_expected_dur = len(cjk_chars) * 0.075
        max_expected_dur = max(2.4, len(cjk_chars) * 0.31 + 1.25)
    else:
        min_expected_dur = len(words) * 0.125
        max_expected_dur = max(2.4, len(words) * 0.54 + 1.25)

    if min_expected_dur >= 0.45 and dur_sec < min_expected_dur * 0.72:
        return False, dur_sec / max(0.1, min_expected_dur)
    if dur_sec > max_expected_dur:
        return False, 0.15

    tr_raw_low = (transcript_text or "").lower()
    for leak_kw in _LEAKED_PROMPT_PATTERNS:
        if leak_kw in tr_raw_low and leak_kw not in exp_clean:
            return False, 0.0

    tr_clean = re.sub(r"[^\w\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+", " ", tr_raw_low).strip()
    if not tr_clean:
        return True, 0.92

    if len(cjk_chars) >= 4:
        tr_cjk = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", tr_clean)
        ratio = len(tr_cjk) / float(max(1, len(cjk_chars)))
        if ratio > 1.30:
            return False, 0.15
        return ratio >= 0.78, min(1.0, ratio)

    if len(words) <= 2:
        return (0.20 <= dur_sec <= 2.6), 1.0

    tr_words = [w for w in tr_clean.split() if w]
    len_ratio = len(tr_words) / float(max(1, len(words)))
    # Upper-bound guard: > 1.26x words means the model repeated a clause or hallucinated commentary!
    if len_ratio > 1.26:
        return False, 0.15

    # Duplicate 4-gram guard: catches partial clause repetition (e.g. dropped first half, repeated second half twice)
    if len(tr_words) >= 8:
        exp_ngrams: Dict[Tuple[str, ...], int] = {}
        for i in range(max(0, len(words) - 3)):
            ng = tuple(words[i : i + 4])
            exp_ngrams[ng] = exp_ngrams.get(ng, 0) + 1
        tr_ngrams: Dict[Tuple[str, ...], int] = {}
        for i in range(len(tr_words) - 3):
            ng = tuple(tr_words[i : i + 4])
            tr_ngrams[ng] = tr_ngrams.get(ng, 0) + 1
            if tr_ngrams[ng] > exp_ngrams.get(ng, 0) and tr_ngrams[ng] >= 2:
                return False, 0.12

    exp_set = set(words)
    overlap = sum(1 for w in exp_set if w in set(tr_words)) / float(max(1, len(exp_set)))
    score = 0.55 * min(1.0, len_ratio) + 0.45 * overlap
    return (len_ratio >= 0.80 and score >= 0.78), score


def _apply_speed_pitch_ffmpeg(
    mono_44k: np.ndarray,
    speed: float = 1.0,
    pitch_hz: int = 0,
) -> np.ndarray:
    """Apply clean FFmpeg `asetrate` + `atempo` when user adjusts speed != 1.0 or pitch != 0."""
    sp = float(np.clip(speed, 0.55, 2.2))
    ph = int(np.clip(pitch_hz, -24, 24))
    if abs(sp - 1.0) < 0.02 and ph == 0:
        return mono_44k

    pitch_ratio = 2.0 ** (ph / 240.0) if ph != 0 else 1.0
    eff_tempo = sp / pitch_ratio
    af_parts = []
    if abs(pitch_ratio - 1.0) >= 0.005:
        af_parts.append(f"asetrate={int(round(SR_OUT * pitch_ratio))},aresample={SR_OUT}")
    rem = eff_tempo
    while rem > 2.0:
        af_parts.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        af_parts.append("atempo=0.5")
        rem /= 0.5
    if abs(rem - 1.0) >= 0.01:
        af_parts.append(f"atempo={rem:.4f}")
    if not af_parts:
        return mono_44k

    pcm_i16 = (np.clip(mono_44k, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    import subprocess
    p = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-f", "s16le", "-ar", str(SR_OUT), "-ac", "1", "-i", "pipe:0",
            "-af", ",".join(af_parts),
            "-f", "f32le", "-ar", str(SR_OUT), "-ac", "1", "pipe:1",
        ],
        input=pcm_i16,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=media._worker_creationflags() if hasattr(media, "_worker_creationflags") else 0,
    )
    if p.returncode == 0 and len(p.stdout) >= 16:
        return np.frombuffer(p.stdout, dtype=np.float32).copy()
    return mono_44k


class _LiveVoiceActorPool:
    """Maintains persistent WebSocket `BidiGenerateContent` sessions per prebuilt voice (`Unlimited RPD`!)
    with periodic prosody reset (every 15 turns) and breath-clause splitting so long paragraphs NEVER truncate."""

    def __init__(self, api_keys: List[str]):
        self.api_keys = api_keys
        self._sessions: Dict[str, Tuple[_GeminiLiveWS, str]] = {}
        self._turn_counts: Dict[str, int] = {}

    def _open_for_voice(self, voice_name: str) -> Optional[Tuple[_GeminiLiveWS, str]]:
        sys_inst = (
            "You are a pure verbatim text-to-speech voiceover engine. "
            "Read aloud ONLY the exact text provided by the user, from the first word to the last word, in a warm, natural human narrator voice. "
            "STRICT RULES: Read the text ONCE AND ONLY ONCE. NEVER repeat any word, clause, or sentence. "
            "NEVER add intros, explanations, thoughts, or commentary in any language."
        )
        for k in self.api_keys:
            for mid, mlbl in LIVE_AUDIO_MODELS:
                # Gemini 4 / 3.8 Live require `thinkingLevel: MINIMAL`; Gemini 3.1 / 2.5 Live accept `thinkingBudget: 0`
                is_gen4 = ("gemini-4" in mid) or ("gemini-3.8" in mid)
                think_variants = (
                    ({"thinkingLevel": "MINIMAL"}, None)
                    if is_gen4
                    else ({"thinkingBudget": 0}, None)
                )
                for t_cfg in think_variants:
                    ws = _GeminiLiveWS(k, timeout=24.0)
                    try:
                        gen_cfg: Dict[str, object] = {
                            "responseModalities": ["AUDIO"],
                            "temperature": 0.12,
                            "speechConfig": {
                                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}}
                            },
                        }
                        if t_cfg is not None:
                            gen_cfg["thinkingConfig"] = t_cfg
                        ws.connect({
                            "model": mid,
                            "generationConfig": gen_cfg,
                            "systemInstruction": {"parts": [{"text": sys_inst}]},
                            "outputAudioTranscription": {},
                        })
                        self._turn_counts[voice_name] = 0
                        return ws, mlbl
                    except Exception:
                        ws.close()
                        continue
        return None

    def _speak_single_clause_44k(
        self,
        clause_txt: str,
        voice_name: str,
        emotion: str = "neutral",
    ) -> Tuple[Optional[np.ndarray], str]:
        from . import emotion_director

        clean = str(clause_txt or "").strip()
        if not clean:
            return np.zeros(int(SR_OUT * 0.08), dtype=np.float32), "empty"

        # Pre-normalize Vietnamese numbers, scores (`8.5/10`), percentages & acronyms so Gemini NEVER skips them!
        has_vi = bool(re.search(r"[ăâđêôơưĂÂĐÊÔƠƯàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủủúụừửữứựỳỷỹýỵ]", clean))
        if has_vi:
            clean = emotion_director.normalize_vietnamese_for_tts(clean, preserve_emotion_tags=False)
        # Strip trailing comma/colon/dash cleanly before ensuring sentence-final punctuation (never create `,.`)
        clean = clean.rstrip(" ,;:—–-")
        if clean and clean[-1] not in ".!?。！？…":
            clean = clean + "."
        if not clean:
            return np.zeros(int(SR_OUT * 0.08), dtype=np.float32), "empty"

        # ALWAYS use a clean 1-turn stateless session per sentence so conversational history NEVER causes multi-take repeats!
        if voice_name in self._sessions:
            old_ws, _ = self._sessions.pop(voice_name)
            old_ws.close()
            self._turn_counts[voice_name] = 0

        best_valid_partial: Optional[Tuple[float, np.ndarray, str]] = None

        # 1. Try dedicated stateless REST Flash TTS first when available (100% immune to conversational thinking & multi-take repeats),
        #    OR Live 1-turn stateless WebSocket (Unlimited RPD) with strict 2-sided anti-repeat guard!
        for attempt in range(2):
            sess = self._open_for_voice(voice_name)
            if sess is None:
                break
            ws, mlbl = sess
            try:
                # Send 100% PURE target text — NEVER embed English `<DIRECTOR>` or meta tags in user content!
                ws.send_json({
                    "clientContent": {
                        "turns": [{"role": "user", "parts": [{"text": clean}]}],
                        "turnComplete": True,
                    }
                })
                pcm_parts: List[bytes] = []
                transcript_parts: List[str] = []
                got_turn_complete = False
                for _ in range(900):
                    op, d = ws.recv_frame()
                    if op == 8:
                        raise ConnectionError("Live WS closed mid-utterance")
                    obj = json.loads(d.decode("utf-8", errors="ignore"))
                    sc = obj.get("serverContent") or {}
                    if "outputTranscription" in sc:
                        t_piece = (sc.get("outputTranscription") or {}).get("text") or ""
                        if t_piece:
                            transcript_parts.append(t_piece)
                    for p in (sc.get("modelTurn") or {}).get("parts") or []:
                        # NEVER include internal reasoning / thought audio frames!
                        if p.get("thought"):
                            continue
                        inl = p.get("inlineData")
                        if inl and inl.get("data"):
                            pcm_parts.append(base64.b64decode(inl["data"]))
                    if sc.get("turnComplete"):
                        got_turn_complete = True
                        break
                ws.close()
                if not got_turn_complete:
                    raise RuntimeError("Live WS stream exceeded frame limit without turnComplete")
                raw_pcm = b"".join(pcm_parts)
                if len(raw_pcm) < 480:
                    raise RuntimeError("Empty audio chunk")
                f32_24k = np.frombuffer(raw_pcm[: len(raw_pcm) - (len(raw_pcm) % 2)], dtype=np.int16).astype(np.float32) / 32768.0
                f32_24k = _trim_silence_f32(f32_24k, SR_LIVE)
                f32_44k = _resample_linear(f32_24k, SR_LIVE, SR_OUT)

                spoken_tr = "".join(transcript_parts).strip()
                dur_s = f32_44k.size / float(SR_OUT)
                is_complete, cov_score = _check_gemini_utterance_completeness(clean, spoken_tr, dur_s)
                if is_complete:
                    return f32_44k, mlbl
                # Only keep partial candidate if it did NOT fail the repetition/leak check (`cov_score > 0.45`)!
                if cov_score > 0.45 and (best_valid_partial is None or cov_score > best_valid_partial[0]):
                    best_valid_partial = (cov_score, f32_44k, mlbl)
            except Exception:
                try:
                    ws.close()
                except Exception:
                    pass
                continue

        # 2. Fallback to stateless REST Flash TTS using the EXACT SAME `voice_name` and PURE `{clean}` text (NO English prefix!)
        ctx = gemini_translate._build_ssl_context()
        for k in self.api_keys:
            for mid, mlbl in REST_TTS_MODELS:
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{mid}:generateContent"
                    body = {
                        "contents": [{"role": "user", "parts": [{"text": clean}]}],
                        "generationConfig": {
                            "responseModalities": ["AUDIO"],
                            "speechConfig": {
                                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}}
                            },
                        },
                    }
                    req = urllib.request.Request(
                        url,
                        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                        headers={"Content-Type": "application/json", "x-goog-api-key": k},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=28, context=ctx) as resp:
                        rj = json.loads(resp.read().decode("utf-8"))
                    parts_resp = (((rj.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
                    b64 = ""
                    for pr in parts_resp:
                        if pr.get("thought"):
                            continue
                        b64 = (pr.get("inlineData") or {}).get("data") or ""
                        if b64:
                            break
                    if not b64:
                        continue
                    raw_bytes = base64.b64decode(b64)
                    if raw_bytes[:4] == b"RIFF":
                        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                            sr_w = wf.getframerate()
                            pcm_w = wf.readframes(wf.getnframes())
                        f32 = np.frombuffer(pcm_w, dtype=np.int16).astype(np.float32) / 32768.0
                    else:
                        sr_w = SR_LIVE
                        f32 = np.frombuffer(raw_bytes[: len(raw_bytes) - (len(raw_bytes) % 2)], dtype=np.int16).astype(np.float32) / 32768.0
                    f32 = _trim_silence_f32(f32, sr_w)
                    f32_44k = _resample_linear(f32, sr_w, SR_OUT)
                    ok_rest, _ = _check_gemini_utterance_completeness(clean, "", f32_44k.size / float(SR_OUT))
                    if ok_rest:
                        return f32_44k, mlbl
                except Exception:
                    continue

        if best_valid_partial is not None:
            return best_valid_partial[1], best_valid_partial[2]
        return None, ""

    def speak_mono_44k(self, text: str, voice_name: str, emotion: str = "auto") -> Tuple[Optional[np.ndarray], str]:
        from . import emotion_director, tts as tts_mod
        clean = str(text or "").strip()
        if not clean:
            return np.zeros(int(SR_OUT * 0.1), dtype=np.float32), "empty"

        # Use wider balanced sentence chunks (<=210 chars) so full multi-clause sentences flow naturally in 1-2 turns!
        clauses = tts_mod.split_narration_into_breath_clauses(clean, max_chars=210)
        if not clauses:
            return np.zeros(int(SR_OUT * 0.1), dtype=np.float32), "empty"

        emo_cadence = {
            "neutral": 1.00,
            "mysterious": 0.96,
            "climax": 1.05,
            "sad": 0.94,
            "humorous": 1.03,
            "whisper": 0.94,
        }

        parts: List[np.ndarray] = []
        used_lbl = ""
        clause_emos = [emotion_director.detect_line_emotion(cl, explicit_emotion=emotion) for cl in clauses]
        for idx_c, (cl, cl_emo) in enumerate(zip(clauses, clause_emos)):
            arr, mlbl = self._speak_single_clause_44k(cl, voice_name, emotion=cl_emo)
            if arr is None or arr.size < 80:
                return None, used_lbl
            cad = emo_cadence.get(cl_emo, 1.00)
            if abs(cad - 1.0) >= 0.025:
                arr = _apply_speed_pitch_ffmpeg(arr, speed=cad, pitch_hz=0)
            arr = emotion_director.apply_studio_vocal_warmth(arr, emotion=cl_emo, sr=SR_OUT)
            if mlbl and not used_lbl:
                used_lbl = mlbl
            if parts:
                prev_cl = clauses[idx_c - 1]
                parts.append(emotion_director.compute_dynamic_pause_samples(prev_cl, next_emotion=cl_emo, sr=SR_OUT))
            parts.append(arr)
        joined = np.concatenate(parts) if len(parts) > 1 else parts[0]
        return tts_mod.normalize_narrator_loudness(joined, target_rms=0.195), used_lbl

    def close_all(self) -> None:
        for ws, _ in self._sessions.values():
            ws.close()
        self._sessions.clear()


def synthesize_gemini_voice_sample(
    text: str,
    raw_api_keys: str,
    voice_preset: str = "Puck",
    speech_speed: float = 1.0,
    pitch_hz: int = 0,
    out_wav_path: Optional[str] = None,
    emotion: str = "auto",
) -> str:
    """Synthesize a single preview/narration WAV via `Gemini 4 Live (Unlimited RPD)` -> `Flash TTS`."""
    keys = gemini_translate.parse_api_keys(raw_api_keys)
    if not keys:
        raise RuntimeError("Chưa nhập khóa Gemini API! Hãy bấm '🔑 Gemini API' ở cột trái để nhập khóa.")
    v_name = "Puck" if voice_preset in ("", "auto", "auto_roles") else voice_preset
    pool = _LiveVoiceActorPool(keys)
    try:
        mono, _mlbl = pool.speak_mono_44k(text, v_name, emotion=emotion)
        if mono is None or mono.size < 100:
            raise RuntimeError("Không nhận được âm thanh từ Gemini Live / Flash TTS.")
        mono = _apply_speed_pitch_ffmpeg(mono, speed=speech_speed, pitch_hz=pitch_hz)
        from . import tts as tts_mod
        mono = tts_mod.normalize_narrator_loudness(mono, target_rms=0.195)
        if not out_wav_path:
            import tempfile
            out_wav_path = os.path.join(tempfile.gettempdir(), f"vd_gem_live_prev_{int(time.time()*1000)}.wav")
        media.save_wav(out_wav_path, mono[None, :], SR_OUT)
        return out_wav_path
    finally:
        pool.close_all()


def synthesize_track_gemini_live(
    segments: List[dict],
    total_duration: float,
    raw_api_keys: str,
    cache_dir: Optional[str] = None,
    voice_preset: str = "auto_roles",
    max_speedup: float = 1.32,
    min_gap_ms: int = 220,
    speech_speed: float = 1.0,
    pitch_hz: int = 0,
    log: Callable[[str], None] = print,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[np.ndarray, List[dict]]:
    """Synthesize full multi-character dubbed audio track via `Gemini 4 Live (Unlimited RPD)` WebSocket pool
    with 0% CPU/GPU load, automatic 7-age character voice mapping, per-line disk cache, and 1-D mono return."""
    import hashlib
    keys = gemini_translate.parse_api_keys(raw_api_keys)
    if not keys:
        raise RuntimeError("Chưa nhập khóa Gemini API để dùng Giọng Gemini 4 Live AI.")

    c_dir = Path(cache_dir) if cache_dir else None
    if c_dir is not None:
        c_dir.mkdir(parents=True, exist_ok=True)

    total_samples = max(int(math.ceil(total_duration * SR_OUT)) + SR_OUT * 2, SR_OUT)
    track = np.zeros(total_samples, dtype=np.float32)
    tinfo: List[dict] = []
    min_gap_sec = max(0.06, float(min_gap_ms) / 1000.0)

    pool = _LiveVoiceActorPool(keys)
    used_model = ""
    cursor_sec = 0.0
    n_segs = len(segments)
    cache_hits = 0

    log("✨ Gemini 4 Live Neural TTS (Unlimited RPD · 0% tải CPU/GPU): Đang thu âm đa nhân vật...")
    try:
        for idx, s in enumerate(segments):
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy lồng tiếng Gemini Live")
            txt = str(s.get("translation") or s.get("text") or "").strip()
            st_orig = float(s.get("start", 0.0))
            en_orig = float(s.get("end", st_orig + 1.5))
            next_orig = float(segments[idx + 1]["start"]) if idx + 1 < n_segs else (total_duration - 0.05)

            if not txt:
                s["dub_start"] = st_orig
                s["dub_end"] = en_orig
                tinfo.append({"speed": 1.0})
                continue

            if voice_preset in ("", "auto", "auto_roles"):
                spk_code = str(s.get("speaker") or "NAM_1")
                v_name = ROLE_TO_GEMINI_VOICE.get(spk_code, "Kore" if s.get("gender") == "female" else "Puck")
            else:
                v_name = voice_preset

            mono: Optional[np.ndarray] = None
            c_file: Optional[Path] = None
            if c_dir is not None:
                h_key = hashlib.md5(f"v441|{v_name}|{txt}".encode("utf-8")).hexdigest()[:16]
                c_file = c_dir / f"gl3_{h_key}.npy"
                if c_file.is_file():
                    try:
                        cached_arr = np.load(str(c_file))
                        if cached_arr.ndim == 1 and cached_arr.size >= 80:
                            mono = cached_arr.astype(np.float32)
                            cache_hits += 1
                    except Exception:
                        mono = None

            if mono is None:
                mono, mlbl = pool.speak_mono_44k(txt, v_name)
                if mlbl and not used_model:
                    used_model = mlbl
                    log(f"  🎙 Đã kết nối luồng giọng trực tiếp: {used_model}")
                if mono is not None and mono.size >= 80 and c_file is not None:
                    try:
                        np.save(str(c_file), mono.astype(np.float32))
                    except Exception:
                        pass

            if mono is None or mono.size < 80:
                from . import tts as edge_mod
                v_edge = s.get("voice") or "vi-VN-HoaiMyNeural"
                tmp_arr = edge_mod._synth_one_edge_f32(txt, v_edge) if hasattr(edge_mod, "_synth_one_edge_f32") else np.zeros(int(SR_OUT * 0.4), dtype=np.float32)
                mono = tmp_arr

            if abs(speech_speed - 1.0) >= 0.02 or pitch_hz != 0:
                mono = _apply_speed_pitch_ffmpeg(mono, speed=speech_speed, pitch_hz=pitch_hz)

            place_start = max(st_orig, cursor_sec)
            avail_slot = max(0.35, next_orig - place_start - min_gap_sec)
            raw_dur = mono.size / float(SR_OUT)
            req_speed = 1.0
            if raw_dur > avail_slot * 1.03:
                req_speed = min(float(max_speedup), raw_dur / avail_slot)
                if req_speed > 1.03:
                    mono = _apply_speed_pitch_ffmpeg(mono, speed=req_speed, pitch_hz=0)

            final_dur = mono.size / float(SR_OUT)
            p_i0 = int(round(place_start * SR_OUT))
            p_i1 = p_i0 + mono.size
            if p_i1 > track.size:
                track = np.pad(track, (0, p_i1 - track.size + SR_OUT))
            # Smooth 12ms fade-in/out to prevent clicks
            fade_n = min(int(SR_OUT * 0.012), mono.size // 4)
            if fade_n > 4:
                mono = mono.copy()
                mono[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
                mono[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
            track[p_i0:p_i1] += mono

            place_end = place_start + final_dur
            s["dub_start"] = round(place_start, 3)
            s["dub_end"] = round(place_end, 3)
            cursor_sec = place_end + min_gap_sec
            tinfo.append({"speed": req_speed})

            if progress:
                progress((idx + 1) / float(max(1, n_segs)))
    finally:
        pool.close_all()

    if cache_hits:
        log(f"  ⚡ Kế thừa {cache_hits}/{n_segs} câu đọc Gemini Live đã lưu đệm.")
    target_n = int(math.ceil(max(total_duration, cursor_sec) * SR_OUT))
    track = np.clip(track[: max(1, min(track.size, target_n))], -0.98, 0.98).astype(np.float32)
    return track, tinfo


def translate_batch_via_live_ws(
    api_key: str,
    sys_prompt: str,
    user_prompt: str,
    timeout: float = 45.0,
) -> Tuple[bool, str, str]:
    """Emergency Unlimited-RPD text translation fallback via `Gemini 4 Live` / `Gemini 3.8 Live`
    `outputAudioTranscription` if all 10 REST `generateContent` tiers ever hit daily limits."""
    for mid, mlbl in LIVE_AUDIO_MODELS[:3]:
        ws = _GeminiLiveWS(api_key, timeout=timeout)
        try:
            ws.connect({
                "model": mid,
                "generationConfig": {"responseModalities": ["AUDIO"], "temperature": 0.2},
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "outputAudioTranscription": {},
            })
            ws.send_json({
                "clientContent": {
                    "turns": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "turnComplete": True,
                }
            })
            chunks: List[str] = []
            for _ in range(260):
                op, d = ws.recv_frame()
                if op == 8:
                    break
                obj = json.loads(d.decode("utf-8", errors="ignore"))
                sc = obj.get("serverContent") or {}
                if "outputTranscription" in sc:
                    chunks.append(sc["outputTranscription"].get("text", ""))
                for p in (sc.get("modelTurn") or {}).get("parts") or []:
                    if "text" in p and not p.get("thought", False):
                        chunks.append(p["text"])
                if sc.get("turnComplete"):
                    break
            out = "".join(chunks).strip()
            if out:
                return True, out, mlbl
        except Exception:
            continue
        finally:
            ws.close()
    return False, "", "Live WS unavailable"


# =============================================================================
# 5. CLOUD SPEECH TRANSCRIPTION (`Gemini Transcribe 1` 300 RPD + Live Unlimited)
# =============================================================================
def _detect_speech_intervals_16k(pcm_f32: np.ndarray, sr: int = 16000) -> List[Tuple[float, float]]:
    """Fast numpy RMS energy VAD splitting 16kHz audio into natural utterance intervals `(0.45s .. 14.0s)`."""
    hop = int(sr * 0.02)  # 20ms frame
    if pcm_f32.size < hop * 10:
        dur = pcm_f32.size / float(sr)
        return [(0.0, dur)] if dur > 0.2 else []

    n_fr = pcm_f32.size // hop
    frames = pcm_f32[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    p25 = float(np.percentile(rms, 25))
    p85 = float(np.percentile(rms, 85))
    thresh = max(0.0035, min(0.028, p25 * 1.8 + (p85 - p25) * 0.10))

    active = rms >= thresh
    # Bridge short internal pauses <= 360ms (18 frames)
    gap_run = 0
    for i in range(n_fr):
        if active[i]:
            if 0 < gap_run <= 18:
                active[i - gap_run : i] = True
            gap_run = 0
        else:
            gap_run += 1

    intervals: List[Tuple[float, float]] = []
    in_seg = False
    seg_s = 0
    for i in range(n_fr):
        if active[i] and not in_seg:
            in_seg = True
            seg_s = i
        elif not active[i] and in_seg:
            in_seg = False
            dur_fr = i - seg_s
            if dur_fr >= 14:  # >= 280ms
                t0 = max(0.0, (seg_s * hop) / float(sr) - 0.16)
                t1 = min(pcm_f32.size / float(sr), (i * hop) / float(sr) + 0.34)
                intervals.append((round(t0, 3), round(t1, 3)))
    if in_seg and (n_fr - seg_s) >= 14:
        t0 = max(0.0, (seg_s * hop) / float(sr) - 0.16)
        t1 = pcm_f32.size / float(sr)
        intervals.append((round(t0, 3), round(t1, 3)))

    # Split overly long >14s monologues at local RMS minima so timestamps stay tight for dubbing!
    final_ivs: List[Tuple[float, float]] = []
    for t0, t1 in intervals:
        cur = t0
        while t1 - cur > 14.0:
            search_lo = int((cur + 6.5) * sr / hop)
            search_hi = min(n_fr - 1, int((cur + 13.0) * sr / hop))
            if search_hi > search_lo:
                split_fr = search_lo + int(np.argmin(rms[search_lo:search_hi]))
                split_t = round((split_fr * hop) / float(sr), 3)
            else:
                split_t = round(cur + 10.0, 3)
            final_ivs.append((cur, split_t))
            cur = split_t
        if t1 - cur >= 0.35:
            final_ivs.append((cur, t1))
    return final_ivs


def _pcm16k_slice_to_wav_b64(pcm_f32: np.ndarray, t0: float, t1: float, sr: int = 16000) -> str:
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(pcm_f32.size, int(round(t1 * sr)))
    pcm_i16 = (np.clip(pcm_f32[i0:i1], -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_i16)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def transcribe_with_gemini_cloud(
    wav_path: str | Path,
    language: Optional[str],
    raw_api_keys: str,
    log: Callable[[str], None] = print,
    progress: Optional[Callable[[float], None]] = None,
    total_duration: Optional[float] = None,
) -> Tuple[List[dict], str]:
    """Zero-CPU / Zero-VRAM Cloud Speech Recognition powered by `Gemini Transcribe 1` (300 RPD / 30 RPM)
    cascading to `Gemini 3.5 Transcribe` and `Gemini 3.5/3.1 Flash Lite`."""
    keys = gemini_translate.parse_api_keys(raw_api_keys)
    if not keys:
        raise RuntimeError("Chưa nhập khóa Gemini API để dùng Gemini Transcribe AI.")

    aud = media.load_audio(str(wav_path), sr=16000, channels=1)[0]
    ivs = _detect_speech_intervals_16k(aud, sr=16000)
    if not ivs:
        return [], (language or "en")

    log(f"☁️ Gemini Transcribe AI (0% tải CPU/GPU): Đang nhận dạng {len(ivs)} câu thoại trên đám mây...")
    ctx = gemini_translate._build_ssl_context()
    lang_hint = f" (Language code: {language})" if language else ""
    prompt_txt = (
        f"Transcribe the spoken dialogue in this audio clip accurately{lang_hint}. "
        "Output ONLY the exact spoken words with natural punctuation, or empty string if only music/noise."
    )

    depleted: set[Tuple[int, str]] = set()
    detected_langs: List[str] = []
    results: Dict[int, str] = {}
    done_cnt = [0]

    def _transcribe_one(item: Tuple[int, float, float]) -> None:
        idx, t0, t1 = item
        wav_b64 = _pcm16k_slice_to_wav_b64(aud, t0, t1, sr=16000)
        for k_i, k_str in enumerate(keys):
            for mid, _mlbl in CLOUD_TRANSCRIBE_MODELS:
                if (k_i, mid) in depleted:
                    continue
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{mid}:generateContent"
                body = {
                    "contents": [{
                        "role": "user",
                        "parts": [
                            {"inlineData": {"mimeType": "audio/wav", "data": wav_b64}},
                            {"text": prompt_txt},
                        ],
                    }],
                    "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
                }
                req = urllib.request.Request(
                    url,
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": k_str},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=25, context=ctx) as resp:
                        rj = json.loads(resp.read().decode("utf-8"))
                    cands = rj.get("candidates") or []
                    if not cands:
                        results[idx] = ""
                        return
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    txt_chunks = []
                    for p in parts:
                        if p.get("thought", False):
                            continue
                        at = p.get("audioTranscription") or {}
                        if at.get("languageCode"):
                            detected_langs.append(str(at["languageCode"]).split("-")[0].lower())
                        if at.get("text"):
                            txt_chunks.append(str(at["text"]))
                        elif p.get("text"):
                            txt_chunks.append(str(p["text"]))
                    cleaned = " ".join("".join(txt_chunks).split()).strip()
                    results[idx] = cleaned
                    return
                except urllib.error.HTTPError as he:
                    if he.code in (429, 404, 403):
                        depleted.add((k_i, mid))
                    continue
                except Exception:
                    continue

    # Run up to 3 parallel workers to stay smoothly within 30 RPM
    tasks = [(i, t0, t1) for i, (t0, t1) in enumerate(ivs)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_transcribe_one, t) for t in tasks]
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except Exception:
                pass
            done_cnt[0] += 1
            if progress:
                progress(min(1.0, done_cnt[0] / float(len(tasks))))

    segs: List[dict] = []
    for i, (t0, t1) in enumerate(ivs):
        tx = results.get(i, "").strip()
        # Filter out empty or non-speech hallucination tags
        if tx and tx not in ("...", ".", "-", '""', "''") and not re.fullmatch(r"\[.*\]|\(.*\)", tx):
            segs.append({"start": t0, "end": t1, "text": tx})

    det = language or (max(set(detected_langs), key=detected_langs.count) if detected_langs else "en")
    log(f"  ✔ Gemini Transcribe AI hoàn tất: {len(segs)} câu thoại (ngôn ngữ '{det}').")
    return segs, det
