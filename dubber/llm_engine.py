"""Unified Dual AI Engine: Online Gemini API Cascade + 100% Offline Local LLM (llama.cpp GGUF / Ollama).

Powers:
- Offline Script Translation (matching Gemini context quality & max_w anti-slur length control)
- Video Summary, Description & Hashtag Generation
- Viral Shorts / Reels Clip Scoring & Deduplication
- Full Movie Recap Plot Synthesis & Scene Anchoring
"""
from __future__ import annotations

import atexit
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional

from . import auth, config, ext_tools, gemini_translate

LLAMA_SERVER_PORT = 19529
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

_LLAMA_PROC: Optional[subprocess.Popen] = None
_LLAMA_ACTIVE_MODEL: str = ""


def stop_offline_llm_server():
    global _LLAMA_PROC, _LLAMA_ACTIVE_MODEL
    if _LLAMA_PROC is not None:
        try:
            _LLAMA_PROC.terminate()
            _LLAMA_PROC.wait(timeout=3)
        except Exception:
            try:
                _LLAMA_PROC.kill()
            except Exception:
                pass
        _LLAMA_PROC = None
        _LLAMA_ACTIVE_MODEL = ""


atexit.register(stop_offline_llm_server)


def _ensure_running_llama_server(
    model_key: str = "qwen2.5-3b",
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> str:
    """Start local `llama-server.exe` on port 19529 if not already running with `model_key`."""
    global _LLAMA_PROC, _LLAMA_ACTIVE_MODEL
    endpoint = f"http://127.0.0.1:{LLAMA_SERVER_PORT}/v1/chat/completions"

    if _LLAMA_PROC is not None and _LLAMA_PROC.poll() is None and _LLAMA_ACTIVE_MODEL == model_key:
        return endpoint

    stop_offline_llm_server()
    server_exe, gguf_path = ext_tools.ensure_offline_llm(
        model_key=model_key, log=log, progress=progress, cancelled=cancelled
    )

    if log:
        log(f"🧠 Đang khởi động bộ não AI Offline trên máy ({gguf_path.name})...")

    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    cmd = [
        str(server_exe),
        "-m", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(LLAMA_SERVER_PORT),
        "-c", "8192",
        "-ngl", "99",
    ]
    _LLAMA_PROC = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags
    )
    _LLAMA_ACTIVE_MODEL = model_key

    # Wait up to 35s for health endpoint
    health_url = f"http://127.0.0.1:{LLAMA_SERVER_PORT}/health"
    for _ in range(70):
        if cancelled and cancelled():
            stop_offline_llm_server()
            raise InterruptedError("Đã hủy khởi động AI Offline")
        if _LLAMA_PROC.poll() is not None:
            raise RuntimeError("Không thể khởi chạy llama-server trên máy này.")
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as r:
                if r.status == 200:
                    return endpoint
        except Exception:
            pass
        time.sleep(0.5)

    return endpoint


def generate_llm_response(
    system_prompt: str,
    user_prompt: str,
    ai_mode: str = "gemini",            # "gemini" | "offline_llm"
    offline_model_key: str = "qwen2.5-3b",  # "qwen2.5-3b" | "qwen2.5-7b" | "ollama"
    json_mode: bool = True,
    task_profile: str = "flagship",     # "flagship" | "high_quota" | "vision_ocr"
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> str:
    """Unified LLM call routing transparently to Gemini/Gemma API Cascade or Offline Local AI."""
    if ai_mode == "gemini":
        raw_keys = auth.get_account_gemini_key()
        keys = gemini_translate.parse_api_keys(raw_keys)
        if not keys:
            raise RuntimeError(
                "Chưa nhập khóa Gemini API! Hãy bấm nút '🔑 Gemini API' ở thanh trên cùng "
                "hoặc chuyển Chế độ AI sang '🖥 AI Offline trên máy'."
            )
        last_err = ""
        for k in keys:
            models = gemini_translate.resolve_ordered_models(k, task_profile=task_profile)
            for mid, mlbl in models:
                if cancelled and cancelled():
                    raise InterruptedError("Đã hủy")
                ok, text, err = gemini_translate._call_gemini_generate(
                    api_key=k,
                    model_id=mid,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    json_mode=json_mode,
                    timeout=90,
                )
                if ok and text.strip():
                    return text.strip()
                last_err = f"{mlbl}: {err}"
        raise RuntimeError(f"Tất cả model Gemini đều bận hoặc hết hạn mức ({last_err}).")

    # Offline Mode: Ollama or Local llama-server GGUF
    if offline_model_key == "ollama":
        try:
            # Find first installed Ollama model
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as r:
                tags = json.loads(r.read().decode("utf-8")).get("models", [])
            m_name = tags[0]["name"] if tags else "qwen2.5:3b"
            payload = {
                "model": m_name,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if json_mode:
                payload["format"] = "json"
            req = urllib.request.Request(
                OLLAMA_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode("utf-8")).get("message", {}).get("content", "").strip()
        except Exception as e:
            if log:
                log(f"ℹ Không thấy dịch vụ Ollama đang mở ({e}) ➜ Tự động dùng bộ chạy GGUF tích hợp...")
            offline_model_key = "qwen2.5-3b"

    endpoint = _ensure_running_llama_server(model_key=offline_model_key, log=log, cancelled=cancelled)
    body = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.25,
        "max_tokens": 4096,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()


def _extract_json_obj(raw: str) -> dict:
    s = (raw or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        return json.loads(s[start : end + 1])
    return json.loads(s)


# =============================================================================
# 1. OFFLINE CONTEXTUAL SCRIPT TRANSLATION
# =============================================================================
def translate_script_offline(
    segments: List[dict],
    src_lang_name: str,
    tgt_lang_name: str,
    model_key: str = "qwen2.5-3b",
    style_code: str = "auto_natural",
    custom_notes: str = "",
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[str]:
    """Translate full script 100% offline using local Qwen GGUF / Ollama with dubbing length control."""
    if not segments:
        return []
    if log:
        log(f"🖥 Đang dịch kịch bản bằng AI Offline trên máy ({model_key})...")

    chunk_sz = 25
    out_texts = [""] * len(segments)
    memo = ""

    for st_i in range(0, len(segments), chunk_sz):
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy dịch Offline")
        batch = []
        for idx in range(st_i, min(len(segments), st_i + chunk_sz)):
            s = segments[idx]
            dur = round(max(0.4, float(s["end"]) - float(s["start"])), 1)
            max_w = max(3, int(round(dur * 3.2)))
            batch.append({
                "id": idx,
                "spk": s.get("speaker_label", "Nam 1"),
                "dur": dur,
                "max_w": max_w,
                "src": s["text"],
            })

        sys_p, usr_p = gemini_translate._build_dubbing_prompts(
            batch, src_lang_name, tgt_lang_name, style_code, custom_notes, memo
        )
        raw = generate_llm_response(
            sys_p, usr_p, ai_mode="offline_llm", offline_model_key=model_key,
            json_mode=True, log=log, cancelled=cancelled
        )
        try:
            parsed = _extract_json_obj(raw)
            memo = str(parsed.get("context_memo") or memo)
            for it in parsed.get("items", []):
                i_id = int(it.get("id", -1))
                if 0 <= i_id < len(segments):
                    out_texts[i_id] = str(it.get("dst") or "").strip()
        except Exception:
            pass

        for it in batch:
            i_id = it["id"]
            if not out_texts[i_id]:
                out_texts[i_id] = it["src"]

        if progress:
            progress(min(1.0, (st_i + len(batch)) / len(segments)))

    return out_texts


# =============================================================================
# 2. HASHTAG, DESCRIPTION & SUMMARY GENERATOR
# =============================================================================
def generate_post_metadata(
    base_title: str,
    script_text: str,
    target_lang: str = "vi",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, str]:
    lang_label = config.LANGUAGES.get(target_lang, config.LANGUAGES["vi"]).name
    sys_p = (
        f"Bạn là Chuyên gia Nội dung Số & SEO Video. Dựa vào lời thoại/tiêu đề video, hãy viết bằng ngôn ngữ ({lang_label}) "
        "1 JSON hợp lệ gồm đúng 4 khóa:\n"
        '{"title": "Tiêu đề thu hút người xem", "description": "Mô tả hấp dẫn 2-4 câu để đăng YouTube/TikTok/Facebook", '
        '"summary": "Tóm tắt các ý chính của video gạch đầu dòng rõ ràng", "hashtags": "#hashtag1 #hashtag2 ... (8-12 thẻ sát chủ đề)"}'
    )
    usr_p = f"Tiêu đề gốc: {base_title}\n\nNội dung lời thoại:\n{script_text[:6000]}"
    raw = generate_llm_response(
        sys_p, usr_p, ai_mode=ai_mode, offline_model_key=offline_model_key,
        json_mode=True, task_profile="high_quota", log=log
    )
    obj = _extract_json_obj(raw)
    return {
        "title": str(obj.get("title") or base_title).strip(),
        "description": str(obj.get("description") or "").strip(),
        "summary": str(obj.get("summary") or "").strip(),
        "hashtags": str(obj.get("hashtags") or "").strip(),
    }


# =============================================================================
# 3. VIRAL SHORTS / REELS / TIKTOK SCORER
# =============================================================================
def score_viral_shorts(
    segments: List[dict],
    min_dur: float = 25.0,
    max_dur: float = 60.0,
    max_clips: int = 6,
    target_lang: str = "vi",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[dict]:
    """Identify and rank the highest-impact standalone short clips from a long transcript."""
    if not segments:
        return []

    compact_lines = [
        f"[{idx}] ({s['start']:.1f}s - {s['end']:.1f}s): {s['text']}"
        for idx, s in enumerate(segments)
    ]
    transcript_str = "\n".join(compact_lines)[:26000]

    sys_p = (
        "Bạn là Đạo diễn Cắt Clip Viral cho TikTok, YouTube Shorts và Facebook Reels.\n"
        f"Hãy chọn ra tối đa {max_clips} đoạn clip xuất sắc nhất từ bản lời thoại sau sao cho:\n"
        f"- Mỗi clip có độ dài từ {min_dur:.0f} đến {max_dur:.0f} giây (dựa theo mốc thời gian đầu-cuối).\n"
        "- Có câu mở đầu (Hook) gây tò mò ngay giây đầu, trọn vẹn 1 ý độc lập, giàu cảm xúc/giá trị và kết thúc gọn.\n"
        "- Các clip KHÔNG trùng lặp ý hoặc đè thời gian lên nhau.\n"
        "Trả về duy nhất JSON hợp lệ:\n"
        '{"clips": [{"start": 12.4, "end": 48.2, "score": 95, "title": "Tiêu đề ngắn cực cuốn", "reason": "Lý do đoạn này dễ viral"}]}'
    )
    raw = generate_llm_response(
        sys_p, transcript_str, ai_mode=ai_mode, offline_model_key=offline_model_key,
        json_mode=True, log=log, cancelled=cancelled
    )
    obj = _extract_json_obj(raw)
    clips = []
    total_end = float(segments[-1]["end"])
    for c in obj.get("clips", []):
        st = max(0.0, float(c.get("start", 0.0)))
        en = min(total_end, float(c.get("end", st + min_dur)))
        if en - st < 8.0:
            continue
        # Snap start/end cleanly to nearest sentence boundary
        best_s = min(segments, key=lambda s: abs(float(s["start"]) - st))
        best_e = min(segments, key=lambda s: abs(float(s["end"]) - en))
        st_snap = float(best_s["start"])
        en_snap = max(st_snap + 10.0, float(best_e["end"]))
        clips.append({
            "start": round(st_snap, 2),
            "end": round(min(total_end, en_snap), 2),
            "score": int(c.get("score", 85)),
            "title": str(c.get("title") or "Khoảnh khắc nổi bật").strip(),
            "reason": str(c.get("reason") or "").strip(),
        })
    clips.sort(key=lambda x: x["score"], reverse=True)
    if ai_mode == "gemini" and len(clips) > 2:
        try:
            from . import gemini_hub
            clips = gemini_hub.deduplicate_clips_semantically(clips, auth.get_account_gemini_key(), max_clips)
        except Exception:
            pass
    return clips[:max_clips]


# =============================================================================
# 4. AI MOVIE RECAP NARRATIVE GENERATOR
# =============================================================================
def generate_movie_recap_script(
    segments: List[dict],
    movie_duration: float,
    target_recap_seconds: float,
    narrate_lang_name: str = "Tiếng Việt",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[dict]:
    """Read full movie dialogue and write a cohesive Movie Recap storyboard anchored to real timestamps."""
    step = max(1, len(segments) // 350)
    sampled = [
        f"({s['start']:.1f}s-{s['end']:.1f}s) {s['text']}"
        for s in segments[::step]
    ]
    script_blob = "\n".join(sampled)[:28000]
    n_beats = max(4, min(28, int(round(target_recap_seconds / 14.0))))
    words_per_beat = int(round((target_recap_seconds / n_beats) * 2.7))

    sys_p = (
        f"Bạn là Biên kịch Review & Tóm tắt Phim chuyên nghiệp bằng {narrate_lang_name}.\n"
        f"Bộ phim dài {movie_duration/60.0:.1f} phút. Hãy nắm trọn cốt truyện, nhân vật và mạch phim, sau đó viết bản kể chuyện "
        f"tóm tắt phim gồm khoảng {n_beats} phân đoạn trải đều từ Mở đầu đến Kết thúc phim (tổng thời lượng đọc khoảng {target_recap_seconds:.0f} giây).\n"
        f"- Mỗi phân đoạn dài khoảng {words_per_beat - 6} đến {words_per_beat + 6} từ, giọng kể cuốn hút, mạch lạc.\n"
        "- Trường `scene_start` và `scene_end` phải chỉ đúng mốc thời gian (giây) của phân cảnh trọng tâm tương ứng trong phim gốc, tăng dần theo mạch phim và KHÔNG chồng lấn nhau.\n"
        "Trả về duy nhất JSON hợp lệ:\n"
        '{"chapters": [{"scene_start": 15.0, "scene_end": 35.0, "narration": "Lời bình kể chuyện cho phân cảnh này..."}]}'
    )
    raw = generate_llm_response(
        sys_p, script_blob, ai_mode=ai_mode, offline_model_key=offline_model_key,
        json_mode=True, log=log, cancelled=cancelled
    )
    obj = _extract_json_obj(raw)
    chapters = []
    for ch in obj.get("chapters", []):
        nar = str(ch.get("narration") or "").strip()
        if not nar:
            continue
        sst = max(0.0, min(movie_duration - 3.0, float(ch.get("scene_start", 0.0))))
        sen = max(sst + 3.0, min(movie_duration, float(ch.get("scene_end", sst + 12.0))))
        chapters.append({
            "scene_start": round(sst, 2),
            "scene_end": round(sen, 2),
            "narration": nar,
        })
    return chapters
