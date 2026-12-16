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
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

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
                eff_user_p = user_prompt
                # Gemma 4 models have 16K TPM ceiling; auto-compact large episode transcripts so fallback never 429s!
                if mid.lower().startswith("gemma-") and len(eff_user_p) > 34000:
                    u_lines = eff_user_p.splitlines()
                    if len(u_lines) > 40:
                        step_g = max(2, int(len(eff_user_p) // 28000) + 1)
                        eff_user_p = "\n".join(u_lines[:10] + u_lines[10::step_g])[:32000]
                    else:
                        eff_user_p = eff_user_p[:32000]
                ok, text, err = gemini_translate._call_gemini_generate(
                    api_key=k,
                    model_id=mid,
                    system_prompt=system_prompt,
                    user_prompt=eff_user_p,
                    json_mode=json_mode,
                    timeout=110,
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
# 4. AI MOVIE RECAP NARRATIVE GENERATOR (SINGLE MOVIE & MULTI-EPISODE 5H-30H SERIES!)
# =============================================================================
def _format_recap_transcript_window(
    segments: List[dict],
    max_chars: int = 115000,
) -> str:
    """Format episode segments `(120.5s-124.2s) text` up to `max_chars` (~28K tokens on 250K-TPM Gemini)."""
    if not segments:
        return ""
    all_lines = [
        f"({float(s['start']):.1f}s-{float(s['end']):.1f}s) {str(s.get('text') or '').strip()}"
        for s in segments
        if str(s.get("text") or "").strip()
    ]
    full_blob = "\n".join(all_lines)
    if len(full_blob) <= max_chars:
        return full_blob

    # Uniformly subsample lines across the entire episode window so beginning, middle & climax are 100% covered
    ratio = math.ceil(len(full_blob) / float(max(4000, max_chars - 1200))) if "math" in globals() else (len(full_blob) // max(4000, max_chars - 1200) + 1)
    step = max(2, int(ratio))
    while step < max(3, len(all_lines)):
        cand = "\n".join(all_lines[::step])
        if len(cand) <= max_chars:
            return cand
        step += 1
    return full_blob[:max_chars]


def _build_master_story_bible(
    segments: List[dict],
    ep_start_sec: float,
    ep_end_sec: float,
    n_beats: int,
    n_acts: int,
    narrate_lang_name: str,
    ep_index: int,
    ep_total: int,
    series_memory: Dict[str, str],
    genre_hint: str,
    ai_mode: str,
    offline_model_key: str,
    task_profile: str,
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, object]:
    """Tier-1 Holistic Pass: Read the ENTIRE 1-3h movie transcript once to lock Character Names,
    Pronouns ('anh/cô/hắn/lão'), Narrator Persona, and a chronological Multi-Act Blueprint
    so multi-part 15-25 min scripts stay 100% unified from minute 0 to minute 25!"""
    max_c = 115000 if ai_mode == "gemini" else 26000
    script_blob = _format_recap_transcript_window(segments, max_chars=max_c)
    span_mins = max(1.0, (ep_end_sec - ep_start_sec) / 60.0)

    genre_desc = ""
    if genre_hint and genre_hint in gemini_translate.TRANSLATION_STYLES:
        g_title, g_rule = gemini_translate.TRANSLATION_STYLES[genre_hint]
        genre_desc = f"\n- Thể loại phim: {g_title} ({g_rule})"

    prev_glossary = str(series_memory.get("character_glossary") or "").strip()
    prev_note = (
        f"\n📌 SỔ TAY NHÂN VẬT TỪ TẬP TRƯỚC (Bắt buộc kế thừa 100%): {prev_glossary}"
        if prev_glossary else ""
    )

    sys_p = (
        f"Bạn là Tổng Đạo diễn Biên kịch Review Phim chuyên nghiệp bằng {narrate_lang_name}.\n"
        f"Bộ phim/tập phim này dài {span_mins:.1f} phút (từ giây {ep_start_sec:.1f} đến {ep_end_sec:.1f}).{genre_desc}{prev_note}\n"
        f"Nhiệm vụ TẦNG 1: Đọc toàn bộ lời thoại từ đầu tới cuối để lập ĐỀ CƯƠNG TỔNG & SỔ KHÓA NHÂN VẬT cho video review gồm {n_beats} phân đoạn (chia làm {n_acts} Hồi nối tiếp nhau):\n"
        "1. `narrator_persona`: Quy định giọng văn ngôi thứ 3 khách quan, mạch lạc, cuốn hút, thống nhất 1 phong cách từ đầu đến cuối (tuyệt đối không xưng 'tôi/mình').\n"
        "2. `character_bible`: Liệt kê TẤT CẢ nhân vật quan trọng kèm ĐÚNG 1 TÊN GỌI cố định và ĐÚNG 1 ĐẠI TỪ XƯNG HÔ cố định khi kể (VD: 'Trần Bắc Huyền: luôn gọi là anh hoặc Bắc Huyền, cấm lúc gọi hắn lúc gọi cậu; Tô Mộc Vũ: luôn gọi là cô...').\n"
        "3. `overall_synopsis`: Tóm tắt trọn vẹn cốt truyện từ mở đầu, cao trào tới kết cục (4-6 câu) để các Hồi bám đúng trục chính.\n"
        f"4. `acts`: Chia khoảng [{ep_start_sec:.1f}, {ep_end_sec:.1f}] thành đúng {n_acts} Hồi liên tiếp theo các bước ngoặt thật của phim (`act_start`, `act_end`, `summary` tóm tắt chi tiết diễn biến chính kèm mốc giây của Hồi đó).\n"
        "Trả về duy nhất 1 JSON hợp lệ:\n"
        '{\n'
        '  "narrator_persona": "Ngôi thứ 3 điện ảnh, kịch tính, câu văn gãy gọn...",\n'
        '  "character_bible": "Tên A (vai trò - luôn gọi là anh), Tên B (vai trò - luôn gọi là cô)...",\n'
        '  "overall_synopsis": "Toàn bộ trục cốt truyện chính...",\n'
        '  "acts": [\n'
        '    {"act_start": 0.0, "act_end": 1800.0, "summary": "Diễn biến chi tiết Hồi 1..."}\n'
        '  ]\n'
        '}'
    )
    usr_p = f"TOÀN BỘ LỜI THOẠI PHIM ({ep_start_sec:.1f}s -> {ep_end_sec:.1f}s):\n{script_blob}"
    try:
        raw = generate_llm_response(
            sys_p, usr_p, ai_mode=ai_mode, offline_model_key=offline_model_key,
            json_mode=True, task_profile=task_profile, log=log, cancelled=cancelled,
        )
        obj = _extract_json_obj(raw)
    except InterruptedError:
        raise
    except Exception:
        obj = {}

    raw_acts = obj.get("acts") if isinstance(obj.get("acts"), list) else []
    clean_acts: List[dict] = []
    step_s = (ep_end_sec - ep_start_sec) / float(max(1, n_acts))
    cursor = ep_start_sec
    for idx in range(n_acts):
        a_obj = raw_acts[idx] if idx < len(raw_acts) and isinstance(raw_acts[idx], dict) else {}
        a_st = cursor
        if idx == n_acts - 1:
            a_en = ep_end_sec
        else:
            cand_en = float(a_obj.get("act_end", ep_start_sec + (idx + 1) * step_s))
            if ep_start_sec > 60.0 and cand_en <= (ep_end_sec - ep_start_sec) and cand_en < ep_start_sec * 0.5:
                cand_en += ep_start_sec
            min_en = a_st + max(30.0, step_s * 0.45)
            max_en = ep_end_sec - max(30.0, step_s * 0.45 * (n_acts - 1 - idx))
            a_en = float(max(min_en, min(max_en, cand_en))) if max_en > min_en else (a_st + step_s)
        clean_acts.append({
            "act_index": idx + 1,
            "act_start": round(a_st, 2),
            "act_end": round(a_en, 2),
            "summary": str(a_obj.get("summary") or f"Phần {idx + 1}/{n_acts} của mạch phim").strip(),
        })
        cursor = a_en

    return {
        "narrator_persona": str(obj.get("narrator_persona") or "Ngôi thứ 3 điện ảnh, mạch lạc, cuốn hút, nhất quán 100%.").strip(),
        "character_bible": str(obj.get("character_bible") or prev_glossary).strip(),
        "overall_synopsis": str(obj.get("overall_synopsis") or "").strip(),
        "acts": clean_acts,
    }


def _generate_recap_pass(
    segs_slice: List[dict],
    win_start: float,
    win_end: float,
    n_beats: int,
    words_per_beat: int,
    narrate_lang_name: str,
    ep_index: int,
    ep_total: int,
    part_role: str,  # "full" | "act_first" | "act_mid" | "act_last"
    series_memory: Dict[str, str],
    genre_hint: str,
    ai_mode: str,
    offline_model_key: str,
    task_profile: str,
    master_bible: Optional[Dict[str, object]] = None,
    act_summary_hint: str = "",
    trailing_narration_tail: str = "",
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[List[dict], str, str, str]:
    """Run one narrative generation pass strictly locked to `master_bible` and `trailing_narration_tail`."""
    max_c = 115000 if ai_mode == "gemini" else 26000
    script_blob = _format_recap_transcript_window(segs_slice, max_chars=max_c)
    span_mins = max(1.0, (win_end - win_start) / 60.0)

    genre_desc = ""
    if genre_hint and genre_hint in gemini_translate.TRANSLATION_STYLES:
        g_title, g_rule = gemini_translate.TRANSLATION_STYLES[genre_hint]
        genre_desc = f"\n- Thể loại & Văn phong khóa chặt cho cả bộ phim: {g_title} ({g_rule})"

    is_first_part = part_role in ("full", "first_half", "act_first")
    is_last_part = part_role in ("full", "second_half", "act_last")

    ep_rules = []
    if ep_total > 1:
        ep_rules.append(f"- Đây là TẬP {ep_index}/{ep_total} của Series Tóm tắt bộ phim dài (khung thời gian phần này từ {win_start:.1f}s đến {win_end:.1f}s).")
        if is_first_part:
            if ep_index == 1:
                ep_rules.append("- Phân đoạn đầu tiên phải có câu Hook mở màn Tập 1 thật lôi cuốn, giới thiệu bối cảnh và nhân vật chính ấn tượng.")
            else:
                ep_rules.append(f"- Phân đoạn đầu tiên của Tập {ep_index} phải nối mạch mượt mà với cuối Tập {ep_index - 1} (ví dụ: 'Tiếp nối tập trước, sau khi...').")
        else:
            ep_rules.append("- Đây là HỒI TIẾP THEO trong cùng một video review: BẮT BUỘC viết câu đầu nối tiếp tự nhiên ngay sau câu cuối của Hồi trước (TUYỆT ĐỐI KHÔNG chào mở bài lại, KHÔNG tóm tắt lặp lại sự kiện Hồi trước).")
        if is_last_part:
            if ep_index < ep_total:
                ep_rules.append(f"- Phân đoạn cuối cùng của Tập {ep_index} phải khép lại ở một cao trào bỏ lửng (Cliffhanger) kích thích khán giả xem ngay Tập {ep_index + 1}!")
            else:
                ep_rules.append(f"- Đây là TẬP CUỐI ({ep_index}/{ep_total}): hãy khép lại đại kết cục trọn vẹn, sâu sắc cho toàn bộ bộ phim.")
    else:
        if not is_first_part:
            ep_rules.append("- Đây là HỒI TIẾP THEO của cùng 1 bài review phim liền mạch: hãy viết câu đầu tiên nối tiếp mượt mà ngay sau câu cuối của Hồi trước (KHÔNG mở đầu lại, KHÔNG lặp lại ý cũ).")
        if is_last_part and part_role != "full":
            ep_rules.append("- Đây là HỒI CUỐI của video review: hãy dẫn dắt cao trào và khép lại kết phim trọn vẹn, giàu cảm xúc.")

    mem_blocks = []
    locked_char_bible = str((master_bible or {}).get("character_bible") or series_memory.get("character_glossary") or "").strip()
    if locked_char_bible:
        mem_blocks.append(
            "🔒 BẢNG KHÓA TÊN NHÂN VẬT & ĐẠI TỪ XƯNG HÔ TUYỆT ĐỐI (BẮT BUỘC TUÂN THỦ 100% Ở MỌI CÂU — CẤM ĐỔI ĐẠI TỪ GIỮA CHỪNG):\n"
            + locked_char_bible
        )
    if master_bible and master_bible.get("narrator_persona"):
        mem_blocks.append(f"🎙 GIỌNG VĂN & NGÔI KỂ CỐ ĐỊNH:\n{master_bible['narrator_persona']}")
    if master_bible and master_bible.get("overall_synopsis"):
        mem_blocks.append(f"🗺 TRỤC CỐT TRUYỆN TỔNG THỂ TOÀN PHIM:\n{master_bible['overall_synopsis']}")
    if act_summary_hint:
        mem_blocks.append(f"🎯 TRỌNG TÂM DIỄN BIẾN CỦA HỒI NÀY ({win_start:.1f}s -> {win_end:.1f}s):\n{act_summary_hint}")
    if series_memory.get("story_so_far"):
        mem_blocks.append(f"📖 TÓM TẮT MẠCH TRUYỆN ĐÃ KỂ TRƯỚC ĐÓ:\n{series_memory['story_so_far']}")
    if trailing_narration_tail:
        mem_blocks.append(
            "✍️ CÂU CUỐI VỪA ĐỌC Ở HỒI TRƯỚC (Hãy viết phân đoạn đầu tiên nối tiếp tự nhiên ngay sau câu này):\n"
            + trailing_narration_tail
        )
    elif series_memory.get("last_episode_cliffhanger"):
        mem_blocks.append(f"🔗 ĐIỂM KẾT TẬP TRƯỚC CẦN NỐI MẠCH:\n{series_memory['last_episode_cliffhanger']}")

    ep_rules_str = ("\n" + "\n".join(ep_rules)) if ep_rules else ""
    sys_p = (
        f"Bạn là Biên kịch Review & Tóm tắt Phim chuyên nghiệp hàng đầu bằng {narrate_lang_name}.\n"
        f"Phần phim này dài {span_mins:.1f} phút (từ giây {win_start:.1f} đến giây {win_end:.1f}). "
        f"Hãy đọc kỹ lời thoại và viết đúng khoảng {n_beats} phân đoạn kể chuyện "
        f"trải đều theo đúng trình tự thời gian từ {win_start:.1f}s đến {win_end:.1f}s.{genre_desc}{ep_rules_str}\n"
        f"- Mỗi phân đoạn (`narration`) là 1-2 câu hoàn chỉnh, tròn ý, dài khoảng {max(14, words_per_beat - 5)} đến {words_per_beat + 5} từ, "
        "câu chữ gãy gọn để diễn viên đọc hết câu dứt khoát, không viết câu lê thê quá dài.\n"
        "- GIỮ THỐNG NHẤT TUYỆT ĐỐI 100% tên nhân vật, đại từ nhân xưng (anh/cô/hắn/bà/ông...) và giọng kể xuyên suốt tất cả các phân đoạn.\n"
        f"- Trường `scene_start` và `scene_end` BẮT BUỘC chỉ đúng mốc giây thực tế [{win_start:.1f}, {win_end:.1f}] của chính cảnh phim đang được kể trong `narration`, tăng dần theo mạch phim.\n"
        "Trả về duy nhất 1 JSON hợp lệ:\n"
        '{\n'
        '  "character_glossary": "Tên nhân vật A (đại từ cố định), Tên nhân vật B...",\n'
        '  "episode_summary": "Tóm tắt ngắn gọn 2-3 câu các sự kiện chính đã kể trong phần này...",\n'
        '  "cliffhanger": "Sự kiện kết cuối phần này...",\n'
        '  "chapters": [\n'
        '    {"scene_start": 15.0, "scene_end": 48.0, "narration": "Lời bình kể chuyện tròn ý khớp đúng cảnh 15s-48s..."}\n'
        '  ]\n'
        '}'
    )

    usr_parts = []
    if mem_blocks:
        usr_parts.append("\n\n".join(mem_blocks))
    usr_parts.append(f"LỜI THOẠI PHIM GỐC ({win_start:.1f}s -> {win_end:.1f}s):\n{script_blob}")
    usr_p = "\n\n".join(usr_parts)

    raw = generate_llm_response(
        sys_p, usr_p, ai_mode=ai_mode, offline_model_key=offline_model_key,
        json_mode=True, task_profile=task_profile, log=log, cancelled=cancelled
    )
    obj = _extract_json_obj(raw)
    chapters: List[dict] = []
    for ch in obj.get("chapters", []):
        nar = str(ch.get("narration") or "").strip()
        if not nar:
            continue
        raw_s = float(ch.get("scene_start", win_start))
        raw_e = float(ch.get("scene_end", raw_s + 12.0))
        # Auto-correct if LLM accidentally emitted 0-based local offsets when win_start > 60s
        if win_start > 60.0 and raw_e <= (win_end - win_start) + 15.0 and raw_s < win_start * 0.5:
            raw_s += win_start
            raw_e += win_start
        sst = max(win_start, min(win_end - 2.5, raw_s))
        sen = max(sst + 2.5, min(win_end, raw_e))
        chapters.append({
            "scene_start": round(sst, 2),
            "scene_end": round(sen, 2),
            "narration": nar,
        })

    glossary = str(obj.get("character_glossary") or series_memory.get("character_glossary") or "").strip()
    ep_sum = str(obj.get("episode_summary") or "").strip()
    cliff = str(obj.get("cliffhanger") or "").strip()
    return chapters, glossary, ep_sum, cliff


def generate_movie_recap_episode_script(
    segments: List[dict],
    ep_start_sec: float,
    ep_end_sec: float,
    target_recap_seconds: float,
    narrate_lang_name: str = "Tiếng Việt",
    ep_index: int = 1,
    ep_total: int = 1,
    series_memory: Optional[Dict[str, str]] = None,
    genre_hint: str = "",
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[List[dict], Dict[str, str]]:
    """Generate a full episode Movie Recap storyboard (supports 14-25 min episodes via 2-half pass & series memory)."""
    mem = dict(series_memory or {})
    eff_genre = genre_hint or str(mem.get("genre_style") or "")
    n_beats = max(4, min(88, int(round(target_recap_seconds / 13.5))))
    words_per_beat = max(18, int(round((target_recap_seconds / max(1, n_beats)) * 2.65)))
    # Use high_quota (250K-TPM Gemini 3.5 Flash Lite [500 RPD]) on large multi-episode series (>= 6 eps)
    # so the user's 20-RPD Hydrogen quota stays untouched while still reading 115,000-char episode scripts!
    task_prof = "high_quota" if ep_total >= 6 else "flagship"

    if n_beats <= 26 or len(segments) < 16:
        chapters, glossary, ep_sum, cliff = _generate_recap_pass(
            segs_slice=segments,
            win_start=ep_start_sec,
            win_end=ep_end_sec,
            n_beats=n_beats,
            words_per_beat=words_per_beat,
            narrate_lang_name=narrate_lang_name,
            ep_index=ep_index,
            ep_total=ep_total,
            part_role="full",
            series_memory=mem,
            genre_hint=eff_genre,
            ai_mode=ai_mode,
            offline_model_key=offline_model_key,
            task_profile=task_prof,
            log=log,
            cancelled=cancelled,
        )
    else:
        # 2-Tier Master Story Bible -> Multi-Act Script Synthesis (~22-25 beats per Act, 100% unified pronouns & arc!)
        n_acts = 2 if n_beats <= 48 else (3 if n_beats <= 72 else 4)
        if log:
            log(f"  🗺 [Tầng 1/2] AI đang đọc trọn mạch phim để khóa Bảng tên nhân vật, Đại từ & Đề cương {n_acts} Hồi...")
        bible = _build_master_story_bible(
            segments=segments,
            ep_start_sec=ep_start_sec,
            ep_end_sec=ep_end_sec,
            n_beats=n_beats,
            n_acts=n_acts,
            narrate_lang_name=narrate_lang_name,
            ep_index=ep_index,
            ep_total=ep_total,
            series_memory=mem,
            genre_hint=eff_genre,
            ai_mode=ai_mode,
            offline_model_key=offline_model_key,
            task_profile=task_prof,
            log=log,
            cancelled=cancelled,
        )
        acts_plan = list(bible.get("acts") or [])
        chapters = []
        act_summaries: List[str] = []
        rolling_mem = dict(mem)
        if bible.get("character_bible"):
            rolling_mem["character_glossary"] = str(bible["character_bible"])
        trailing_tail = ""
        rem_beats = n_beats
        tot_span = max(1.0, ep_end_sec - ep_start_sec)

        for a_i, act in enumerate(acts_plan):
            is_last_act = (a_i == len(acts_plan) - 1)
            a_st = float(act["act_start"])
            a_en = float(act["act_end"])
            if is_last_act:
                act_beats = max(4, rem_beats)
            else:
                prop = (a_en - a_st) / tot_span
                act_beats = max(6, min(rem_beats - 6 * (len(acts_plan) - 1 - a_i), int(round(n_beats * prop))))
                rem_beats -= act_beats

            role = "act_first" if a_i == 0 else ("act_last" if is_last_act else "act_mid")
            act_segs = [s for s in segments if float(s["end"]) > a_st and float(s["start"]) < a_en]
            if not act_segs:
                i0 = int(round(len(segments) * (a_i / float(len(acts_plan)))))
                i1 = int(round(len(segments) * ((a_i + 1) / float(len(acts_plan)))))
                act_segs = segments[i0 : max(i0 + 1, i1)]

            if log:
                log(f"  ✍️ [Tầng 2/2] Đang viết lời bình Hồi {a_i + 1}/{len(acts_plan)} ({act_beats} phân cảnh · bám sát Đề cương tổng)...")

            ch_a, gl_a, sum_a, cliff_a = _generate_recap_pass(
                segs_slice=act_segs,
                win_start=a_st,
                win_end=a_en,
                n_beats=act_beats,
                words_per_beat=words_per_beat,
                narrate_lang_name=narrate_lang_name,
                ep_index=ep_index,
                ep_total=ep_total,
                part_role=role,
                series_memory=rolling_mem,
                genre_hint=eff_genre,
                ai_mode=ai_mode,
                offline_model_key=offline_model_key,
                task_profile=task_prof,
                master_bible=bible,
                act_summary_hint=str(act.get("summary") or ""),
                trailing_narration_tail=trailing_tail,
                log=log,
                cancelled=cancelled,
            )
            chapters.extend(ch_a)
            if sum_a:
                act_summaries.append(sum_a)
                prev_s = str(rolling_mem.get("story_so_far") or "").strip()
                rolling_mem["story_so_far"] = f"{prev_s}\n[Hồi {a_i + 1}]: {sum_a}".strip()[-3800:]
            if ch_a:
                tail_sents = [x["narration"] for x in ch_a[-2:]]
                trailing_tail = " ".join(tail_sents)[-360:]
            cliff = cliff_a or (chapters[-1]["narration"] if chapters else "")

        glossary = str(bible.get("character_bible") or rolling_mem.get("character_glossary") or "")
        ep_sum = " ".join(act_summaries).strip() or str(bible.get("overall_synopsis") or "").strip()
        cliff = cliff if chapters else ""

    updated_mem = dict(mem)
    if eff_genre:
        updated_mem["genre_style"] = eff_genre
    if glossary:
        updated_mem["character_glossary"] = glossary[:2400]
    old_story = str(mem.get("story_so_far") or "").strip()
    if ep_sum:
        ep_line = f"- Tập {ep_index}: {ep_sum}"
        story_lines = [ln for ln in old_story.splitlines() if not ln.strip().startswith(f"- Tập {ep_index}:")]
        story_lines.append(ep_line)
        # Keep rolling story concise (~last 12 episodes summary)
        updated_mem["story_so_far"] = "\n".join(story_lines[-14:])[:4200]
    if cliff or chapters:
        updated_mem["last_episode_cliffhanger"] = (cliff or chapters[-1]["narration"])[:600]
    updated_mem["last_completed_ep"] = ep_index
    return chapters, updated_mem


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
    """Backward-compatible single-movie wrapper around `generate_movie_recap_episode_script`."""
    chapters, _ = generate_movie_recap_episode_script(
        segments=segments,
        ep_start_sec=0.0,
        ep_end_sec=movie_duration,
        target_recap_seconds=target_recap_seconds,
        narrate_lang_name=narrate_lang_name,
        ep_index=1,
        ep_total=1,
        ai_mode=ai_mode,
        offline_model_key=offline_model_key,
        log=log,
        cancelled=cancelled,
    )
    return chapters
