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
                    if json_mode:
                        try:
                            repaired = repair_and_parse_json(text, allow_list=True)
                            return json.dumps(repaired, ensure_ascii=False)
                        except Exception as je:
                            last_err = f"{mlbl}: JSON lỗi cú pháp ({je})"
                            continue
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
        out_content = data["choices"][0]["message"]["content"].strip()
        if json_mode and out_content:
            try:
                return json.dumps(repair_and_parse_json(out_content, allow_list=True), ensure_ascii=False)
            except Exception:
                pass
        return out_content


def _looks_like_json_key_at(s: str, idx: int) -> bool:
    """Return True if `s[idx:]` starts with a clean JSON identifier key `"key_name" :`."""
    if idx >= len(s) or s[idx] != '"':
        return False
    return bool(re.match(r'^"[A-Za-z_][A-Za-z0-9_\-]{0,52}"\s*:', s[idx : idx + 64]))


def _repair_llm_json_text(raw: str, allow_list: bool = True) -> str:
    """Single-pass structural state-machine repair for malformed LLM JSON:
      1. Strips `<think>...</think>` blocks, Markdown ```json fences, and JS `//` or `/* */` comments.
      2. Escapes unescaped interior dialogue quotes (`"Thor shouted "Run!", and jumped"` -> `\"Run!\"`)
         and raw control characters (`\\n`, `\\t`), and fixes illegal `\\'` escapes.
      3. Inserts missing commas between consecutive object properties or array items (`Expecting ',' delimiter`).
      4. Strips trailing commas before `}` or `]` and auto-closes truncated tails (`MAX_TOKENS`).
    """
    s = (raw or "").strip()
    if not s:
        return "{}"
    # Strip reasoning `<think>...</think>` blocks if emitted
    s = re.sub(r"<think>[\s\S]*?</think>", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s).strip()

    i_obj = s.find("{")
    i_arr = s.find("[")
    if allow_list and i_arr >= 0 and (i_obj < 0 or i_arr < i_obj):
        s = s[i_arr:]
    elif i_obj >= 0:
        s = s[i_obj:]
    elif i_arr >= 0:
        s = s[i_arr:]

    n = len(s)
    out: List[str] = []
    stack: List[str] = []
    in_str = False
    str_is_key = False
    last_sig = ""  # '{' | '[' | ':' | ',' | 'KEY' | 'VAL'
    i = 0

    def _pop_trailing_comma_in_out() -> None:
        k = len(out) - 1
        while k >= 0 and out[k].strip() == "":
            k -= 1
        if k >= 0 and out[k] == ",":
            out.pop(k)

    while i < n:
        ch = s[i]
        if not in_str:
            if ch in " \t\r\n":
                out.append(ch)
                i += 1
                continue
            # Strip // line comments & /* block comments */ outside strings
            if ch == "/" and i + 1 < n and s[i + 1] == "/":
                nl = s.find("\n", i + 2)
                i = n if nl < 0 else nl
                continue
            if ch == "/" and i + 1 < n and s[i + 1] == "*":
                ce = s.find("*/", i + 2)
                i = n if ce < 0 else (ce + 2)
                continue

            # Missing colon after a property key (e.g. `{"narration" "Hello"}`)
            if last_sig == "KEY" and ch != ":":
                out.append(":")
                last_sig = ":"

            # Missing comma between completed value and next key / value / object / array!
            is_value_or_key_starter = (
                ch in ('"', "{", "[")
                or ch in "-0123456789"
                or ch.isalpha()
            )
            if last_sig == "VAL" and is_value_or_key_starter:
                out.append(",")
                last_sig = ","

            if ch == "{":
                stack.append("{")
                last_sig = "{"
                out.append("{")
                i += 1
            elif ch == "[":
                stack.append("[")
                last_sig = "["
                out.append("[")
                i += 1
            elif ch in ("}", "]"):
                if not stack:
                    # Ignore stray trailing garbage after root container closed
                    break
                _pop_trailing_comma_in_out()
                if last_sig == ":":
                    out.append("null")
                top = stack.pop()
                out.append("}" if top == "{" else "]")
                last_sig = "VAL"
                i += 1
                if not stack:
                    # Root JSON object/array cleanly closed!
                    break
            elif ch == ":":
                last_sig = ":"
                out.append(":")
                i += 1
            elif ch == ",":
                if last_sig not in (",", "{", "[", ""):
                    last_sig = ","
                    out.append(",")
                i += 1
            elif ch == '"':
                str_is_key = bool(stack and stack[-1] == "{" and last_sig in ("{", ","))
                in_str = True
                out.append('"')
                i += 1
            elif ch == "'":
                # Single-quoted JSON key or value emitted by sloppy LLM -> convert to double-quoted!
                str_is_key = bool(stack and stack[-1] == "{" and last_sig in ("{", ","))
                end_sq = i + 1
                buf_sq: List[str] = ['"']
                while end_sq < n:
                    csq = s[end_sq]
                    if csq == "\\" and end_sq + 1 < n:
                        nxt_sq = s[end_sq + 1]
                        if nxt_sq == "'":
                            buf_sq.append("'")
                        elif nxt_sq == '"':
                            buf_sq.append('\\"')
                        else:
                            buf_sq.append("\\" + nxt_sq)
                        end_sq += 2
                        continue
                    if csq == "'":
                        break
                    if csq == '"':
                        buf_sq.append('\\"')
                    elif csq == "\n":
                        buf_sq.append("\\n")
                    elif ord(csq) >= 0x20:
                        buf_sq.append(csq)
                    end_sq += 1
                buf_sq.append('"')
                out.append("".join(buf_sq))
                last_sig = "KEY" if str_is_key else "VAL"
                i = min(n, end_sq + 1)
            elif ch in "-+0123456789":
                m_num = re.match(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s[i:])
                if m_num:
                    num_tok = m_num.group(0)
                    if num_tok.startswith("+"):
                        num_tok = num_tok[1:]
                    if num_tok.startswith("."):
                        num_tok = "0" + num_tok
                    elif num_tok.startswith("-."):
                        num_tok = "-0" + num_tok[1:]
                    if num_tok.endswith("."):
                        num_tok += "0"
                    out.append(num_tok)
                    last_sig = "VAL"
                    i += len(m_num.group(0))
                else:
                    i += 1
            elif ch.isalpha() or ch == "_":
                m_id = re.match(r"[A-Za-z_][A-Za-z0-9_]*", s[i:])
                tok = m_id.group(0) if m_id else ch
                low_t = tok.lower()
                # Check if unquoted object key `scene_start: 15.0`!
                p_after = i + len(tok)
                while p_after < n and s[p_after] in " \t":
                    p_after += 1
                if stack and stack[-1] == "{" and last_sig in ("{", ",") and p_after < n and s[p_after] == ":":
                    out.append(f'"{tok}"')
                    last_sig = "KEY"
                elif low_t == "true":
                    out.append("true")
                    last_sig = "VAL"
                elif low_t == "false":
                    out.append("false")
                    last_sig = "VAL"
                elif low_t in ("null", "none", "nan", "infinity", "undefined"):
                    out.append("null")
                    last_sig = "VAL"
                else:
                    out.append(f'"{tok}"')
                    last_sig = "VAL"
                i += len(tok)
            else:
                i += 1
        else:
            # Inside double-quoted string `"..."`
            if ch == "\\":
                if i + 1 >= n:
                    out.append("\\\\")
                    i += 1
                    continue
                nxt_c = s[i + 1]
                if nxt_c == "'":
                    # Illegal `\'` in JSON -> plain apostrophe `'`
                    out.append("'")
                    i += 2
                elif nxt_c in ('"', "\\", "/", "b", "f", "n", "r", "t"):
                    out.append("\\" + nxt_c)
                    i += 2
                elif nxt_c == "u" and i + 5 < n and all(c in "0123456789abcdefABCDEF" for c in s[i + 2 : i + 6]):
                    out.append(s[i : i + 6])
                    i += 6
                else:
                    out.append("\\\\")
                    i += 1
                continue

            if ord(ch) < 0x20:
                if ch == "\n":
                    out.append("\\n")
                elif ch == "\t":
                    out.append("\\t")
                elif ch == "\r":
                    pass
                else:
                    out.append(" ")
                i += 1
                continue

            if ch == '"':
                j = i + 1
                saw_nl = False
                while j < n and s[j] in " \t\r\n":
                    if s[j] == "\n":
                        saw_nl = True
                    j += 1

                is_closing = False
                if j >= n:
                    is_closing = True
                elif str_is_key:
                    if s[j] == ":":
                        is_closing = True
                else:
                    c_next = s[j]
                    top_c = stack[-1] if stack else ""
                    if (c_next == "}" and top_c == "{") or (c_next == "]" and top_c == "["):
                        is_closing = True
                    elif c_next == ",":
                        k = j + 1
                        while k < n and s[k] in " \t\r\n":
                            k += 1
                        if k >= n:
                            is_closing = True
                        elif top_c == "{":
                            # Next token inside `{...}` MUST be `}` or a valid `"key":` (or unquoted `key:`)
                            if s[k] == "}" or _looks_like_json_key_at(s, k):
                                is_closing = True
                            elif re.match(r"[A-Za-z_][A-Za-z0-9_]*\s*:", s[k : k + 48]):
                                is_closing = True
                        elif top_c == "[":
                            if s[k] in ('"', "{", "[", "]", "-") or s[k].isdigit():
                                is_closing = True
                            elif re.match(r"(?:true|false|null|True|False|None)\b", s[k : k + 12]):
                                is_closing = True
                    elif top_c == "{" and _looks_like_json_key_at(s, j):
                        # Missing comma after string value (both single-line & multiline!) before next `"key":`
                        is_closing = True
                    elif saw_nl and top_c == "[" and c_next in ("{", "[", '"'):
                        is_closing = True

                if is_closing:
                    out.append('"')
                    in_str = False
                    last_sig = "KEY" if str_is_key else "VAL"
                else:
                    out.append('\\"')
                i += 1
                continue

            out.append(ch)
            i += 1

    # Auto-close truncated stream (`MAX_TOKENS` safety net)
    if in_str:
        out.append('"')
        last_sig = "VAL"
    if last_sig == "KEY":
        out.append(":null")
        last_sig = "VAL"
    elif last_sig == ":":
        out.append("null")
        last_sig = "VAL"
    _pop_trailing_comma_in_out()
    while stack:
        top = stack.pop()
        out.append("}" if top == "{" else "]")

    return "".join(out)


def repair_and_parse_json(raw: str, allow_list: bool = False):
    """Parse JSON from an LLM response, automatically repairing missing commas, unescaped interior
    dialogue quotes, raw newlines, trailing commas, single quotes, and token-limit truncations."""
    s = (raw or "").strip()
    if not s:
        raise ValueError("Empty LLM JSON response")

    # 1. Fast zero-overhead direct parse
    s_clean = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s_clean = re.sub(r"\s*```$", "", s_clean).strip()
    try:
        parsed_fast = json.loads(s_clean)
        if isinstance(parsed_fast, dict):
            return parsed_fast
        if isinstance(parsed_fast, list):
            return parsed_fast if allow_list else {"items": parsed_fast}
    except Exception:
        pass

    # 2. State-machine structural repair
    repaired_s = _repair_llm_json_text(s_clean, allow_list=allow_list)
    parsed = json.loads(repaired_s)
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        return parsed if allow_list else {"items": parsed}
    raise ValueError("Parsed JSON root is neither object nor array")


def _extract_json_obj(raw: str) -> dict:
    res = repair_and_parse_json(raw, allow_list=False)
    return res if isinstance(res, dict) else {"items": res}


# =============================================================================
# 0. STRICT TARGET-LANGUAGE SPECIFICATION & POST-GENERATION LEAKAGE GUARD
# =============================================================================
# Canonical `(english_llm_spec, native_name, third_person_pronoun_hint)` for all 15 languages
LLM_LANG_SPECS: Dict[str, Tuple[str, str, str]] = {
    "vi": ("Vietnamese (Tiếng Việt)", "Tiếng Việt", "anh/cô/hắn/ông/bà"),
    "en": ("American English (en-US)", "English", "he/she/they"),
    "en-GB": ("British English (en-GB)", "British English", "he/she/they"),
    "ko": ("Korean (한국어)", "한국어", "그/그녀"),
    "ja": ("Japanese (日本語)", "日本語", "彼/彼女"),
    "zh": ("Simplified Chinese (简体中文)", "简体中文", "他/她"),
    "th": ("Thai (ภาษาไทย)", "ภาษาไทย", "เขา/เธอ"),
    "id": ("Indonesian (Bahasa Indonesia)", "Bahasa Indonesia", "dia/mereka"),
    "fr": ("French (Français)", "Français", "il/elle/ils"),
    "de": ("German (Deutsch)", "Deutsch", "er/sie"),
    "es": ("Spanish (Español)", "Español", "él/ella"),
    "pt": ("Portuguese (Português)", "Português", "ele/ela"),
    "it": ("Italian (Italiano)", "Italiano", "lui/lei"),
    "ru": ("Russian (Русский)", "Русский", "он/она"),
    "hi": ("Hindi (हिन्दी)", "हिन्दी", "वह/वे"),
}

GENRE_STYLE_HINTS_EN: Dict[str, str] = {
    "auto_natural": "Cinematic, natural spoken storytelling adapted seamlessly to the film's dramatic context.",
    "movie_drama": "Emotional cinema drama narration with vivid character motivation and crisp pacing.",
    "review_recap": "Punchy, high-retention movie recap storytelling: tight sentences, gripping momentum, zero fluff.",
    "tiktok_vlog": "Energetic, modern short-form pacing with sharp hooks and dynamic delivery.",
    "wuxia_historical": "Epic historical / fantasy chronicle tone with noble titles and atmospheric grandeur.",
    "anime_cartoon": "Expressive anime/fantasy narration highlighting character stakes and dramatic turns.",
    "docu_news": "Authoritative, clear documentary narration with precise terminology and measured cadence.",
    "sales_marketing": "Engaging, persuasive showcase tone.",
}

# Distinctive Vietnamese-only characters (horn/breve/circumflex-with-tone/đ) never used in English/French/Spanish/Portuguese
_VI_EXCLUSIVE_CHARS_RE = re.compile(
    r"[ăâđơưĂÂĐƠƯảẳẩẻểỉỏổởủửỷạặậẹệịọộợụựỵắằẵấầẫếềễốồỗớờỡứừữ"
    r"ẢẲẨẺỂỈỎỔỞỦỬỶẠẶẬẸỆỊỌỘỢỤỰỴẮẰẴẤẦẪẾỀỄỐỒỖỚỜỠỨỪỮ]"
)
_VI_FUNCTION_WORDS_RE = re.compile(
    r"\b(nhưng|những|không|trong|người|chuyện|khiến|chính|cùng|được|chiếc|trước|ngoài|"
    r"đang|rằng|hoàn|toàn|phát|hiện|cuộc|chúng|nhiều|giữa|dưới|trên|khỏi|bỗng|từng|ngay|"
    r"thật|cũng|của|một|các|này|khi|vào|đến|với|cho|sau|tại|nơi|vẫn|đã|sẽ|phải)\b",
    re.IGNORECASE,
)
_EN_FUNCTION_WORDS_RE = re.compile(
    r"\b(the|and|with|from|that|this|into|their|while|after|before|through|against|"
    r"toward|under|between|without|however|suddenly|meanwhile|his|her|they|when|where)\b",
    re.IGNORECASE,
)


def resolve_target_lang_code(lang_code_or_name: str) -> str:
    """Resolve either an ISO key (`'en'`, `'en-GB'`) or a Vietnamese UI label (`'🇺🇸 Tiếng Anh - Mỹ (US)'`)
    into the canonical `config.LANGUAGES` key."""
    raw = (lang_code_or_name or "vi").strip()
    if raw in LLM_LANG_SPECS:
        return raw
    low = raw.lower()
    for k in LLM_LANG_SPECS:
        if low == k.lower():
            return k
    for k, lobj in config.LANGUAGES.items():
        if lobj.name.lower() in low or low in lobj.name.lower():
            return k
    keyword_map = [
        ("tiếng anh - anh", "en-GB"),
        ("british", "en-GB"),
        ("(uk)", "en-GB"),
        ("tiếng anh", "en"),
        ("english", "en"),
        ("tiếng nhật", "ja"),
        ("japanese", "ja"),
        ("tiếng hàn", "ko"),
        ("korean", "ko"),
        ("tiếng trung", "zh"),
        ("chinese", "zh"),
        ("tiếng thái", "th"),
        ("thai", "th"),
        ("indonesia", "id"),
        ("tiếng pháp", "fr"),
        ("french", "fr"),
        ("tiếng đức", "de"),
        ("german", "de"),
        ("tây ban nha", "es"),
        ("spanish", "es"),
        ("bồ đào nha", "pt"),
        ("portuguese", "pt"),
        ("tiếng ý", "it"),
        ("italian", "it"),
        ("tiếng nga", "ru"),
        ("russian", "ru"),
        ("ấn độ", "hi"),
        ("hindi", "hi"),
        ("tiếng việt", "vi"),
        ("vietnamese", "vi"),
    ]
    for kw, code in keyword_map:
        if kw in low:
            return code
    return "vi"


def get_llm_lang_spec(lang_code_or_name: str) -> Tuple[str, str, str, str]:
    """Return `(canonical_code, english_spec, native_name, pronoun_hint)`."""
    code = resolve_target_lang_code(lang_code_or_name)
    en_spec, nat_name, pron = LLM_LANG_SPECS.get(code, LLM_LANG_SPECS["en"])
    return code, en_spec, nat_name, pron


def is_wrong_output_language(text: str, target_lang_code_or_name: str) -> bool:
    """Fast deterministic detector catching Vietnamese leakage when `target != 'vi'`,
    script-family mismatches (`ja`/`ko`/`zh`/`ru`/`th`/`hi`), or untranslated English/CJK when `target == 'vi'`.
    Carefully ignores isolated Vietnamese character names inside otherwise valid English sentences."""
    s = (text or "").strip()
    if len(s) < 6:
        return False
    code = resolve_target_lang_code(target_lang_code_or_name)
    non_space = re.sub(r"\s+", "", s)
    n_chars = max(1, len(non_space))

    vi_excl_n = len(_VI_EXCLUSIVE_CHARS_RE.findall(s))
    vi_func_hits = _VI_FUNCTION_WORDS_RE.findall(s)
    en_func_hits = _EN_FUNCTION_WORDS_RE.findall(s)

    if code != "vi":
        # Catch Vietnamese sentence leakage (while tolerating 1-2 Vietnamese proper names in an English sentence!)
        if len(vi_func_hits) >= 2 and len(en_func_hits) < len(vi_func_hits):
            return True
        if vi_excl_n >= 3 and (vi_excl_n / float(n_chars)) >= 0.035 and len(en_func_hits) < 2:
            return True
        if vi_excl_n >= 2 and len(vi_func_hits) >= 1 and len(en_func_hits) == 0:
            return True

    if code == "ja":
        jp_n = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", non_space))
        return (jp_n / float(n_chars)) < 0.14
    if code == "ko":
        ko_n = len(re.findall(r"[\uac00-\ud7af]", non_space))
        return (ko_n / float(n_chars)) < 0.14
    if code == "zh":
        zh_n = len(re.findall(r"[\u4e00-\u9fff]", non_space))
        kana_n = len(re.findall(r"[\u3040-\u30ff]", non_space))
        return (zh_n / float(n_chars)) < 0.14 or kana_n >= 3
    if code == "ru":
        ru_n = len(re.findall(r"[\u0400-\u04ff]", non_space))
        return (ru_n / float(n_chars)) < 0.18
    if code == "th":
        th_n = len(re.findall(r"[\u0e00-\u0e7f]", non_space))
        return (th_n / float(n_chars)) < 0.18
    if code == "hi":
        hi_n = len(re.findall(r"[\u0900-\u097f]", non_space))
        return (hi_n / float(n_chars)) < 0.18

    if code in ("en", "en-GB", "fr", "de", "es", "pt", "it", "id"):
        non_latin_n = len(
            re.findall(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff\u0e00-\u0e7f\u0900-\u097f]", non_space)
        )
        if (non_latin_n / float(n_chars)) >= 0.15:
            return True

    if code == "vi":
        non_latin_n = len(
            re.findall(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff\u0e00-\u0e7f\u0900-\u097f]", non_space)
        )
        if (non_latin_n / float(n_chars)) >= 0.15:
            return True
        any_vi_tone = bool(
            re.search(r"[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]", s, re.IGNORECASE)
        )
        words = s.split()
        if len(words) >= 5 and not any_vi_tone and len(vi_func_hits) == 0:
            return True
        if len(en_func_hits) >= 2 and len(vi_func_hits) == 0:
            return True

    return False


def enforce_texts_target_language(
    texts: List[str],
    target_lang_code_or_name: str,
    ai_mode: str = "gemini",
    offline_model_key: str = "qwen2.5-3b",
    context_note: str = "",
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[str]:
    """Verify every string in `texts` is written in `target_lang`; if ANY string leaked Vietnamese or
    another unintended language, automatically rewrite ONLY the offending strings into native `target_lang`
    (LLM high-quota JSON rewrite -> deterministic Google Translate fallback so 0 wrong-language lines survive)."""
    if not texts:
        return []
    code, en_spec, nat_name, _pron = get_llm_lang_spec(target_lang_code_or_name)
    out = list(texts)
    bad_idxs = [i for i, t in enumerate(out) if t and t.strip() and is_wrong_output_language(t, code)]
    if not bad_idxs:
        return out

    if log:
        log(
            f"🛡 Khóa ngôn ngữ đích: Phát hiện {len(bad_idxs)}/{len(out)} đoạn bị lệch ngôn ngữ "
            f"➜ Tự động chuyển hóa chuẩn 100% sang {en_spec}..."
        )

    chunk_sz = 28
    for st in range(0, len(bad_idxs), chunk_sz):
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy")
        sub_idxs = bad_idxs[st : st + chunk_sz]
        req_items = [{"id": i, "src": out[i]} for i in sub_idxs]
        ctx_line = f"\nCharacter & Story Context: {context_note[:600]}" if context_note else ""
        sys_fix = (
            f"You are a senior movie recap screenwriter and native {en_spec} localization editor.\n"
            f"CRITICAL RULE: Every `text` value in your JSON output MUST be written 100% in fluent, natural, "
            f"cinematic {en_spec} ({nat_name}). Keep character names intact, preserve exact plot facts and sentence length, "
            f"and NEVER leave Vietnamese or any other language.{ctx_line}\n"
            'Return ONLY valid JSON: {"items": [{"id": 0, "text": "..."}]}'
        )
        usr_fix = json.dumps({"items": req_items}, ensure_ascii=False)
        try:
            raw = generate_llm_response(
                sys_fix,
                usr_fix,
                ai_mode=ai_mode,
                offline_model_key=offline_model_key,
                json_mode=True,
                task_profile="high_quota",
                log=log,
                cancelled=cancelled,
            )
            parsed = _extract_json_obj(raw)
            for it in parsed.get("items") or []:
                idx_i = int(it.get("id", -1))
                fixed_t = str(it.get("text") or it.get("dst") or "").strip()
                if idx_i in sub_idxs and fixed_t and not is_wrong_output_language(fixed_t, code):
                    out[idx_i] = fixed_t
        except InterruptedError:
            raise
        except Exception:
            pass

    # Deterministic zero-key safety net for any line that STILL failed (e.g. offline / all LLM quotas busy)
    still_bad = [i for i in bad_idxs if is_wrong_output_language(out[i], code)]
    if still_bad:
        try:
            import concurrent.futures
            from . import translate

            def _fb_one(idx_b: int) -> Tuple[int, str]:
                try:
                    tr = translate._google_translate_raw(out[idx_b], src="auto", tgt=code, timeout=12.0)
                    return idx_b, (tr.strip() or out[idx_b])
                except Exception:
                    return idx_b, out[idx_b]

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(still_bad))) as ex:
                for idx_done, tr_done in ex.map(_fb_one, still_bad):
                    if tr_done:
                        out[idx_done] = tr_done
        except Exception:
            pass

    return out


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
    code, en_spec, nat_name, _ = get_llm_lang_spec(target_lang)
    if code == "vi":
        sys_p = (
            "Bạn là Chuyên gia Nội dung Số & SEO Video. Dựa vào lời thoại/tiêu đề video, hãy viết 100% bằng Tiếng Việt "
            "1 JSON hợp lệ gồm đúng 4 khóa:\n"
            '{"title": "Tiêu đề thu hút người xem", "description": "Mô tả hấp dẫn 2-4 câu để đăng YouTube/TikTok/Facebook", '
            '"summary": "Tóm tắt các ý chính của video gạch đầu dòng rõ ràng", "hashtags": "#hashtag1 #hashtag2 ... (8-12 thẻ sát chủ đề)"}'
        )
        usr_p = f"Tiêu đề gốc: {base_title}\n\nNội dung lời thoại:\n{script_text[:6000]}"
    else:
        sys_p = (
            f"You are a Senior YouTube/TikTok Video SEO Strategist. Based on the movie script below, write 100% in {en_spec} ({nat_name}) "
            "(even if the original filename is in Vietnamese or Chinese — translate the title cleanly!) "
            "a single valid JSON object with exact 4 keys:\n"
            '{"title": "High-CTR viral video title", "description": "Engaging 2-4 sentence description for YouTube/Facebook/TikTok", '
            '"summary": "Bullet-point summary of the key plot highlights", "hashtags": "#hashtag1 #hashtag2 ... (8-12 relevant tags)"}'
        )
        usr_p = f"Original Title Seed: {base_title}\n\nNarration Script:\n{script_text[:6000]}"
    raw = generate_llm_response(
        sys_p, usr_p, ai_mode=ai_mode, offline_model_key=offline_model_key,
        json_mode=True, task_profile="high_quota", log=log
    )
    obj = _extract_json_obj(raw)
    vals = [
        str(obj.get("title") or base_title).strip(),
        str(obj.get("description") or "").strip(),
        str(obj.get("summary") or "").strip(),
    ]
    fixed_vals = enforce_texts_target_language(
        vals, code, ai_mode=ai_mode, offline_model_key=offline_model_key, log=log
    )
    return {
        "title": fixed_vals[0],
        "description": fixed_vals[1],
        "summary": fixed_vals[2],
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
    narrate_lang_code: str = "",
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, object]:
    """Tier-1 Holistic Pass: Read the ENTIRE 1-3h movie transcript once to lock Character Names,
    Pronouns, Narrator Persona, and a chronological Multi-Act Blueprint strictly in the target language!"""
    max_c = 115000 if ai_mode == "gemini" else 26000
    script_blob = _format_recap_transcript_window(segments, max_chars=max_c)
    span_mins = max(1.0, (ep_end_sec - ep_start_sec) / 60.0)
    t_code, en_spec, nat_name, pron_hint = get_llm_lang_spec(narrate_lang_code or narrate_lang_name)

    prev_glossary = str(series_memory.get("character_glossary") or "").strip()
    if prev_glossary and is_wrong_output_language(prev_glossary, t_code):
        prev_glossary = enforce_texts_target_language(
            [prev_glossary], t_code, ai_mode=ai_mode, offline_model_key=offline_model_key, log=log, cancelled=cancelled
        )[0]

    if t_code == "vi":
        genre_desc = ""
        if genre_hint and genre_hint in gemini_translate.TRANSLATION_STYLES:
            g_title, g_rule = gemini_translate.TRANSLATION_STYLES[genre_hint]
            genre_desc = f"\n- Thể loại phim: {g_title} ({g_rule})"
        prev_note = (
            f"\n📌 SỔ TAY NHÂN VẬT TỪ TẬP TRƯỚC (Bắt buộc kế thừa 100%): {prev_glossary}"
            if prev_glossary else ""
        )
        sys_p = (
            "Bạn là Tổng Đạo diễn Biên kịch Review Phim chuyên nghiệp bằng Tiếng Việt.\n"
            f"Bộ phim/tập phim này dài {span_mins:.1f} phút (từ giây {ep_start_sec:.1f} đến {ep_end_sec:.1f}).{genre_desc}{prev_note}\n"
            f"Nhiệm vụ TẦNG 1: Đọc toàn bộ lời thoại từ đầu tới cuối để lập ĐỀ CƯƠNG TỔNG & SỔ KHÓA NHÂN VẬT 100% bằng Tiếng Việt cho video review gồm {n_beats} phân đoạn (chia làm {n_acts} Hồi nối tiếp nhau):\n"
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
        default_persona = "Ngôi thứ 3 điện ảnh, mạch lạc, cuốn hút, nhất quán 100%."
        default_act_fmt = "Phần {i}/{n} của mạch phim"
    else:
        g_en = GENRE_STYLE_HINTS_EN.get(genre_hint, GENRE_STYLE_HINTS_EN["review_recap"])
        prev_note = (
            f"\n- CHARACTER GLOSSARY FROM PREVIOUS EPISODE (MUST inherit 100%): {prev_glossary}"
            if prev_glossary else ""
        )
        sys_p = (
            f"You are a Chief Movie Recap Showrunner writing 100% in {en_spec} ({nat_name}).\n"
            f"CRITICAL LANGUAGE LOCK: Even if the input movie transcript or subtitles are in Vietnamese, Chinese, or another language, "
            f"EVERY SINGLE text value in your JSON output (`narrator_persona`, `character_bible`, `overall_synopsis`, and `acts[].summary`) "
            f"MUST be written strictly in {en_spec} ({nat_name}). NEVER output Vietnamese!\n"
            f"- Movie window: {span_mins:.1f} minutes ({ep_start_sec:.1f}s to {ep_end_sec:.1f}s).\n"
            f"- Tone & Genre Guide: {g_en}{prev_note}\n"
            f"TIER-1 TASK: Read the full transcript and build the Master Story Bible for a {n_beats}-beat recap divided into {n_acts} chronological Acts:\n"
            f"1. `narrator_persona`: Objective, gripping third-person cinematic narrator voice in {en_spec} (never use first-person 'I/we').\n"
            f"2. `character_bible`: List ALL key characters with ONE fixed canonical name and ONE fixed pronoun ({pron_hint}) in {en_spec}.\n"
            f"3. `overall_synopsis`: 4–6 sentence end-to-end plot arc in {en_spec} from opening incident to climax and resolution.\n"
            f"4. `acts`: Split [{ep_start_sec:.1f}, {ep_end_sec:.1f}] into {n_acts} contiguous Acts following real plot turning points (`act_start`, `act_end`, `summary` in {en_spec}).\n"
            "Return ONLY one valid JSON object:\n"
            '{\n'
            f'  "narrator_persona": "Gripping third-person cinematic storytelling in {en_spec}, crisp pacing...",\n'
            f'  "character_bible": "Character A (protagonist - always {pron_hint.split("/")[0]}), Character B (ally)...",\n'
            f'  "overall_synopsis": "Complete main storyline written in {en_spec}...",\n'
            '  "acts": [\n'
            f'    {{"act_start": 0.0, "act_end": 1800.0, "summary": "Key plot turning points of Act 1 in {en_spec}..."}}\n'
            '  ]\n'
            '}'
        )
        usr_p = (
            f"TARGET OUTPUT LANGUAGE: {en_spec} ({nat_name}) ONLY — DO NOT OUTPUT VIETNAMESE.\n\n"
            f"SOURCE MOVIE TRANSCRIPT ({ep_start_sec:.1f}s -> {ep_end_sec:.1f}s):\n{script_blob}"
        )
        default_persona = f"Gripping third-person cinematic narrator in {en_spec}, consistent names and pronouns."
        default_act_fmt = "Act {i} of {n}"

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
            "summary": str(a_obj.get("summary") or default_act_fmt.format(i=idx + 1, n=n_acts)).strip(),
        })
        cursor = a_en

    persona_s = str(obj.get("narrator_persona") or default_persona).strip()
    char_s = str(obj.get("character_bible") or prev_glossary).strip()
    syn_s = str(obj.get("overall_synopsis") or "").strip()

    # Enforce Tier-1 Bible fields strictly in `t_code` so Vietnamese NEVER leaks into Tier-2 Act passes!
    bible_pack = [persona_s, char_s, syn_s] + [a["summary"] for a in clean_acts]
    fixed_bible = enforce_texts_target_language(
        bible_pack, t_code, ai_mode=ai_mode, offline_model_key=offline_model_key, log=log, cancelled=cancelled
    )
    persona_s, char_s, syn_s = fixed_bible[0], fixed_bible[1], fixed_bible[2]
    for idx, act_d in enumerate(clean_acts):
        act_d["summary"] = fixed_bible[3 + idx]

    return {
        "narrator_persona": persona_s,
        "character_bible": char_s,
        "overall_synopsis": syn_s,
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
    narrate_lang_code: str = "",
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[List[dict], str, str, str]:
    """Run one narrative generation pass strictly locked to `master_bible`, `trailing_narration_tail`, and `target_lang`."""
    max_c = 115000 if ai_mode == "gemini" else 26000
    script_blob = _format_recap_transcript_window(segs_slice, max_chars=max_c)
    span_mins = max(1.0, (win_end - win_start) / 60.0)
    t_code, en_spec, nat_name, pron_hint = get_llm_lang_spec(narrate_lang_code or narrate_lang_name)

    is_first_part = part_role in ("full", "first_half", "act_first")
    is_last_part = part_role in ("full", "second_half", "act_last")

    locked_char_bible = str((master_bible or {}).get("character_bible") or series_memory.get("character_glossary") or "").strip()
    story_so_far_s = str(series_memory.get("story_so_far") or "").strip()
    last_cliff_s = str(series_memory.get("last_episode_cliffhanger") or "").strip()

    # Sanitize rolling memory if it ever came from a different language session
    mem_check = [locked_char_bible, story_so_far_s, last_cliff_s, trailing_narration_tail, act_summary_hint]
    if any(m and is_wrong_output_language(m, t_code) for m in mem_check):
        mem_fixed = enforce_texts_target_language(
            mem_check, t_code, ai_mode=ai_mode, offline_model_key=offline_model_key, log=log, cancelled=cancelled
        )
        locked_char_bible, story_so_far_s, last_cliff_s, trailing_narration_tail, act_summary_hint = mem_fixed

    if t_code == "vi":
        genre_desc = ""
        if genre_hint and genre_hint in gemini_translate.TRANSLATION_STYLES:
            g_title, g_rule = gemini_translate.TRANSLATION_STYLES[genre_hint]
            genre_desc = f"\n- Thể loại & Văn phong khóa chặt cho cả bộ phim: {g_title} ({g_rule})"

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
        if story_so_far_s:
            mem_blocks.append(f"📖 TÓM TẮT MẠCH TRUYỆN ĐÃ KỂ TRƯỚC ĐÓ:\n{story_so_far_s}")
        if trailing_narration_tail:
            mem_blocks.append(
                "✍️ CÂU CUỐI VỪA ĐỌC Ở HỒI TRƯỚC (Hãy viết phân đoạn đầu tiên nối tiếp tự nhiên ngay sau câu này):\n"
                + trailing_narration_tail
            )
        elif last_cliff_s:
            mem_blocks.append(f"🔗 ĐIỂM KẾT TẬP TRƯỚC CẦN NỐI MẠCH:\n{last_cliff_s}")

        ep_rules_str = ("\n" + "\n".join(ep_rules)) if ep_rules else ""
        sys_p = (
            "Bạn là Biên kịch Review & Tóm tắt Phim chuyên nghiệp hàng đầu bằng Tiếng Việt.\n"
            f"Phần phim này dài {span_mins:.1f} phút (từ giây {win_start:.1f} đến giây {win_end:.1f}). "
            f"Hãy đọc kỹ lời thoại và viết đúng khoảng {n_beats} phân đoạn kể chuyện 100% bằng Tiếng Việt "
            f"trải đều theo đúng trình tự thời gian từ {win_start:.1f}s đến {win_end:.1f}s.{genre_desc}{ep_rules_str}\n"
            f"- Mỗi phân đoạn (`narration`) là 1-2 câu hoàn chỉnh, tròn ý, dài khoảng {max(14, words_per_beat - 5)} đến {words_per_beat + 5} từ, "
            "câu chữ gãy gọn để diễn viên đọc hết câu dứt khoát, không viết câu lê thê quá dài.\n"
            "- GIỮ THỐNG NHẤT TUYỆT ĐỐI 100% tên nhân vật, đại từ nhân xưng (anh/cô/hắn/bà/ông...) và giọng kể xuyên suốt tất cả các phân đoạn.\n"
            f"- Trường `scene_start` và `scene_end` BẮT BUỘC chỉ đúng mốc giây thực tế [{win_start:.1f}, {win_end:.1f}] của chính cảnh phim đang được kể trong `narration`, tăng dần theo mạch phim.\n"
            "- LƯU Ý CÚ PHÁP JSON: Tuyệt đối KHÔNG dùng dấu ngoặc kép (\") bên trong lời bình `narration` (hãy dùng dấu nháy đơn '...' nếu cần trích dẫn) và luôn đặt dấu phẩy (,) ngăn cách đầy đủ giữa các trường/phần tử.\n"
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
    else:
        g_en = GENRE_STYLE_HINTS_EN.get(genre_hint, GENRE_STYLE_HINTS_EN["review_recap"])
        ep_rules = []
        if ep_total > 1:
            ep_rules.append(f"- This is EPISODE {ep_index}/{ep_total} of a multi-part movie recap series (covering {win_start:.1f}s to {win_end:.1f}s).")
            if is_first_part:
                if ep_index == 1:
                    ep_rules.append("- Beat 1 must establish the setting and main protagonist with immediate narrative momentum.")
                else:
                    ep_rules.append(f"- Beat 1 of Episode {ep_index} must connect seamlessly from the end of Episode {ep_index - 1}.")
            else:
                ep_rules.append("- CONTINUATION ACT inside the same video: start seamlessly right after the previous Act's final sentence (DO NOT re-introduce the film or repeat earlier events).")
            if is_last_part:
                if ep_index < ep_total:
                    ep_rules.append(f"- The final beat of Episode {ep_index} must end on a gripping cliffhanger leading into Episode {ep_index + 1}.")
                else:
                    ep_rules.append(f"- SERIES FINALE ({ep_index}/{ep_total}): deliver a complete, resonant resolution for the entire film.")
        else:
            if not is_first_part:
                ep_rules.append("- CONTINUATION ACT of the same movie recap: continue seamlessly from the previous Act's final sentence without restarting or repeating earlier plot points.")
            if is_last_part and part_role != "full":
                ep_rules.append("- FINAL ACT of the movie recap: build through the climax and conclude the film's ending satisfyingly.")

        mem_blocks = []
        if locked_char_bible:
            mem_blocks.append(f"LOCKED CHARACTER NAMES & PRONOUNS (OBEY 100% IN EVERY BEAT):\n{locked_char_bible}")
        if master_bible and master_bible.get("narrator_persona"):
            mem_blocks.append(f"FIXED NARRATOR VOICE:\n{master_bible['narrator_persona']}")
        if master_bible and master_bible.get("overall_synopsis"):
            mem_blocks.append(f"OVERALL MOVIE PLOT ARC:\n{master_bible['overall_synopsis']}")
        if act_summary_hint:
            mem_blocks.append(f"KEY EVENTS OF THIS ACT ({win_start:.1f}s -> {win_end:.1f}s):\n{act_summary_hint}")
        if story_so_far_s:
            mem_blocks.append(f"STORY ALREADY NARRATED EARLIER:\n{story_so_far_s}")
        if trailing_narration_tail:
            mem_blocks.append(
                "FINAL SENTENCES OF PREVIOUS ACT (Continue the next beat naturally right after this):\n"
                + trailing_narration_tail
            )
        elif last_cliff_s:
            mem_blocks.append(f"PREVIOUS EPISODE CLIFFHANGER TO BRIDGE FROM:\n{last_cliff_s}")

        ep_rules_str = ("\n" + "\n".join(ep_rules)) if ep_rules else ""
        len_rule = (
            f"roughly {max(35, words_per_beat * 2)} to {words_per_beat * 3 + 15} characters"
            if t_code in ("ja", "zh")
            else f"roughly {max(14, words_per_beat - 5)} to {words_per_beat + 5} words"
        )
        sys_p = (
            f"You are an elite Movie Recap Screenwriter writing 100% in {en_spec} ({nat_name}).\n"
            f"CRITICAL LANGUAGE LOCK: Even if the input dialogue transcript is in Vietnamese, Chinese, or another source language, "
            f"EVERY SINGLE field in your JSON (`character_glossary`, `episode_summary`, `cliffhanger`, and 100% of `chapters[].narration`) "
            f"MUST be written strictly in natural, idiomatic {en_spec} ({nat_name}). NEVER output Vietnamese!\n"
            f"This movie segment spans {span_mins:.1f} minutes ({win_start:.1f}s to {win_end:.1f}s). "
            f"Write approximately {n_beats} chronological story beats distributed smoothly across [{win_start:.1f}s, {win_end:.1f}s].\n"
            f"- Genre & Pacing Style: {g_en}{ep_rules_str}\n"
            f"- Each `narration` beat must be 1–2 complete, punchy sentences ({len_rule}) written in {en_spec} ({nat_name}) for crisp voiceover delivery.\n"
            f"- Maintain 100% consistent character names, third-person pronouns ({pron_hint}), and narrator tone across all beats.\n"
            f"- `scene_start` and `scene_end` MUST point to the exact real timestamps within [{win_start:.1f}, {win_end:.1f}] matching the scene described, strictly increasing.\n"
            "- STRICT JSON SYNTAX: NEVER place unescaped double quotes (\") inside `narration` strings (use single quotes '...' if quoting dialogue) and always separate every JSON field and chapter object with a comma (,).\n"
            "Return ONLY one valid JSON object:\n"
            '{\n'
            f'  "character_glossary": "Character A ({pron_hint.split("/")[0]}), Character B...",\n'
            f'  "episode_summary": "Concise 2-3 sentence summary in {en_spec} of events covered...",\n'
            f'  "cliffhanger": "Closing turning point of this section in {en_spec}...",\n'
            '  "chapters": [\n'
            f'    {{"scene_start": 15.0, "scene_end": 48.0, "narration": "Engaging {en_spec} narration matching the 15s-48s scene..."}}\n'
            '  ]\n'
            '}'
        )
        usr_parts = [f"MANDATORY OUTPUT LANGUAGE: {en_spec} ({nat_name}) ONLY — ZERO VIETNAMESE ALLOWED."]
        if mem_blocks:
            usr_parts.append("\n\n".join(mem_blocks))
        usr_parts.append(f"SOURCE MOVIE DIALOGUE TRANSCRIPT ({win_start:.1f}s -> {win_end:.1f}s):\n{script_blob}")
        usr_p = "\n\n".join(usr_parts)

    obj: dict = {}
    last_raw = ""
    for attempt_rp in range(2):
        eff_sys_p = (
            sys_p
            if attempt_rp == 0
            else (sys_p + "\nCRITICAL RETRY: Ensure 100% strict RFC-8259 JSON with commas after every field/object and NO double quotes inside strings!")
        )
        last_raw = generate_llm_response(
            eff_sys_p, usr_p, ai_mode=ai_mode, offline_model_key=offline_model_key,
            json_mode=True, task_profile=task_profile, log=log, cancelled=cancelled
        )
        try:
            obj = _extract_json_obj(last_raw)
            if isinstance(obj.get("chapters"), list) and len(obj.get("chapters")) > 0:
                break
        except Exception:
            obj = {}

    raw_chapters_list = obj.get("chapters") if isinstance(obj.get("chapters"), list) else []
    if not raw_chapters_list and last_raw:
        # Regex field-level emergency salvage so a slightly mangled response still recovers all beats cleanly!
        for m_ch in re.finditer(
            r'\{\s*"scene_start"\s*:\s*([0-9.]+)\s*,\s*"scene_end"\s*:\s*([0-9.]+)\s*,\s*"narration"\s*:\s*"((?:\\.|[^"\\])+)"\s*\}',
            last_raw,
        ):
            raw_chapters_list.append({
                "scene_start": float(m_ch.group(1)),
                "scene_end": float(m_ch.group(2)),
                "narration": m_ch.group(3).replace('\\"', '"').replace("\\n", " ").strip(),
            })

    chapters: List[dict] = []
    for ch in raw_chapters_list:
        if not isinstance(ch, dict):
            continue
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

    glossary = str(obj.get("character_glossary") or locked_char_bible or "").strip()
    ep_sum = str(obj.get("episode_summary") or "").strip()
    cliff = str(obj.get("cliffhanger") or "").strip()

    # Post-Generation Hard Language Verification & Automatic Rewrite Guard!
    if chapters:
        all_pack = [c["narration"] for c in chapters] + [glossary, ep_sum, cliff]
        fixed_pack = enforce_texts_target_language(
            all_pack,
            t_code,
            ai_mode=ai_mode,
            offline_model_key=offline_model_key,
            context_note=locked_char_bible,
            log=log,
            cancelled=cancelled,
        )
        n_ch = len(chapters)
        for i in range(n_ch):
            chapters[i]["narration"] = fixed_pack[i]
        glossary, ep_sum, cliff = fixed_pack[n_ch], fixed_pack[n_ch + 1], fixed_pack[n_ch + 2]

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
    narrate_lang_code: str = "",
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Tuple[List[dict], Dict[str, str]]:
    """Generate a full episode Movie Recap storyboard (supports 14-25 min episodes via Multi-Act pass & series memory)."""
    mem = dict(series_memory or {})
    eff_genre = genre_hint or str(mem.get("genre_style") or "")
    t_code, en_spec, _nat_name, _pron = get_llm_lang_spec(narrate_lang_code or narrate_lang_name)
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
            narrate_lang_code=t_code,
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
        # 2-Tier Master Story Bible -> Multi-Act Script Synthesis (~22-25 beats per Act, 100% unified language, pronouns & arc!)
        n_acts = 2 if n_beats <= 48 else (3 if n_beats <= 72 else 4)
        if log:
            log(f"  🗺 [Tầng 1/2] AI đang đọc trọn mạch phim để khóa Bảng tên nhân vật, Ngôn ngữ ({en_spec}) & Đề cương {n_acts} Hồi...")
        bible = _build_master_story_bible(
            segments=segments,
            ep_start_sec=ep_start_sec,
            ep_end_sec=ep_end_sec,
            n_beats=n_beats,
            n_acts=n_acts,
            narrate_lang_name=narrate_lang_name,
            narrate_lang_code=t_code,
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
        act_lbl = "Hồi" if t_code == "vi" else "Act"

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
                log(f"  ✍️ [Tầng 2/2] Đang viết lời bình Hồi {a_i + 1}/{len(acts_plan)} ({act_beats} phân cảnh · khóa ngôn ngữ {en_spec})...")

            ch_a, gl_a, sum_a, cliff_a = _generate_recap_pass(
                segs_slice=act_segs,
                win_start=a_st,
                win_end=a_en,
                n_beats=act_beats,
                words_per_beat=words_per_beat,
                narrate_lang_name=narrate_lang_name,
                narrate_lang_code=t_code,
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
                rolling_mem["story_so_far"] = f"{prev_s}\n[{act_lbl} {a_i + 1}]: {sum_a}".strip()[-3800:]
            if ch_a:
                tail_sents = [x["narration"] for x in ch_a[-2:]]
                trailing_tail = " ".join(tail_sents)[-360:]
            cliff = cliff_a or (chapters[-1]["narration"] if chapters else "")

        glossary = str(bible.get("character_bible") or rolling_mem.get("character_glossary") or "")
        ep_sum = " ".join(act_summaries).strip() or str(bible.get("overall_synopsis") or "").strip()
        cliff = cliff if chapters else ""

    updated_mem = dict(mem)
    updated_mem["narrate_lang"] = t_code
    if eff_genre:
        updated_mem["genre_style"] = eff_genre
    if glossary:
        updated_mem["character_glossary"] = glossary[:2400]
    old_story = str(mem.get("story_so_far") or "").strip()
    if ep_sum:
        ep_tag = f"- Tập {ep_index}:" if t_code == "vi" else f"- Episode {ep_index}:"
        story_lines = [
            ln for ln in old_story.splitlines()
            if not ln.strip().startswith((f"- Tập {ep_index}:", f"- Episode {ep_index}:"))
        ]
        story_lines.append(f"{ep_tag} {ep_sum}")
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
