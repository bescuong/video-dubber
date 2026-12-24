"""Context-aware Dubbing Script Translation via Google Gemini API with High-to-Low Model Cascade."""
from __future__ import annotations

import base64
import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple


def _build_ssl_context() -> ssl.SSLContext:
    """Build SSLContext backed by certifi CA bundle + Windows Root Store so HTTPS never fails on fresh Windows."""
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
        try:
            ctx.load_default_certs()
        except Exception:
            pass
        return ctx
    except Exception:
        return ssl.create_default_context()


# =============================================================================
# 1. EXACT PRIORITY CASCADE (HIGH -> LOW) MATCHING USER'S QUOTA DASHBOARD
# =============================================================================
# Strictly ordered across ALL active Text-out & Gemma-4 models with >0 Free-Tier quota
# (~29,920+ RPD combined, plus Unlimited RPD Live WebSocket emergency fallback!).
GEMINI_MODEL_TIERS: List[Tuple[str, List[str]]] = [
    ("Gemini 4 Hydrogen (20 RPD)", [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen-preview",
        "gemini-4.0-hydrogen",
    ]),
    ("Gemini 3.8 Flash (20 RPD)", [
        "gemini-3.8-flash",
        "gemini-3.8-flash-preview",
    ]),
    ("Gemini 3.6 Flash (20 RPD)", [
        "gemini-3.6-flash",
        "gemini-3.6-flash-preview",
    ]),
    ("Gemini 3 Flash (20 RPD)", [
        "gemini-3-flash-preview",
        "gemini-3-flash",
        "gemini-3.0-flash",
    ]),
    ("Gemini 3.5 Flash Lite (500 RPD)", [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite-preview",
    ]),
    ("Gemini 3.1 Flash Lite (500 RPD)", [
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite-preview",
    ]),
    ("Gemma 4 31B (14.400 RPD)", [
        "gemma-4-31b-it",
        "gemma-4-31b",
    ]),
    ("Gemma 4 26B (14.400 RPD)", [
        "gemma-4-26b-a4b-it",
        "gemma-4-26b-it",
        "gemma-4-26b",
    ]),
    ("Gemini 2.5 Flash Lite (20 RPD)", [
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash-lite-preview",
    ]),
    ("Gemini Robotics ER 2 (20 RPD · Vision)", [
        "gemini-robotics-er-2-preview",
        "gemini-robotics-er-2",
    ]),
]

# Keywords identifying 0-quota (0/0 RPD) or non-text-generation endpoints to exclude
_EXCLUDED_MODEL_KEYWORDS = (
    "tts", "image", "banana", "transcribe", "embedding", "imagen",
    "veo", "lyria", "aqa", "argon", "carbon", "neon", "3.1-pro", "2.5-pro",
    "pro-latest", "gemini-2-flash", "gemini-2.0-flash", "computer-use",
    "deep-research", "antigravity", "omni-", "genie", "decision",
)


# =============================================================================
# 2. DUBBING GENRE & REGISTER STYLE GUIDES
# =============================================================================
TRANSLATION_STYLES: Dict[str, Tuple[str, str]] = {
    "auto_natural": (
        "✨ Tự động chuẩn văn nói & bối cảnh (Khuyên dùng)",
        "Tự động phân tích nội dung toàn bộ hội thoại để nhận diện chính xác thể loại video, mối quan hệ nhân vật "
        "và dịch bằng khẩu ngữ tự nhiên, mượt mà, giàu cảm xúc như biên kịch lồng tiếng bản xứ."
    ),
    "movie_drama": (
        "🎬 Phim truyện / Tâm lý / Đời thường",
        "Văn phong thoại phim điện ảnh & truyền hình: câu chữ tự nhiên, giàu cảm xúc, sử dụng linh hoạt từ ngữ khẩu ngữ "
        "đời thực, xưng hô chuẩn xác theo vai vế và tình cảm giữa các nhân vật (anh-em, bố-con, cậu-tớ, mày-tao, ông-tôi...)."
    ),
    "review_recap": (
        "🎙 Review Phim / Tóm tắt cốt truyện",
        "Văn phong thuyết minh Review phim chuyên nghiệp: nhịp câu gãy gọn, súc tích, lôi cuốn, dùng từ đắt giá, "
        "kể chuyện mạch lạc, hấp dẫn người nghe từ đầu đến cuối."
    ),
    "tiktok_vlog": (
        "😂 Hài hước / Vlog / TikTok - Shorts",
        "Văn phong trẻ trung, đời thường, năng động, gần gũi mạng xã hội; dịch thoát ý tự nhiên các câu đùa, "
        "tiếng lóng (slang) và thành ngữ sang cách nói tự nhiên, duyên dáng, không dịch cứng từng chữ."
    ),
    "wuxia_historical": (
        "⚔️ Cổ trang / Tiên hiệp / Kiếm hiệp",
        "Văn phong cổ trang - kiếm hiệp - tu tiên chuẩn mực: dùng từ Hán-Việt hào sảng, trang nhã đúng ngữ cảnh; "
        "xưng hô chuẩn cổ phong (huynh - đệ - muội, tại hạ - các hạ, công tử - cô nương, bệ hạ - thần, sư phụ - đồ nhi, ngươi - ta, bản tọa...)."
    ),
    "anime_cartoon": (
        "🌸 Anime / Hoạt hình / Game",
        "Văn phong lồng tiếng Anime & Hoạt hình sống động: thể hiện rõ cá tính từng nhân vật, câu cảm thán tự nhiên, "
        "nhịp điệu biểu cảm cao, phù hợp lứa tuổi nhân vật."
    ),
    "docu_news": (
        "📚 Khoa học / Tài liệu / Tin tức / Kiến thức",
        "Văn phong thuyết minh tài liệu, giáo dục & bản tin: câu văn mạch lạc, chuẩn xác về thuật ngữ chuyên môn, "
        "lịch sự, rõ ràng, uy tín nhưng vẫn êm tai khi đọc thành tiếng."
    ),
    "sales_marketing": (
        "🛍 Quảng cáo / Review Sản phẩm / Bán hàng",
        "Văn phong giới thiệu sản phẩm cuốn hút, thuyết phục, nhấn mạnh lợi ích tự nhiên, gần gũi và tạo thiện cảm cho người xem."
    ),
}


# Cache resolved model list per API key for the current process session
_RESOLVED_MODELS_CACHE: Dict[str, List[Tuple[str, str]]] = {}


def parse_api_keys(raw_keys: str) -> List[str]:
    """Parse one or multiple Gemini API keys (separated by newline, comma, or semicolon)."""
    if not raw_keys:
        return []
    parts = re.split(r"[\s,;]+", raw_keys.strip())
    out = []
    for p in parts:
        k = p.strip()
        if len(k) >= 20 and k not in out:
            out.append(k)
    return out


def _is_excluded_model(model_id: str, display_name: str) -> bool:
    combined = f"{model_id} {display_name}".lower()
    return any(kw in combined for kw in _EXCLUDED_MODEL_KEYWORDS)


def _matches_tier_slug(model_id: str, slugs: List[str]) -> bool:
    mid = model_id.lower()
    for s in slugs:
        s_low = s.lower()
        if mid == s_low:
            return True
        if mid.startswith(s_low + "-"):
            rest = mid[len(s_low) + 1:]
            # Prevent non-lite tier (e.g. gemini-3-flash) from matching a -lite model!
            if "lite" not in s_low and rest.startswith("lite"):
                continue
            return True
    return False


def _reorder_models_for_profile(
    base_models: List[Tuple[str, str]],
    task_profile: str = "flagship",
) -> List[Tuple[str, str]]:
    """Route different app workloads across specialized quota pools so scarce 20-RPD Flagship models
    are preserved 100% for main movie dialogue & recap storytelling!

    - `flagship`   : High -> Low (`Gemini 4 Hydrogen` -> `3.8` -> `3.6` -> `3` -> `Flash Lite 1K` -> `Gemma 4 28.8K`).
    - `high_quota` : `Flash Lite (1,000 RPD)` & `Gemma 4 31B/26B (28,800 RPD)` FIRST (for channel titles, SEO, key ping!).
    - `vision_ocr` : `Flash Lite (1,000 RPD)` & `Robotics ER 2 (Vision)` FIRST, excluding text-only `gemma-` if needed.
    """
    if task_profile == "high_quota":
        def _hq_rank(item: Tuple[str, str]) -> int:
            mid = item[0].lower()
            if "3.5-flash-lite" in mid:
                return 0
            if "3.1-flash-lite" in mid:
                return 1
            if "gemma-4-31b" in mid:
                return 2
            if "gemma-4-26b" in mid:
                return 3
            if "2.5-flash-lite" in mid:
                return 4
            return 10
        return sorted(base_models, key=_hq_rank)

    if task_profile == "vision_ocr":
        vis_only = [m for m in base_models if not m[0].lower().startswith("gemma-")]
        def _vis_rank(item: Tuple[str, str]) -> int:
            mid = item[0].lower()
            if "3.5-flash-lite" in mid:
                return 0
            if "3.1-flash-lite" in mid:
                return 1
            if "robotics" in mid:
                return 2
            if "2.5-flash-lite" in mid:
                return 3
            return 8
        return sorted(vis_only or base_models, key=_vis_rank)

    return list(base_models)


def resolve_ordered_models(
    api_key: str,
    force_refresh: bool = False,
    task_profile: str = "flagship",
) -> List[Tuple[str, str]]:
    """Query Google AI Studio `/v1beta/models` to resolve exact live model IDs
    while strictly preserving High-to-Low or Task-Aware priority order.

    Returns list of `(model_id, display_label)`.
    """
    if not force_refresh and api_key in _RESOLVED_MODELS_CACHE:
        return _reorder_models_for_profile(_RESOLVED_MODELS_CACHE[api_key], task_profile)

    live_catalog: List[dict] = []
    url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "VideoDubber-Studio",
            "x-goog-api-key": api_key,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=12, context=_build_ssl_context()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for m in data.get("models", []):
                methods = m.get("supportedGenerationMethods", []) or []
                if "generateContent" not in methods:
                    continue
                raw_name = m.get("name", "")
                mid = raw_name.split("/", 1)[1] if "/" in raw_name else raw_name
                disp = m.get("displayName", mid)
                if _is_excluded_model(mid, disp):
                    continue
                live_catalog.append({"id": mid, "display": disp})
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        if e.code in (400, 401, 403) and ("API_KEY_INVALID" in err_body or "API key not valid" in err_body):
            raise RuntimeError("Khóa Gemini API không hợp lệ. Vui lòng kiểm tra lại mã Key từ Google AI Studio.")
    except Exception:
        pass

    ordered: List[Tuple[str, str]] = []
    seen_ids = set()

    for tier_label, candidate_slugs in GEMINI_MODEL_TIERS:
        matched_id = None

        if live_catalog:
            # 1. Exact displayName match (ignoring our "(xxx RPD)" suffix)
            clean_tier_name = tier_label.split("(")[0].strip().lower()
            for m in live_catalog:
                if m["display"].strip().lower() == clean_tier_name:
                    matched_id = m["id"]
                    break

            # 2. Prefix/slug match in live catalog
            if not matched_id:
                for m in live_catalog:
                    if _matches_tier_slug(m["id"], candidate_slugs):
                        matched_id = m["id"]
                        break

        # 3. Fallback to canonical slug if live catalog wasn't available or didn't list preview alias
        if matched_id:
            if matched_id not in seen_ids:
                ordered.append((matched_id, tier_label))
                seen_ids.add(matched_id)
        elif not live_catalog:
            # Offline/unlisted fallback: include primary slug
            primary = candidate_slugs[0]
            if primary not in seen_ids:
                ordered.append((primary, tier_label))
                seen_ids.add(primary)

    # Safety fallback if future Google rename changed all IDs
    if not ordered:
        for tier_label, candidate_slugs in GEMINI_MODEL_TIERS:
            ordered.append((candidate_slugs[0], tier_label))

    _RESOLVED_MODELS_CACHE[api_key] = ordered
    return _reorder_models_for_profile(ordered, task_profile)


def test_gemini_api_key(raw_keys: str) -> Tuple[bool, str, List[str]]:
    """Validate API key(s) against Google AI Studio WITHOUT burning scarce 20-RPD Flagship slots!"""
    keys = parse_api_keys(raw_keys)
    if not keys:
        return False, "Vui lòng nhập ít nhất 1 khóa Gemini API hợp lệ (bắt đầu bằng AIza...).", []

    try:
        flagship_models = resolve_ordered_models(keys[0], force_refresh=True, task_profile="flagship")
        ping_candidates = resolve_ordered_models(keys[0], force_refresh=False, task_profile="high_quota")
        ping_ok = False
        active_ping = ""
        last_err = ""
        for mid, label in ping_candidates:
            ok, _, err = _call_gemini_generate(
                api_key=keys[0],
                model_id=mid,
                system_prompt="Reply OK.",
                user_prompt="Hi",
                json_mode=False,
                timeout=14,
            )
            if ok:
                ping_ok = True
                active_ping = f"{label} [{mid}]"
                break
            last_err = f"{label}: {err}"

        model_names = [f"{idx + 1}. {lbl}  [{mid}]" for idx, (mid, lbl) in enumerate(flagship_models)]
        model_names.extend([
            "★ Chuyên biệt Phân vai & Thể loại: Gemini Decision 1 (10.000 RPD · 200 RPM · 0 output token)",
            "★ Chuyên biệt Lồng tiếng & Phao dịch: Gemini 4 Live / 3.8 Live WebSocket (Không giới hạn lượt!)",
            "★ Chuyên biệt Nhận dạng giọng nói: Gemini Transcribe 1 (300 RPD) + Transcribe Live (Unlimited)",
            "★ Chuyên biệt Ghép cảnh Recap & Lọc Clip: Gemini Embedding 2 & 1 (2.000 RPD · 100 RPM)",
        ])
        if ping_ok:
            msg = (
                f"✅ Kết nối thành công ({len(keys)} Key · Tổng hạn mức >42.000 lượt/ngày + Live Không giới hạn)!\n"
                f"Đã xác thực qua kênh hạn mức lớn (bảo toàn 100% lượt Gemini 4 Hydrogen): {active_ping}"
            )
            return True, msg, model_names
        return False, f"Key hợp lệ nhưng tất cả model đang hết hạn mức hoặc bận ({last_err}).", model_names
    except Exception as e:
        return False, str(e), []


# =============================================================================
# 3. LOW-LEVEL GEMINI GENERATE CONTENT CALL & JSON PARSER
# =============================================================================
def _call_gemini_generate(
    api_key: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    json_mode: bool = True,
    timeout: int = 75,
    inline_images: Optional[List[Tuple[str, bytes]]] = None,
    max_output_tokens: int = 16384,
) -> Tuple[bool, str, str]:
    """Call Gemini REST `generateContent` (Text or Multimodal Vision). Returns `(success, response_text, error_reason)`."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(model_id)}:generateContent"
    )
    eff_max_toks = 8192 if model_id.lower().startswith("gemma-") else max(4096, int(max_output_tokens))
    gen_cfg: dict = {
        "temperature": 0.2 if inline_images else 0.25,
        "maxOutputTokens": eff_max_toks,
    }
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"

    user_parts: List[dict] = [{"text": user_prompt}]
    if inline_images:
        for mime_type, raw_bytes in inline_images:
            user_parts.append({
                "inlineData": {
                    "mimeType": mime_type,
                    "data": base64.b64encode(raw_bytes).decode("ascii"),
                }
            })

    body = {
        "systemInstruction": {
            "parts": [{"text": system_prompt}],
        },
        "contents": [
            {"role": "user", "parts": user_parts},
        ],
        "generationConfig": gen_cfg,
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ],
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
        with urllib.request.urlopen(req, timeout=timeout, context=_build_ssl_context()) as resp:
            resp_json = json.loads(resp.read().decode("utf-8"))
            candidates = resp_json.get("candidates", [])
            if not candidates:
                block_reason = resp_json.get("promptFeedback", {}).get("blockReason", "EMPTY_CANDIDATES")
                return False, "", f"Không có phản hồi ({block_reason})"
            parts = candidates[0].get("content", {}).get("parts", [])
            # Skip thought parts if thinking model emits thought=True parts
            text_chunks = [p.get("text", "") for p in parts if not p.get("thought", False) and "text" in p]
            if not text_chunks:
                text_chunks = [p.get("text", "") for p in parts if "text" in p]
            out_txt = "".join(text_chunks).strip()
            if not out_txt:
                fin = candidates[0].get("finishReason", "EMPTY")
                return False, "", f"Phản hồi rỗng ({fin})"
            return True, out_txt, ""
    except urllib.error.HTTPError as e:
        raw_err = e.read().decode("utf-8", errors="ignore")
        try:
            ej = json.loads(raw_err)
            msg = ej.get("error", {}).get("message", raw_err[:160])
            status = ej.get("error", {}).get("status", str(e.code))
            return False, "", f"HTTP {e.code} ({status}): {msg[:140]}"
        except Exception:
            return False, "", f"HTTP {e.code}: {raw_err[:140]}"
    except Exception as e:
        return False, "", str(e)


def _extract_json_payload(raw_text: str) -> Tuple[str, Dict[int, str]]:
    """Extract `(context_memo, {id: translated_text})` from Gemini JSON output."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    # Attempt direct JSON parse, or locate outermost {...} / [...]
    parsed = None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        m_obj = re.search(r"\{[\s\S]*\}", cleaned)
        m_arr = re.search(r"\[[\s\S]*\]", cleaned)
        for cand in (m_obj.group(0) if m_obj else None, m_arr.group(0) if m_arr else None):
            if cand:
                try:
                    parsed = json.loads(cand)
                    break
                except Exception:
                    continue

    if parsed is None:
        try:
            from . import llm_engine
            parsed = llm_engine.repair_and_parse_json(cleaned, allow_list=True)
        except Exception:
            parsed = None

    if parsed is None:
        raise ValueError("Dữ liệu trả về không đúng chuẩn JSON")

    memo = ""
    items_list = []
    if isinstance(parsed, dict):
        memo = str(parsed.get("context_memo", "") or "").strip()
        items_list = parsed.get("items") or parsed.get("translations") or parsed.get("lines") or []
    elif isinstance(parsed, list):
        items_list = parsed

    out_map: Dict[int, str] = {}
    for it in items_list:
        if isinstance(it, dict) and "id" in it:
            try:
                idx = int(it["id"])
                val = str(it.get("dst") if "dst" in it else it.get("text", "")).strip()
                if val:
                    out_map[idx] = val
            except (ValueError, TypeError):
                continue
    return memo, out_map


# =============================================================================
# 4. HIGH-LEVEL CONTEXTUAL SCRIPT TRANSLATOR WITH MODEL CASCADE
# =============================================================================
def _build_dubbing_prompts(
    chunk_items: List[dict],
    src_lang_name: str,
    tgt_lang_name: str,
    style_code: str,
    custom_notes: str,
    rolling_memo: str,
) -> Tuple[str, str]:
    _, style_desc = TRANSLATION_STYLES.get(style_code, TRANSLATION_STYLES["auto_natural"])

    sys_prompt = (
        f"Bạn là Biên kịch & Đạo diễn Lồng tiếng AI hàng đầu, chuyên chuyển ngữ kịch bản video từ "
        f"{src_lang_name} sang {tgt_lang_name}.\n\n"
        f"🎯 YÊU CẦU VĂN PHONG CHỦ ĐẠO:\n"
        f"- {style_desc}\n"
        f"- Tuyệt đối KHÔNG dịch máy sát từng chữ (word-by-word). Hãy dịch thoát ý sang KHẨU NGỮ TỰ NHIÊN "
        f"mà người bản xứ {tgt_lang_name} thực sự nói ngoài đời hoặc trên phim.\n"
        f"- Đọc toàn bộ đoạn hội thoại và trường 'spk' (nhân vật & độ tuổi phát ngôn: 👨 Nam trẻ, 🧔 Nam trung niên, "
        f"👴 Ông lão, 👩 Nữ trẻ, 👩‍💼 Nữ trung niên, 👵 Bà lão, 🧒 Trẻ em...) để xác định chính xác vai vế lứa tuổi và "
        f"KHÓA CHẶT ĐẠI TỪ XƯNG HÔ chuẩn xác xuyên suốt 100% các câu (VD: Ông lão/Bà lão xưng 'ông/bà - cháu/con', "
        f"Trẻ em xưng 'con/cháu/em', Trung niên xưng 'ta/chú/cô/bố/mẹ' hợp ngữ cảnh), tuyệt đối không nhảy xưng hô vô lý.\n"
        f"- KHỚP ĐỘ DÀI CHỐNG DÍNH CHỮ (Cực kỳ quan trọng): Mỗi câu có trường 'dur' (giây) và 'max_w' "
        f"(số từ/âm tiết tối đa có thể đọc rõ ràng ở tốc độ bình thường). Hãy gọt giũa câu dịch cô đọng, súc tích, "
        f"TUYỆT ĐỐI KHÔNG vượt quá 'max_w' từ (ví dụ max_w=6 thì chỉ dịch 4–6 từ thật tự nhiên) để giọng đọc "
        f"thong thả, tròn vành rõ chữ 100%, không bị tua nhanh hay dính chữ.\n"
        f"- Giữ nguyên đúng số lượng câu và mã số 'id' của từng câu. Không gộp câu, không bỏ sót bất kỳ 'id' nào.\n"
    )
    if custom_notes.strip():
        sys_prompt += f"\n📌 GHI CHÚ RIÊNG CỦA NGƯỜI DÙNG (Bắt buộc tuân thủ):\n{custom_notes.strip()}\n"

    sys_prompt += (
        "\n📦 ĐỊNH DẠNG JSON ĐẦU RA BẮT BUỘC:\n"
        'Trả về duy nhất 1 JSON object hợp lệ có cấu trúc:\n'
        '{\n'
        '  "context_memo": "Tóm tắt ngắn 1-2 câu về bối cảnh & quy ước xưng hô cố định giữa các nhân vật",\n'
        '  "items": [\n'
        '    {"id": 0, "dst": "Câu dịch tự nhiên khớp thời lượng"},\n'
        '    ...\n'
        '  ]\n'
        '}'
    )

    user_parts = []
    if rolling_memo:
        user_parts.append(
            f"🔗 GHI NHỚ NGỮ CẢNH & XƯNG HÔ TỪ ĐOẠN TRƯỚC (Hãy giữ nhất quán tuyệt đối):\n{rolling_memo}\n"
        )
    user_parts.append(
        "Dịch danh sách câu thoại kịch bản sau sang JSON đúng định dạng yêu cầu:\n"
        + json.dumps(chunk_items, ensure_ascii=False)
    )
    return sys_prompt, "\n".join(user_parts)


def translate_script_with_gemini(
    segments: List[dict],
    src_lang_name: str,
    tgt_lang_name: str,
    raw_api_keys: str,
    style_code: str = "auto_natural",
    custom_notes: str = "",
    chunk_size: int = 90,
    log=print,
    progress=None,
    cancelled=None,
) -> List[str]:
    """Translate entire video script using Gemini/Gemma 10-Model Cascade + Gemini 4 Live Unlimited Fallback."""
    keys = parse_api_keys(raw_api_keys)
    if not keys:
        raise RuntimeError(
            "Chưa có khóa Gemini API cho tài khoản này! "
            "Vui lòng bấm nút '🔑 Gemini API' trên thanh công cụ để nhập khóa API."
        )

    total = len(segments)
    if total == 0:
        return []

    key_models: List[List[Tuple[str, str]]] = [
        resolve_ordered_models(k, task_profile="flagship") for k in keys
    ]
    candidates: List[Tuple[int, str, str, str]] = []
    max_tiers = max(len(m) for m in key_models)
    for t_idx in range(max_tiers):
        for k_idx, k_str in enumerate(keys):
            if t_idx < len(key_models[k_idx]):
                mid, mlbl = key_models[k_idx][t_idx]
                candidates.append((k_idx, k_str, mid, mlbl))

    style_title = TRANSLATION_STYLES.get(style_code, TRANSLATION_STYLES["auto_natural"])[0]
    log(f"Đang dịch kịch bản ngữ cảnh bằng Gemini/Gemma Omni-Cascade — Phong cách: {style_title}")

    depleted: set[Tuple[int, str]] = set()
    final_translations: List[str] = [""] * total
    rolling_memo = ""

    def _translate_single_subbatch(
        sub_items: List[dict], k_str: str, mid: str, cur_memo: str
    ) -> Tuple[bool, str, Dict[int, str], str]:
        sys_p, usr_p = _build_dubbing_prompts(
            sub_items, src_lang_name, tgt_lang_name, style_code, custom_notes, cur_memo
        )
        ok, raw_out, err = _call_gemini_generate(
            k_str, mid, sys_p, usr_p, json_mode=True, timeout=90, max_output_tokens=16384
        )
        if not ok and "maxoutputtokens" in err.lower().replace("_", "") and not mid.lower().startswith("gemma-"):
            ok, raw_out, err = _call_gemini_generate(
                k_str, mid, sys_p, usr_p, json_mode=True, timeout=90, max_output_tokens=8192
            )
        if not ok:
            return False, cur_memo, {}, err
        try:
            memo_new, out_map = _extract_json_payload(raw_out)
            if len(out_map) < max(1, int(len(sub_items) * 0.94)):
                return False, cur_memo, {}, f"Thiếu câu dịch ({len(out_map)}/{len(sub_items)})"
            return True, (memo_new or cur_memo), out_map, ""
        except Exception as pe:
            return False, cur_memo, {}, f"Lỗi cấu trúc JSON ({pe})"

    def _translate_batch_items(batch_items: List[dict]) -> Tuple[str, Dict[int, str]]:
        last_err = "Không có model khả dụng"

        for k_idx, k_str, mid, mlbl in candidates:
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy")
            if (k_idx, mid) in depleted:
                continue

            key_tag = f" (Key #{k_idx + 1})" if len(keys) > 1 else ""
            sub_sz = 26 if mid.lower().startswith("gemma-") else len(batch_items)
            combined_map: Dict[int, str] = {}
            cur_memo = rolling_memo
            all_sub_ok = True
            err_sub = ""

            for sb_i in range(0, len(batch_items), sub_sz):
                if cancelled and cancelled():
                    raise InterruptedError("Đã hủy")
                sub_slice = batch_items[sb_i : sb_i + sub_sz]
                ok_sb, cur_memo, sub_map, err_sb = _translate_single_subbatch(sub_slice, k_str, mid, cur_memo)
                if not ok_sb:
                    all_sub_ok = False
                    err_sub = err_sb
                    break
                combined_map.update(sub_map)

            if not all_sub_ok:
                last_err = f"{mlbl}: {err_sub}"
                if any(code in err_sub for code in ("429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND", "403", "400")):
                    depleted.add((k_idx, mid))
                log(f"  ⚠ {mlbl}{key_tag} bận/hết lượt ({err_sub[:85]}) ➜ Tự động chuyển xuống model kế tiếp...")
                continue

            log(f"  ✔ Dịch thành công {len(batch_items)} câu bằng model: {mlbl}{key_tag} [{mid}]")
            return cur_memo, combined_map

        # Emergency Unlimited-RPD Live WebSocket Fallback (`Gemini 4 Live` / `Gemini 3.8 Live`)!
        try:
            from . import gemini_hub
            live_map: Dict[int, str] = {}
            cur_memo = rolling_memo
            used_live_lbl = ""
            for sb_i in range(0, len(batch_items), 18):
                if cancelled and cancelled():
                    raise InterruptedError("Đã hủy")
                sub_slice = batch_items[sb_i : sb_i + 18]
                sys_p, usr_p = _build_dubbing_prompts(
                    sub_slice, src_lang_name, tgt_lang_name, style_code, custom_notes, cur_memo
                )
                ok_l, raw_l, live_lbl = gemini_hub.translate_batch_via_live_ws(keys[0], sys_p, usr_p)
                if not ok_l:
                    break
                used_live_lbl = live_lbl
                memo_l, sub_m = _extract_json_payload(raw_l)
                if memo_l:
                    cur_memo = memo_l
                live_map.update(sub_m)
            if len(live_map) >= max(1, int(len(batch_items) * 0.80)):
                log(f"  ✔ Dịch thành công {len(batch_items)} câu qua kênh Không giới hạn: {used_live_lbl}")
                return cur_memo, live_map
        except InterruptedError:
            raise
        except Exception:
            pass

        raise RuntimeError(f"Tất cả các model Gemini/Gemma đều hết lượt hoặc gặp lỗi. Chi tiết cuối: {last_err}")

    for start_i in range(0, total, chunk_size):
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy")

        end_i = min(total, start_i + chunk_size)
        batch_payload = []
        for idx in range(start_i, end_i):
            s = segments[idx]
            st_t = float(s["start"])
            en_t = float(s["end"])
            dur = round(max(0.3, en_t - st_t), 1)
            next_st = float(segments[idx + 1]["start"]) if (idx + 1 < total) else (en_t + 0.6)
            slot_sec = max(dur, min(dur + 0.45, next_st - st_t - 0.24))
            max_w = max(3, int(round(slot_sec * 3.9)))
            spk = s.get("speaker_label") or ("Nữ" if s.get("gender") == "female" else "Nam")
            batch_payload.append({
                "id": idx,
                "spk": spk,
                "dur": dur,
                "max_w": max_w,
                "src": s["text"].strip(),
            })

        memo, translated_map = _translate_batch_items(batch_payload)
        if memo:
            rolling_memo = memo

        # Check if any rare single ID was missed by the LLM and repair cleanly (LLM retry -> Google Free fallback!)
        missing_payload = [it for it in batch_payload if not (translated_map.get(it["id"]) or "").strip()]
        if missing_payload:
            try:
                _, repair_map = _translate_batch_items(missing_payload)
                translated_map.update(repair_map)
            except Exception:
                pass
            still_missing = [it for it in batch_payload if not (translated_map.get(it["id"]) or "").strip()]
            if still_missing:
                try:
                    from .config import LANGUAGES
                    from .translate import translate_google_free
                    tgt_code = "vi"
                    for lc, lobj in LANGUAGES.items():
                        if lobj.name.lower() == tgt_lang_name.lower():
                            tgt_code = lc
                            break
                    g_res = translate_google_free(
                        [it["src"] for it in still_missing],
                        src_lang="auto",
                        tgt_lang=tgt_code,
                        log=lambda _m: None,
                    )
                    for it_m, g_txt in zip(still_missing, g_res):
                        if (g_txt or "").strip():
                            translated_map[it_m["id"]] = g_txt.strip()
                except Exception:
                    pass

        for it in batch_payload:
            idx = it["id"]
            final_translations[idx] = (translated_map.get(idx) or it["src"]).strip()

        if progress:
            progress(min(1.0, end_i / total))

        # Gentle 1.0s pacing between large chunks to respect 5 RPM on top-tier models
        if end_i < total:
            time.sleep(1.0)

    return final_translations


# =============================================================================
# 5. MULTIMODAL GEMINI VISION CONTACT-SHEET OCR (FOR BURNED-IN VIDEO SUBTITLES)
# =============================================================================
def _extract_ocr_json(raw_text: str) -> Tuple[str, Dict[int, str]]:
    """Parse Gemini Vision OCR response JSON into `(detected_lang, {id: text})`."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    parsed = None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        m_obj = re.search(r"\{[\s\S]*\}", cleaned)
        m_arr = re.search(r"\[[\s\S]*\]", cleaned)
        for cand in (m_obj.group(0) if m_obj else None, m_arr.group(0) if m_arr else None):
            if cand:
                try:
                    parsed = json.loads(cand)
                    break
                except Exception:
                    continue

    if parsed is None:
        raise ValueError("Phản hồi OCR không đúng chuẩn JSON")

    det_lang = ""
    items_list = []
    if isinstance(parsed, dict):
        det_lang = str(parsed.get("detected_lang", "") or "").strip().lower()
        items_list = parsed.get("items") or parsed.get("subtitles") or parsed.get("lines") or []
    elif isinstance(parsed, list):
        items_list = parsed

    out_map: Dict[int, str] = {}
    for it in items_list:
        if isinstance(it, dict) and "id" in it:
            try:
                idx = int(it["id"])
                val = str(it.get("text") if "text" in it else it.get("src", "")).strip()
                out_map[idx] = val
            except (ValueError, TypeError):
                continue
    return det_lang, out_map


def ocr_contact_sheets_with_gemini(
    sheets: List[Tuple[bytes, List[int]]],
    raw_api_keys: str,
    src_lang_hint: str = "auto",
    log=print,
    progress=None,
    cancelled=None,
) -> Tuple[Dict[int, str], str]:
    """Read burned-in subtitle crops stitched into numbered contact-sheet JPEGs using Gemini Vision cascade.

    Args:
        sheets: list of `(jpeg_bytes, list_of_row_ids)`
    Returns:
        `(id_to_text_map, detected_iso_lang)`
    """
    keys = parse_api_keys(raw_api_keys)
    if not keys or not sheets:
        return {}, ""

    key_models: List[List[Tuple[str, str]]] = [
        resolve_ordered_models(k, task_profile="vision_ocr") for k in keys
    ]
    candidates: List[Tuple[int, str, str, str]] = []
    max_tiers = max(len(m) for m in key_models)
    for t_idx in range(max_tiers):
        for k_idx, k_str in enumerate(keys):
            if t_idx < len(key_models[k_idx]):
                mid, mlbl = key_models[k_idx][t_idx]
                candidates.append((k_idx, k_str, mid, mlbl))

    hint_line = (
        f"Ngôn ngữ phụ đề dự kiến: {src_lang_hint}."
        if src_lang_hint and src_lang_hint != "auto"
        else "Tự động nhận diện chính xác ngôn ngữ hiển thị (Trung, Nhật, Hàn, Anh, Việt, Thái, v.v.)."
    )
    sys_prompt = (
        "Bạn là hệ thống OCR đọc phụ đề video chính xác tuyệt đối.\n"
        "Ảnh đính kèm là bảng ghép nhiều hàng ảnh cắt phụ đề từ video. "
        "Bên trái mỗi hàng có nhãn số màu vàng dạng `#0`, `#1`, `#2`...\n"
        f"{hint_line}\n"
        "NHIỆM VỤ:\n"
        "- Đọc NGUYÊN VĂN 100% nội dung chữ phụ đề xuất hiện trên từng hàng (KHÔNG dịch, KHÔNG bịa thêm chữ).\n"
        "- Bỏ qua logo/watermark nhỏ không phải câu phụ đề; nếu hàng nào chỉ là hình ảnh nhiễu không có chữ rõ ràng thì trả text là chuỗi rỗng \"\".\n"
        "- Nếu 1 hàng có 2 dòng chữ phụ đề, nối gọn bằng 1 khoảng trắng (hoặc giữ liền mạch với tiếng Trung/Nhật).\n"
        "- Trả về DUY NHẤT 1 JSON hợp lệ:\n"
        '{\n'
        '  "detected_lang": "mã ISO-639-1 như zh, ja, ko, en, vi, th, fr, ru...",\n'
        '  "items": [{"id": 0, "text": "nguyên văn dòng #0"}, ...]\n'
        '}'
    )

    depleted: set[Tuple[int, str]] = set()
    all_texts: Dict[int, str] = {}
    detected_langs: List[str] = []
    total_sheets = len(sheets)

    for s_idx, (jpeg_bytes, row_ids) in enumerate(sheets):
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy")

        usr_prompt = (
            f"Hãy đọc nguyên văn phụ đề của {len(row_ids)} hàng ảnh có mã số id = {row_ids} trong ảnh đính kèm "
            f"và trả về đúng JSON."
        )
        sheet_ok = False
        last_err = ""

        for k_idx, k_str, mid, mlbl in candidates:
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy")
            if (k_idx, mid) in depleted:
                continue

            key_tag = f" (Key #{k_idx + 1})" if len(keys) > 1 else ""
            ok, raw_out, err = _call_gemini_generate(
                k_str,
                mid,
                sys_prompt,
                usr_prompt,
                json_mode=True,
                timeout=85,
                inline_images=[("image/jpeg", jpeg_bytes)],
            )
            if not ok:
                last_err = f"{mlbl}: {err}"
                if any(code in err for code in ("429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND", "403", "400")):
                    depleted.add((k_idx, mid))
                log(f"  ⚠ OCR Vision ({mlbl}{key_tag}) lỗi/hết lượt ({err[:75]}) ➜ Chuyển model kế tiếp...")
                continue

            try:
                d_lang, out_map = _extract_ocr_json(raw_out)
                if len(out_map) < max(1, int(len(row_ids) * 0.5)):
                    raise ValueError(f"Thiếu hàng OCR ({len(out_map)}/{len(row_ids)})")
                all_texts.update(out_map)
                if d_lang:
                    detected_langs.append(d_lang)
                log(f"  ✔ Đọc chữ phụ đề Vision AI nhóm {s_idx + 1}/{total_sheets} ({len(row_ids)} câu) bằng {mlbl}{key_tag}")
                sheet_ok = True
                break
            except Exception as parse_e:
                last_err = f"{mlbl}: {parse_e}"
                log(f"  ⚠ OCR Vision ({mlbl}{key_tag}) lỗi định dạng ({parse_e}) ➜ Đổi model...")
                continue

        if not sheet_ok:
            log(f"  ⚠ Không thể đọc nhóm ảnh {s_idx + 1}/{total_sheets} bằng Gemini Vision ({last_err}) — dùng kết quả RapidOCR dự phòng.")

        if progress:
            progress(min(1.0, (s_idx + 1) / total_sheets))

        if s_idx + 1 < total_sheets:
            time.sleep(0.8)

    best_lang = ""
    if detected_langs:
        # Most frequent detected language across sheets
        best_lang = max(set(detected_langs), key=detected_langs.count)
    return all_texts, best_lang


def translate_titles_batch_gemini(
    titles: List[str],
    tgt_lang_name: str,
    raw_api_keys: str,
) -> Optional[List[str]]:
    """Batch-translate 1..100 scanned channel video titles in ONE call using High-Quota models
    (`Gemini 3.5/3.1 Flash Lite` 1,000 RPD + `Gemma 4 31B/26B` 28,800 RPD) so ZERO scarce 20-RPD
    Flagship requests are ever spent on channel scanning!"""
    keys = parse_api_keys(raw_api_keys)
    if not keys or not titles:
        return None

    sys_p = (
        f"Bạn là Biên tập viên bản địa hóa tiêu đề video sang {tgt_lang_name}. "
        "Hãy dịch tự nhiên, hấp dẫn, súc tích danh sách tiêu đề video sau. "
        'Trả về DUY NHẤT JSON hợp lệ: {"items": [{"id": 0, "dst": "Tiêu đề đã dịch"}, ...]}'
    )
    out = list(titles)
    for st in range(0, len(titles), 45):
        sub = [{"id": i, "src": titles[i]} for i in range(st, min(len(titles), st + 45))]
        usr_p = json.dumps(sub, ensure_ascii=False)
        done_chunk = False
        for k in keys:
            for mid, _mlbl in resolve_ordered_models(k, task_profile="high_quota"):
                ok, raw_out, _err = _call_gemini_generate(k, mid, sys_p, usr_p, json_mode=True, timeout=30)
                if not ok:
                    continue
                try:
                    _, m_out = _extract_json_payload(raw_out)
                    if len(m_out) >= max(1, int(len(sub) * 0.75)):
                        for idx_k, val_v in m_out.items():
                            if 0 <= idx_k < len(out) and val_v:
                                out[idx_k] = val_v
                        done_chunk = True
                        break
                except Exception:
                    continue
            if done_chunk:
                break
        if not done_chunk:
            return None
    return out
