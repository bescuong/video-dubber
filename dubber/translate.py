"""Translation engines: Free Google Translate (zero-key) + Offline Meta NLLB-200 (FP16 CUDA)."""
import gc
import json
import re
import time
import urllib.parse
import urllib.request
import warnings


_GOOGLE_LANG_MAP = {
    "auto": "auto",
    "vi": "vi",
    "en": "en",
    "en-GB": "en",
    "en-US": "en",
    "ko": "ko",
    "ja": "ja",
    "zh": "zh-CN",
    "zh-cn": "zh-CN",
    "zh-tw": "zh-TW",
    "th": "th",
    "id": "id",
    "fr": "fr",
    "de": "de",
    "es": "es",
    "pt": "pt",
    "it": "it",
    "ru": "ru",
    "hi": "hi",
}


def _google_lang_code(code: str) -> str:
    c = (code or "auto").strip()
    if c in _GOOGLE_LANG_MAP:
        return _GOOGLE_LANG_MAP[c]
    low = c.lower()
    if low in _GOOGLE_LANG_MAP:
        return _GOOGLE_LANG_MAP[low]
    return low.split("-")[0] or "en"


def _google_translate_raw(text: str, src: str = "auto", tgt: str = "vi", timeout: float = 15.0) -> str:
    if not (text or "").strip():
        return ""
    sl = _google_lang_code(src)
    tl = _google_lang_code(tgt)
    params = urllib.parse.urlencode({
        "client": "gtx",
        "sl": sl,
        "tl": tl,
        "dt": "t",
        "q": text,
    })
    url = f"https://translate.googleapis.com/translate_a/single?{params}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
            )
        },
    )
    last_err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            if isinstance(data, list) and data and isinstance(data[0], list):
                out = "".join(str(part[0]) for part in data[0] if isinstance(part, list) and part and part[0])
                if out.strip():
                    return out.strip()
            return text
        except Exception as e:
            last_err = e
            time.sleep(0.45 * (attempt + 1))
    raise RuntimeError(f"Google Translate không phản hồi: {last_err}")


def translate_title_vi(title: str, tgt_lang: str = "vi") -> str:
    """Fast zero-key title translation to Vietnamese for Channel Grid/List cards (returns original on failure)."""
    t = (title or "").strip()
    if not t or len(t) < 2:
        return t
    # Already clearly Vietnamese (contains distinctive Vietnamese diacritics)
    if tgt_lang == "vi" and re.search(r"[ăâđêôơưĂÂĐÊÔƠƯảãạắằẳẵặấầẩẫậẻẽẹếềểễệỉĩịỏõọốồổỗộớờởỡợủũụứừửữựỷỹỵ]", t):
        return t
    try:
        tr = _google_translate_raw(t, src="auto", tgt=tgt_lang, timeout=8.0)
        return tr.strip() or t
    except Exception:
        return t


def translate_google_free(
    texts: list[str],
    src_lang: str = "auto",
    tgt_lang: str = "vi",
    log=print,
    progress=None,
    cancelled=None,
) -> list[str]:
    """Batch-translate subtitle lines using 100% free Google Translate (zero API key, zero model download)."""
    if not texts:
        return []
    sl = _google_lang_code(src_lang)
    tl = _google_lang_code(tgt_lang)
    log(f"🌐 Đang dịch {len(texts)} câu bằng Google Dịch Miễn Phí ({sl} → {tl}, không cần API Key)...")

    results = list(texts)
    n = len(texts)
    # Pack up to ~1600 chars / 14 lines per HTTP call using a safe numeric marker
    pos = 0
    while pos < n:
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy")
        chunk_idx = []
        chunk_lines = []
        char_len = 0
        while pos < n and len(chunk_idx) < 14:
            line = (texts[pos] or "").replace("\r", " ").replace("\n", " ").strip()
            if chunk_idx and char_len + len(line) + 12 > 1600:
                break
            chunk_idx.append(pos)
            chunk_lines.append(line)
            char_len += len(line) + 12
            pos += 1

        non_empty = [(i, ln) for i, ln in zip(chunk_idx, chunk_lines) if ln]
        if not non_empty:
            if progress:
                progress(min(1.0, pos / float(n)))
            continue

        if len(non_empty) == 1:
            idx0, ln0 = non_empty[0]
            try:
                results[idx0] = _google_translate_raw(ln0, src=sl, tgt=tl)
            except Exception:
                results[idx0] = ln0
        else:
            joined = "\n".join(f"[{k}] {ln}" for k, (_, ln) in enumerate(non_empty))
            parsed_ok = False
            try:
                tr_block = _google_translate_raw(joined, src=sl, tgt=tl)
                mapped = {}
                for row in tr_block.splitlines():
                    m = re.match(r"^\s*[\[\(【]\s*(\d+)\s*[\]\)】]\s*(.*)$", row.strip())
                    if m:
                        mapped[int(m.group(1))] = m.group(2).strip()
                if len(mapped) >= max(1, int(len(non_empty) * 0.85)):
                    for k, (orig_i, orig_ln) in enumerate(non_empty):
                        results[orig_i] = mapped.get(k) or _google_translate_raw(orig_ln, src=sl, tgt=tl)
                    parsed_ok = True
            except Exception:
                parsed_ok = False
            if not parsed_ok:
                for orig_i, orig_ln in non_empty:
                    if cancelled and cancelled():
                        raise InterruptedError("Đã hủy")
                    try:
                        results[orig_i] = _google_translate_raw(orig_ln, src=sl, tgt=tl)
                    except Exception:
                        results[orig_i] = orig_ln

        if progress:
            progress(min(1.0, pos / float(n)))
        if pos < n:
            time.sleep(0.08)

    return [str(r or "").strip() for r in results]


def translate(texts, src_nllb, tgt_nllb, model_name, use_gpu=True, log=print, progress=None,
              batch_size=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from .hw_profile import apply_torch_cuda_optimizations, configure_cpu_threads, get_hw_profile

    if not texts:
        return []

    prof = get_hw_profile()
    want_cuda = bool(use_gpu and torch.cuda.is_available())
    if batch_size is None:
        batch_size = prof.nllb_batch_size if want_cuda else 6

    try:
        tok = AutoTokenizer.from_pretrained(model_name, src_lang=src_nllb, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_name, src_lang=src_nllb)
    device = "cpu"
    model = None

    def _load_nllb(dt):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                return AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dt, local_files_only=True)
            except Exception:
                return AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dt)

    if want_cuda:
        try:
            apply_torch_cuda_optimizations()
            model = _load_nllb(torch.float16)
            model.eval()
            model.to("cuda")
            device = "cuda"
        except RuntimeError:
            model = None
            torch.cuda.empty_cache()

    if model is None:
        configure_cpu_threads(prof)
        model = _load_nllb(torch.float32)
        model.eval()
        device = "cpu"

    dtype_tag = "fp16" if device == "cuda" else "fp32"
    log(f"Dịch bằng {model_name.split('/')[-1]} trên {device.upper()} ({dtype_tag}, batch={batch_size})")

    bos = tok.convert_tokens_to_ids(tgt_nllb)

    def _gen(batch, dev):
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=400).to(dev)
        max_new = int(enc["input_ids"].shape[1] * 2.4) + 18
        with torch.inference_mode():
            out = model.generate(**enc, forced_bos_token_id=bos, num_beams=2,
                                 max_new_tokens=max_new)
        return tok.batch_decode(out, skip_special_tokens=True)

    # Length-sort sentences before batching so padding=True never pads short sentences to a rare long one!
    indexed = sorted(enumerate(texts), key=lambda kv: len(kv[1]))
    results = [""] * len(texts)
    done_n = 0
    cur_bs = max(1, int(batch_size))

    pos = 0
    while pos < len(indexed):
        chunk = indexed[pos:pos + cur_bs]
        batch = [t for _, t in chunk]
        try:
            decoded = _gen(batch, device)
            for (orig_i, _), out_t in zip(chunk, decoded):
                results[orig_i] = out_t
            pos += len(chunk)
            done_n += len(chunk)
        except RuntimeError as e:
            if device == "cuda" and "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                if cur_bs > 2:
                    cur_bs = max(2, cur_bs // 2)
                    log(f"⚙ Hộp số tự động NLLB: hạ cỡ batch xuống {cur_bs} để tránh tràn VRAM...")
                    continue
                log("GPU hết bộ nhớ khi dịch, chuyển sang CPU")
                model.float().to("cpu")
                torch.cuda.empty_cache()
                device = "cpu"
                decoded = _gen(batch, device)
                for (orig_i, _), out_t in zip(chunk, decoded):
                    results[orig_i] = out_t
                pos += len(chunk)
                done_n += len(chunk)
            else:
                raise
        if progress:
            progress(min(1.0, done_n / len(texts)))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return [r.strip() for r in results]
