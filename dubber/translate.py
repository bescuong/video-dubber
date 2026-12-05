"""Offline machine translation with Meta NLLB-200 (FP16 Tensor Core accelerated on CUDA)."""
import gc
import warnings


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
