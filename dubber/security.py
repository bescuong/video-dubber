"""Windows Data Protection API (DPAPI) encryption & Zip-Slip / URL sanitization security helpers.

Protects sensitive local secrets (`token.json`, `account_gemini_keys.json`) at rest using
Windows `CryptProtectData` / `CryptUnprotectData` (`crypt32.dll`) bound to the current Windows
OS user login + machine fingerprint so stolen/copied files cannot be decrypted on any other PC
or user account.
"""
from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import json
import os
import zipfile
from pathlib import Path
from typing import Any

CRYPTPROTECT_UI_FORBIDDEN = 0x01


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _make_blob(raw: bytes) -> tuple[_DATA_BLOB, Any]:
    buf = ctypes.create_string_buffer(raw, len(raw))
    blob = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    return blob, buf


def dpapi_encrypt_bytes(plaintext: bytes, entropy: bytes = b"VideoDubberStudio-v3-DPAPI") -> str:
    """Encrypt bytes via Windows DPAPI and return base64 string."""
    if not plaintext:
        return ""
    if os.name != "nt":
        return base64.b64encode(plaintext).decode("ascii")

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_blob, _in_buf = _make_blob(plaintext)
    ent_blob, _ent_buf = _make_blob(entropy)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "VideoDubberSecret",
        ctypes.byref(ent_blob),
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise RuntimeError("DPAPI CryptProtectData failed")
    try:
        enc = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return base64.b64encode(enc).decode("ascii")
    finally:
        kernel32.LocalFree(out_blob.pbData)


def dpapi_decrypt_bytes(b64_cipher: str, entropy: bytes = b"VideoDubberStudio-v3-DPAPI") -> bytes:
    """Decrypt base64 string produced by `dpapi_encrypt_bytes`."""
    if not b64_cipher:
        return b""
    raw_enc = base64.b64decode(b64_cipher.encode("ascii"))
    if os.name != "nt":
        return raw_enc

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_blob, _in_buf = _make_blob(raw_enc)
    ent_blob, _ent_buf = _make_blob(entropy)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise RuntimeError("DPAPI CryptUnprotectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def write_encrypted_json(file_path: Path, obj: Any, entropy: bytes = b"VideoDubberStudio-v3-DPAPI"):
    """Serialize `obj` to JSON, encrypt with Windows DPAPI, and write atomically."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    b64 = dpapi_encrypt_bytes(raw, entropy=entropy)
    wrapper = json.dumps({"v": 1, "dpapi": b64}, indent=2)
    tmp = file_path.with_suffix(file_path.suffix + ".tmp")
    tmp.write_text(wrapper, encoding="utf-8")
    tmp.replace(file_path)


def read_encrypted_json(file_path: Path, default: Any = None, entropy: bytes = b"VideoDubberStudio-v3-DPAPI") -> Any:
    """Read DPAPI-encrypted JSON file (transparently migrating legacy plaintext JSON on first read!)."""
    if not file_path.is_file():
        return default
    try:
        txt = file_path.read_text(encoding="utf-8")
        outer = json.loads(txt)
        if isinstance(outer, dict) and "dpapi" in outer and outer.get("v") == 1:
            dec = dpapi_decrypt_bytes(outer["dpapi"], entropy=entropy)
            return json.loads(dec.decode("utf-8"))
        # Legacy plaintext file detected -> migrate immediately to DPAPI encrypted format!
        write_encrypted_json(file_path, outer, entropy=entropy)
        return outer
    except Exception:
        return default


def safe_extract_zip(zf: zipfile.ZipFile, dest_dir: Path):
    """Extract a ZipFile while strictly blocking Zip-Slip (`../` or absolute path traversal)."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    for member in zf.infolist():
        target_p = (dest_resolved / member.filename).resolve()
        if dest_resolved != target_p and dest_resolved not in target_p.parents:
            raise RuntimeError(f"Chặn tệp nén chứa đường dẫn không an toàn (Zip-Slip): {member.filename}")
    zf.extractall(dest_resolved)


def validate_safe_http_url(url: str) -> str:
    """Ensure `url` is a clean http(s) URL that cannot trigger CLI flag injection (`--exec`, `-o`, etc.)."""
    s = (url or "").strip()
    if not s or s.startswith("-"):
        raise ValueError("Liên kết không hợp lệ.")
    low = s.lower()
    if not (low.startswith("http://") or low.startswith("https://")):
        raise ValueError("Chỉ chấp nhận liên kết http:// hoặc https:// hợp lệ.")
    if any(ch in s for ch in ("\r", "\n", "\x00")):
        raise ValueError("Liên kết chứa ký tự điều khiển không hợp lệ.")
    return s
