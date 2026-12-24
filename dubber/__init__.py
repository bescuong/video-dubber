"""Offline video dubbing toolkit."""
import os
import site
import sys

_DLL_HANDLES = []

# Suppress noisy HuggingFace symlink warning on Windows (safe to ignore)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Ensure GUI apps without console don't crash on print / sys.stdout writes
class _SafeStream:
    def write(self, s): pass
    def flush(self): pass
    def isatty(self): return False

if sys.stdout is None:
    sys.stdout = _SafeStream()
if sys.stderr is None:
    sys.stderr = _SafeStream()


class _NoopDllHandle:
    """Stand-in returned when a DLL directory cannot be registered (never crashes third-party imports)."""

    def __init__(self, path=""):
        self.path = path

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


_DLL_DIR_REGISTRY = {}
_PATH_MAX_CHARS = 12000


def _sanitize_path_env():
    """Deduplicate PATH (case-insensitive), drop missing folders and cap its length so long-running
    sessions (hundreds of jobs) can never overflow the 32,767-char Windows environment limit
    (`WinError 206: The filename or extension is too long`)."""
    if sys.platform != "win32":
        return
    try:
        parts = os.environ.get("PATH", "").split(os.pathsep)
        seen_p = set()
        clean = []
        total = 0
        for p in parts:
            p = p.strip().strip('"')
            if not p:
                continue
            key = os.path.normcase(os.path.normpath(p))
            if key in seen_p:
                continue
            seen_p.add(key)
            if not os.path.isdir(p):
                continue
            if total + len(p) + 1 > _PATH_MAX_CHARS:
                continue
            clean.append(p)
            total += len(p) + 1
        os.environ["PATH"] = os.pathsep.join(clean)
    except Exception:
        pass


def register_dll_dir(path, prepend_path=True):
    """Idempotently register a DLL folder (AddDllDirectory + PATH) exactly once per process."""
    if sys.platform != "win32" or not path:
        return None
    try:
        path = os.path.abspath(str(path))
        if not os.path.isdir(path):
            return None
        handle = os.add_dll_directory(path) if hasattr(os, "add_dll_directory") else None
        if prepend_path:
            key = os.path.normcase(os.path.normpath(path))
            cur = [os.path.normcase(os.path.normpath(x)) for x in os.environ.get("PATH", "").split(os.pathsep) if x]
            if key not in cur:
                os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
                _sanitize_path_env()
        return handle
    except Exception:
        return None


def _install_safe_add_dll_directory():
    """Wrap `os.add_dll_directory` so repeated calls for the same folder reuse ONE handle (no leaked
    AddDllDirectory entries) and failures (e.g. WinError 206 inside `shapely`/`delvewheel` patches)
    never crash an import."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    orig = getattr(os, "_vd_orig_add_dll_directory", None) or os.add_dll_directory
    if getattr(os.add_dll_directory, "_vd_safe", False):
        return
    os._vd_orig_add_dll_directory = orig

    def _safe_add_dll_directory(path):
        try:
            key = os.path.normcase(os.path.normpath(os.path.abspath(os.fspath(path))))
        except Exception:
            key = str(path)
        cached = _DLL_DIR_REGISTRY.get(key)
        if cached is not None:
            return cached
        try:
            h = orig(path)
        except OSError:
            _sanitize_path_env()
            try:
                h = orig(path)
            except OSError:
                h = _NoopDllHandle(str(path))
        _DLL_DIR_REGISTRY[key] = h
        return h

    _safe_add_dll_directory._vd_safe = True
    os.add_dll_directory = _safe_add_dll_directory


def _setup_windows_dlls():
    if sys.platform != "win32":
        return
    _install_safe_add_dll_directory()
    _sanitize_path_env()
    py_dir = os.path.dirname(sys.executable)
    exe_dir = os.path.dirname(os.path.abspath(sys.argv[0] if sys.argv else sys.executable))

    dirs = [
        py_dir,
        os.path.join(py_dir, "bin"),
        os.path.join(py_dir, "_internal"),
        os.path.join(py_dir, "_internal", "bin"),
        os.path.join(py_dir, "_internal", "torch", "lib"),
        os.path.join(py_dir, "_internal", "ctranslate2"),
        exe_dir,
        os.path.join(exe_dir, "bin"),
        os.path.join(exe_dir, "_internal", "torch", "lib"),
        os.path.join(exe_dir, "_internal", "ctranslate2"),
    ]
    if hasattr(sys, "_MEIPASS"):
        dirs.extend([
            sys._MEIPASS,
            os.path.join(sys._MEIPASS, "bin"),
            os.path.join(sys._MEIPASS, "torch", "lib"),
            os.path.join(sys._MEIPASS, "ctranslate2"),
        ])
        # Pre-register every delvewheel `*.libs` folder (Shapely.libs, numpy.libs, scipy.libs, av.libs...)
        # so their wheels' own `add_dll_directory` patches are instant no-ops.
        try:
            for nm in os.listdir(sys._MEIPASS):
                if nm.lower().endswith(".libs"):
                    dirs.append(os.path.join(sys._MEIPASS, nm))
        except Exception:
            pass

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    venv_sp = os.path.join(repo_root, ".venv", "Lib", "site-packages")
    dirs.extend([
        os.path.join(repo_root, "bin"),
        os.path.join(repo_root, ".venv", "Scripts"),
        os.path.join(venv_sp, "torch", "lib"),
        os.path.join(venv_sp, "ctranslate2"),
    ])

    if hasattr(site, "getsitepackages"):
        try:
            for sp in site.getsitepackages():
                dirs.append(os.path.join(sp, "torch", "lib"))
                dirs.append(os.path.join(sp, "ctranslate2"))
                dirs.append(os.path.join(sp, "PySide6"))
                dirs.append(os.path.join(sp, "shiboken6"))
        except Exception:
            pass

    seen = set()
    cur_path_parts = set(os.environ.get("PATH", "").split(os.pathsep))
    prepend_parts = []
    for d in dirs:
        if not d:
            continue
        nd = os.path.normcase(os.path.abspath(d))
        if nd in seen or not os.path.isdir(d):
            continue
        seen.add(nd)
        try:
            _DLL_HANDLES.append(os.add_dll_directory(d))
        except (OSError, AttributeError):
            pass
        if d not in cur_path_parts:
            prepend_parts.append(d)

    if prepend_parts:
        os.environ["PATH"] = os.pathsep.join(prepend_parts) + os.pathsep + os.environ.get("PATH", "")


def _setup_ssl_certificates():
    """Configure bundled Mozilla Root CA bundle (certifi) so urllib/OpenSSL/huggingface_hub
    never fail with CERTIFICATE_VERIFY_FAILED on fresh Windows 10/11 installations."""
    try:
        import certifi
        ca = certifi.where()
        if ca and os.path.isfile(ca):
            os.environ.setdefault("SSL_CERT_FILE", ca)
            os.environ.setdefault("REQUESTS_CA_BUNDLE", ca)
            return
    except Exception:
        pass

    for base in (
        os.path.dirname(sys.executable),
        os.path.join(os.path.dirname(sys.executable), "_internal"),
        getattr(sys, "_MEIPASS", ""),
    ):
        if base:
            cand = os.path.join(base, "certifi", "cacert.pem")
            if os.path.isfile(cand):
                os.environ.setdefault("SSL_CERT_FILE", cand)
                os.environ.setdefault("REQUESTS_CA_BUNDLE", cand)
                return


_setup_windows_dlls()
_setup_ssl_certificates()

_RUNTIME_HOOKS_READY = False


def _setup_resilient_hf_hub():
    """Harden `huggingface_hub` (`httpx2` / `httpx`) against stale keep-alive sockets and
    `RemoteProtocolError: Server disconnected without sending a response`:
      1. Disables stale keep-alive connection pooling (`max_keepalive_connections=0`) + enables TCP `retries=3`.
      2. Retries `RemoteProtocolError` / `ProtocolError` / `NetworkError` up to 4 times with backoff.
      3. Maps any final unrecoverable `ProtocolError` to `ConnectError` so `huggingface_hub` seamlessly
         falls back to local cached weights on disk instead of crashing the job!
    """
    try:
        import time as _time
        import httpx2
        from huggingface_hub.utils import _http as hf_http

        ca_file = os.environ.get("SSL_CERT_FILE") or True

        class _ResilientHFClient(httpx2.Client):
            def send(self, request, *args, **kwargs):
                max_attempts = 4
                for attempt in range(max_attempts):
                    try:
                        return super().send(request, *args, **kwargs)
                    except (httpx2.RemoteProtocolError, httpx2.ProtocolError, httpx2.NetworkError, httpx2.TimeoutException) as err:
                        if attempt < max_attempts - 1:
                            _time.sleep(0.45 * (2 ** attempt))
                            continue
                        if isinstance(err, httpx2.ProtocolError):
                            raise httpx2.ConnectError(str(err), request=request) from err
                        raise

        def _client_factory() -> httpx2.Client:
            limits = httpx2.Limits(max_connections=16, max_keepalive_connections=0, keepalive_expiry=0.0)
            transport = httpx2.HTTPTransport(verify=ca_file, http1=True, http2=False, limits=limits, retries=3)
            return _ResilientHFClient(
                event_hooks={"request": [hf_http.hf_request_event_hook]},
                follow_redirects=True,
                headers={"Connection": "close"},
                timeout=httpx2.Timeout(connect=20.0, read=90.0, write=30.0, pool=20.0),
                limits=limits,
                transport=transport,
            )

        hf_http.set_client_factory(_client_factory)
    except Exception:
        pass


def ensure_runtime_hooks():
    """Lazily activate cached DirectML runtime & resilient HuggingFace HTTP client off the UI startup path."""
    global _RUNTIME_HOOKS_READY
    if _RUNTIME_HOOKS_READY:
        return
    _RUNTIME_HOOKS_READY = True
    try:
        from .gpu_accel import activate_cached_directml_ort
        activate_cached_directml_ort()
    except Exception:
        pass
    _setup_resilient_hf_hub()
