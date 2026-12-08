"""ctypes binding for the C++ engine: struct layouts, one-time compile and load, buffer ownership."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import os
import platform
import shutil
import struct
import subprocess
import tempfile
import threading
import zlib
from pathlib import Path

import numpy as np

from ._unicode import TABLE_B64

PACKAGE_DIR = Path(__file__).parent
SOURCE = PACKAGE_DIR / "hastega.cpp"
# Wheels bundle one prebuilt library per platform; this table is the only place that names them.
BUNDLED = {("Linux", "x86_64"): "hastega_linux_x86_64.so", ("Darwin", "arm64"): "hastega_darwin_arm64.dylib"}


class UnsupportedError(ValueError):
    """The input is valid but outside what the native engine handles; the caller may fall back."""


class ParquetChunkDesc(ctypes.Structure):
    _fields_ = [
        ("data_off", ctypes.c_uint64),
        ("data_len", ctypes.c_uint64),
        ("off_index", ctypes.c_uint64),
        ("val_off", ctypes.c_uint64),
        ("num_rows", ctypes.c_int32),
        ("null_count", ctypes.c_int32),
    ]


class ParquetChunkedResult(ctypes.Structure):
    _fields_ = [
        ("data_pool", ctypes.c_void_p),
        ("data_pool_bytes", ctypes.c_uint64),
        ("data_pool_mmap", ctypes.c_int32),
        ("num_chunks", ctypes.c_int32),
        ("off_pool", ctypes.c_void_p),
        ("val_pool", ctypes.c_void_p),
        ("chunks", ctypes.POINTER(ParquetChunkDesc)),
        ("num_rows", ctypes.c_int64),
        ("status", ctypes.c_int32),
    ]


class InputChunkDesc(ctypes.Structure):
    _fields_ = [
        ("offsets_ptr", ctypes.c_void_p),
        ("data_ptr", ctypes.c_void_p),
        ("validity_ptr", ctypes.c_void_p),
        ("array_offset", ctypes.c_int64),
        ("num_rows", ctypes.c_int64),
        ("is_large", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class OutputListChunkDesc(ctypes.Structure):
    _fields_ = [
        ("offsets_ptr", ctypes.c_void_p),
        ("values_ptr", ctypes.c_void_p),
        ("num_rows", ctypes.c_int64),
        ("num_tokens", ctypes.c_int64),
    ]


class SlabDesc(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_void_p),
        ("bytes", ctypes.c_uint64),
        ("is_mmap", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class BpeChunkedResult(ctypes.Structure):
    _fields_ = [
        ("chunks", ctypes.POINTER(OutputListChunkDesc)),
        ("slabs", ctypes.POINTER(SlabDesc)),
        ("off_pool", ctypes.c_void_p),
        ("nfc_rows_ptr", ctypes.c_void_p),
        ("num_chunks", ctypes.c_int32),
        ("num_slabs", ctypes.c_int32),
        ("total_rows", ctypes.c_int64),
        ("total_tokens", ctypes.c_int64),
        ("nfc_count", ctypes.c_int64),
        ("status", ctypes.c_int32),
    ]


class ListChunkDesc(ctypes.Structure):
    _fields_ = [
        ("offsets_ptr", ctypes.c_void_p),
        ("values_ptr", ctypes.c_void_p),
        ("array_offset", ctypes.c_int64),
        ("num_rows", ctypes.c_int64),
        ("is_large", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class BfdPackResult(ctypes.Structure):
    _fields_ = [
        ("ids_offsets_ptr", ctypes.c_void_p),
        ("ids_values_ptr", ctypes.c_void_p),
        ("ids_values_bytes", ctypes.c_uint64),
        ("ids_values_mmap", ctypes.c_int32),
        ("large_offsets", ctypes.c_int32),
        ("sl_offsets_ptr", ctypes.c_void_p),
        ("sl_values_ptr", ctypes.c_void_p),
        ("num_bins", ctypes.c_int64),
        ("total_tokens", ctypes.c_int64),
        ("total_docs", ctypes.c_int64),
        ("status", ctypes.c_int32),
    ]


class BufOwner:
    """Frees C-allocated buffers once the last Arrow buffer viewing them is gone."""

    def __init__(self, lib: ctypes.CDLL, bufs: list[int], huges: list[tuple[int, int, int]]) -> None:
        self._lib = lib
        self._bufs = bufs
        self._huges = huges

    def __del__(self) -> None:
        for ptr, nbytes, is_mmap in self._huges:
            if ptr:
                self._lib.hastega_free_huge(ptr, nbytes, is_mmap)
        for ptr in self._bufs:
            if ptr:
                self._lib.hastega_free_buf(ptr)


_CGROUP_ROOT = Path("/sys/fs/cgroup")
_PROC_SELF_CGROUP = Path("/proc/self/cgroup")


def _read_cgroup_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _v2_cpu_max_limit(directory: Path) -> int | None:
    raw = _read_cgroup_text(directory / "cpu.max")
    if not raw:
        return None
    parts = raw.split()
    if len(parts) < 2 or parts[0] == "max":
        return None
    try:
        quota, period = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    return max(1, quota // period) if quota > 0 and period > 0 else None


def _v1_cfs_limit(directory: Path) -> int | None:
    q_raw = _read_cgroup_text(directory / "cpu.cfs_quota_us")
    p_raw = _read_cgroup_text(directory / "cpu.cfs_period_us")
    if not q_raw or not p_raw:
        return None
    try:
        quota, period = int(q_raw), int(p_raw)
    except ValueError:
        return None
    return max(1, quota // period) if quota > 0 and period > 0 else None


def _ancestors(root: Path, rel: str) -> list[Path]:
    parts = [p for p in rel.split("/") if p]
    return [root.joinpath(*parts[:depth]) for depth in range(len(parts), 0, -1)]


def cgroup_cpu_limit() -> int | None:
    """Tightest finite Linux cgroup v2 cpu.max or v1 CFS quota in whole CPUs, or None if unlimited."""
    limits: list[int] = []
    for val in (
        _v2_cpu_max_limit(_CGROUP_ROOT),
        _v1_cfs_limit(_CGROUP_ROOT / "cpu"),
        _v1_cfs_limit(_CGROUP_ROOT / "cpu,cpuacct"),
    ):
        if val is not None:
            limits.append(val)
    proc_cg = _read_cgroup_text(_PROC_SELF_CGROUP)
    if proc_cg:
        for line in proc_cg.splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            _, controllers, rel = parts
            if not controllers:
                for d in _ancestors(_CGROUP_ROOT, rel):
                    val = _v2_cpu_max_limit(d)
                    if val is not None:
                        limits.append(val)
            elif "cpu" in controllers.split(","):
                for base in (_CGROUP_ROOT / "cpu", _CGROUP_ROOT / "cpu,cpuacct"):
                    for d in _ancestors(base, rel):
                        val = _v1_cfs_limit(d)
                        if val is not None:
                            limits.append(val)
    return min(limits) if limits else None


def _env_thread_override() -> int | None:
    raw = os.environ.get("HASTEGA_THREADS", "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return min(val, 256) if val > 0 else None


def available_cpus() -> int:
    """CPUs this process may use: sched_getaffinity intersected with Linux cgroup CPU quotas."""
    try:
        avail = max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        avail = os.cpu_count() or 1
    quota = cgroup_cpu_limit()
    return min(avail, quota) if quota is not None else avail


def thread_count(requested: int | None) -> int:
    """Clamp a thread request to HASTEGA_THREADS or the affinity/cgroup CPU budget."""
    env_t = _env_thread_override()
    if env_t is not None:
        return max(1, min(requested, env_t)) if requested is not None else env_t
    return max(1, min(requested or 64, available_cpus()))


def _cache_dir() -> Path:
    base = Path(os.environ.get("HASTEGA_CACHE") or Path.home() / ".cache" / "hastega")
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError:
        base = Path(tempfile.gettempdir()) / "hastega"
        base.mkdir(parents=True, exist_ok=True)
    return base


def _configure(lib: ctypes.CDLL) -> None:
    c = ctypes
    lib.hastega_free_buf.argtypes = [c.c_void_p]
    lib.hastega_free_huge.argtypes = [c.c_void_p, c.c_uint64, c.c_int]
    lib.hastega_init_unicode_table.argtypes = [c.c_void_p, c.c_void_p, c.c_int32]
    lib.hastega_init_unicode_table.restype = c.c_int
    lib.hastega_parquet_decode_string_chunks.argtypes = [
        c.c_char_p, c.c_int64, c.c_int64, c.c_int32, c.c_int32, c.c_int64, c.c_int32, c.POINTER(ParquetChunkedResult),
    ]
    lib.hastega_parquet_decode_string_chunks.restype = c.c_int
    lib.hastega_bpe_load_auto.argtypes = [c.c_char_p, c.c_int32]
    lib.hastega_bpe_load_auto.restype = c.c_void_p
    lib.hastega_bpe_free.argtypes = [c.c_void_p]
    lib.hastega_bpe_vocab_size.argtypes = [c.c_void_p]
    lib.hastega_bpe_vocab_size.restype = c.c_uint32
    lib.hastega_bpe_content_hash.argtypes = [c.c_void_p]
    lib.hastega_bpe_content_hash.restype = c.c_uint64
    lib.hastega_bpe_token_to_id.argtypes = [c.c_void_p, c.c_char_p, c.c_int32]
    lib.hastega_bpe_token_to_id.restype = c.c_int32
    lib.hastega_bpe_encode_arrow_chunked.argtypes = [
        c.c_void_p, c.POINTER(InputChunkDesc), c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.POINTER(BpeChunkedResult),
    ]
    lib.hastega_bpe_encode_arrow_chunked.restype = c.c_int
    lib.hastega_bfd_pack_arrow_chunked.argtypes = [
        c.POINTER(ListChunkDesc), c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.POINTER(BfdPackResult),
    ]
    lib.hastega_bfd_pack_arrow_chunked.restype = c.c_int


_lock = threading.Lock()
_lib: ctypes.CDLL | None = None
_keepalive: tuple[np.ndarray, np.ndarray] | None = None


def _compile(cxx: str, out: Path) -> None:
    tmp = out.with_name(f"{out.stem}.{os.getpid()}.tmp{out.suffix}")
    cmd = [cxx, "-O3", "-march=native", "-std=c++17", "-pthread", "-shared", "-fPIC", str(SOURCE), "-o", str(tmp)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=300)
        os.replace(tmp, out)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"compiling hastega.cpp failed:\n{exc.stderr.decode(errors='replace')}") from exc
    finally:
        tmp.unlink(missing_ok=True)


def _cpu_has_avx2() -> bool:
    """The bundled x86_64 library is built with AVX2, FMA and BMI2; an older CPU would die on an illegal instruction."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return {"avx2", "fma", "bmi2"} <= set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return False


def bundled_library() -> Path | None:
    """The prebuilt library shipped in a wheel for this platform, or None to compile from source."""
    if os.environ.get("HASTEGA_FORCE_JIT") == "1":
        return None
    system, machine = platform.system(), platform.machine()
    name = BUNDLED.get((system, machine))
    path = PACKAGE_DIR / name if name else None
    if path is None or not path.is_file():
        return None
    if machine == "x86_64" and not _cpu_has_avx2():
        return None
    return path


def _compiled_library() -> Path:
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not cxx:
        raise RuntimeError("no C++ compiler found; install g++ or clang++, or set CXX")
    key = hashlib.sha256(SOURCE.read_bytes() + platform.machine().encode() + cxx.encode()).hexdigest()[:16]
    so_path = _cache_dir() / f"hastega_{key}.so"
    if not so_path.is_file():
        _compile(cxx, so_path)
    return so_path


def load() -> ctypes.CDLL:
    """Load the bundled library, else compile the engine once (cached by source, machine and compiler)."""
    global _lib, _keepalive
    with _lock:
        if _lib is not None:
            return _lib
        if platform.system() not in ("Linux", "Darwin"):
            raise UnsupportedError(f"hastega supports Linux and macOS, not {platform.system()}")
        lib = ctypes.CDLL(str(bundled_library() or _compiled_library()))
        _configure(lib)
        raw = zlib.decompress(base64.b64decode(TABLE_B64))
        n_s1, n_s2 = struct.unpack_from("<II", raw, 0)
        s1_end = 8 + n_s1 * 2
        s1 = np.frombuffer(raw[8:s1_end], dtype=np.uint16).copy()
        s2 = np.frombuffer(raw[s1_end:], dtype=np.uint8).copy()
        if lib.hastega_init_unicode_table(s1.ctypes.data, s2.ctypes.data, n_s2) != 0:
            raise RuntimeError("the engine rejected its Unicode table")
        _keepalive = (s1, s2)
        _lib = lib
        return lib
