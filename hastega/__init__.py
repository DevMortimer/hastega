"""Parquet text to packed Arrow sequences: native Parquet decode, byte-level BPE and best-fit packing."""

from __future__ import annotations

import ctypes
import os
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import _native as n
from ._native import UnsupportedError

__all__ = ["Tokenizer", "UnsupportedError", "bake", "encode", "pack", "read_parquet", "write_shards"]
__version__ = "0.1.0"


class Tokenizer:
    """A supported BPE ``tokenizer.json`` parsed natively; raises UnsupportedError for anything else."""

    def __init__(self, handle: int, lib: ctypes.CDLL) -> None:
        self._handle = handle
        self._lib = lib

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], threads: int | None = None) -> Tokenizer:
        lib = n.load()
        handle = lib.hastega_bpe_load_auto(os.fsencode(path), n.thread_count(threads))
        if not handle:
            raise UnsupportedError(f"{path}: not a supported BPE tokenizer.json the engine can reproduce exactly")
        return cls(handle, lib)

    def __del__(self) -> None:
        handle = getattr(self, "_handle", 0)
        if handle:
            self._lib.hastega_bpe_free(handle)
            self._handle = 0

    @property
    def vocab_size(self) -> int:
        return int(self._lib.hastega_bpe_vocab_size(self._handle))

    @property
    def content_hash(self) -> str:
        return f"{int(self._lib.hastega_bpe_content_hash(self._handle)):016x}"

    def token_to_id(self, token: str) -> int | None:
        raw = token.encode("utf-8")
        tid = self._lib.hastega_bpe_token_to_id(self._handle, raw, len(raw))
        return int(tid) if tid >= 0 else None


def read_parquet(
    path: str | os.PathLike[str], columns: list[str] | None = None, threads: int | None = None
) -> pa.Table:
    """Read string columns with the native decoder, or with pyarrow when the file is outside its scope.

    The native decoder takes one row group of Snappy or uncompressed string columns.
    """
    lib = n.load()
    try:
        pf = pq.ParquetFile(path)
        meta = pf.metadata
        if meta.num_row_groups != 1 or meta.num_rows == 0:
            raise UnsupportedError("needs exactly one non-empty row group")
        rg = meta.row_group(0)
        arrow_schema = pf.schema_arrow
        wanted = [i for i in range(rg.num_columns) if columns is None or pf.schema.column(i).name in columns]
        if columns is not None and len(wanted) != len(columns):
            raise UnsupportedError("a requested column is not a top-level column")
        codecs = {}
        for ci in wanted:
            sc = pf.schema.column(ci)
            if not pa.types.is_string(arrow_schema.field(ci).type):
                raise UnsupportedError("only string columns")
            if sc.max_repetition_level != 0 or sc.max_definition_level not in (0, 1):
                raise UnsupportedError("only flat columns")
            codecs[ci] = {"SNAPPY": 1, "UNCOMPRESSED": 0}.get(rg.column(ci).compression)
            if codecs[ci] is None:
                raise UnsupportedError(f"unsupported codec {rg.column(ci).compression}")
    except (UnsupportedError, OSError, pa.ArrowException):
        return pq.read_table(path, columns=columns)

    workers = n.thread_count(threads)
    cols: list[pa.ChunkedArray] = []
    for ci in wanted:
        col = rg.column(ci)
        sc = pf.schema.column(ci)
        start = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
        res = n.ParquetChunkedResult()
        rc = lib.hastega_parquet_decode_string_chunks(
            os.fsencode(path), start, col.total_compressed_size, codecs[ci], sc.max_definition_level, rg.num_rows, workers, ctypes.byref(res)
        )
        if rc != 0:
            return pq.read_table(path, columns=columns)
        owner = n.BufOwner(
            lib,
            [res.off_pool or 0, res.val_pool or 0, ctypes.cast(res.chunks, ctypes.c_void_p).value or 0],
            [(res.data_pool or 0, res.data_pool_bytes, res.data_pool_mmap)],
        )
        arrays = []
        for k in range(res.num_chunks):
            ch = res.chunks[k]
            offsets = pa.foreign_buffer(res.off_pool + ch.off_index * 4, (ch.num_rows + 1) * 4, base=owner)
            data = pa.foreign_buffer(res.data_pool + ch.data_off, ch.data_len, base=owner)
            validity = pa.foreign_buffer(res.val_pool + ch.val_off, (ch.num_rows + 7) // 8, base=owner) if ch.null_count else None
            arrays.append(pa.Array.from_buffers(pa.string(), ch.num_rows, [validity, offsets, data], null_count=ch.null_count))
        cols.append(pa.chunked_array(arrays, type=pa.string()))
    return pa.table(cols, names=[pf.schema.column(ci).name for ci in wanted])


def encode(
    texts: pa.Array | pa.ChunkedArray,
    tokenizer: Tokenizer,
    *,
    eos_id: int | None = None,
    max_length: int | None = None,
    threads: int | None = None,
) -> pa.ChunkedArray:
    """Tokenize a string column into ``list<int32>``, appending ``eos_id`` and cutting rows at ``max_length``."""
    if isinstance(texts, pa.Array):
        texts = pa.chunked_array([texts])
    if not (pa.types.is_string(texts.type) or pa.types.is_large_string(texts.type)):
        raise UnsupportedError(f"expected a string column, got {texts.type}")
    lib = tokenizer._lib
    chunks = list(texts.chunks)
    descs = (n.InputChunkDesc * max(1, len(chunks)))()
    for i, arr in enumerate(chunks):
        bufs = arr.buffers()
        descs[i] = n.InputChunkDesc(
            bufs[1].address if bufs[1] is not None else 0,
            bufs[2].address if bufs[2] is not None else 0,
            bufs[0].address if (arr.null_count > 0 and bufs[0] is not None) else 0,
            arr.offset,
            len(arr),
            int(pa.types.is_large_string(arr.type)),
            0,
        )
    res = n.BpeChunkedResult()
    rc = lib.hastega_bpe_encode_arrow_chunked(
        tokenizer._handle, descs, len(chunks), -1 if eos_id is None else eos_id, int(eos_id is not None),
        -1 if max_length is None else max_length, n.thread_count(threads), ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"native encode failed with status {rc}")
    owner = n.BufOwner(
        lib,
        [res.off_pool or 0, ctypes.cast(res.chunks, ctypes.c_void_p).value or 0, ctypes.cast(res.slabs, ctypes.c_void_p).value or 0, res.nfc_rows_ptr or 0],
        [(res.slabs[s].ptr, res.slabs[s].bytes, res.slabs[s].is_mmap) for s in range(res.num_slabs)],
    )
    if res.nfc_count > 0:
        # Each window is (row, from, to) in bytes around a character NFC could change; only those spans need the exact check.
        windows = np.ctypeslib.as_array(ctypes.cast(res.nfc_rows_ptr, ctypes.POINTER(ctypes.c_int64)), shape=(res.nfc_count, 3))
        row, raw = -1, b""
        for r, a, b in windows.tolist():
            if r != row:
                row, raw = r, texts[r].as_buffer().to_pybytes()
            try:
                nfc = unicodedata.is_normalized("NFC", raw[a:b].decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise UnsupportedError("the tokenizer normalizes to NFC and the input is not valid UTF-8") from exc
            if not nfc:
                raise UnsupportedError("the tokenizer normalizes to NFC and the input is not NFC")
    out = []
    for k in range(res.num_chunks):
        ch = res.chunks[k]
        if ch.num_rows == 0:
            continue
        offsets = pa.Array.from_buffers(pa.int32(), ch.num_rows + 1, [None, pa.foreign_buffer(ch.offsets_ptr, (ch.num_rows + 1) * 4, base=owner)])
        values = pa.Array.from_buffers(
            pa.int32(), ch.num_tokens, [None, pa.foreign_buffer(ch.values_ptr, ch.num_tokens * 4, base=owner) if ch.num_tokens else pa.allocate_buffer(0)]
        )
        out.append(pa.ListArray.from_arrays(offsets, values))
    return pa.chunked_array(out, type=pa.list_(pa.int32()))


def pack(
    ids: pa.ChunkedArray,
    seq_length: int,
    *,
    split_overflow: bool = False,
    batch_rows: int = 1000,
    threads: int | None = None,
) -> pa.Table:
    """Best-fit-decreasing pack of ``list<int32>`` rows into sequences of at most ``seq_length`` tokens.

    Returns ``input_ids`` and ``seq_lengths`` (the length of each document inside a sequence). Rows longer
    than ``seq_length`` are cut, or split across sequences when ``split_overflow`` is set.
    """
    lib = n.load()
    if not (pa.types.is_list(ids.type) or pa.types.is_large_list(ids.type)) or not pa.types.is_int32(ids.type.value_type):
        raise UnsupportedError(f"expected list<int32>, got {ids.type}")
    chunks = list(ids.chunks)
    if ids.null_count or any(arr.values.null_count for arr in chunks):
        raise UnsupportedError("null rows or tokens cannot be packed")
    descs = (n.ListChunkDesc * max(1, len(chunks)))()
    for i, arr in enumerate(chunks):
        values = arr.values
        value_buf = values.buffers()[1]
        descs[i] = n.ListChunkDesc(
            arr.buffers()[1].address,
            (value_buf.address + values.offset * 4) if value_buf is not None else 0,
            arr.offset,
            len(arr),
            int(pa.types.is_large_list(arr.type)),
            0,
        )
    res = n.BfdPackResult()
    rc = lib.hastega_bfd_pack_arrow_chunked(
        descs, len(chunks), seq_length, int(split_overflow), batch_rows, n.thread_count(threads), ctypes.byref(res)
    )
    if rc != 0:
        raise RuntimeError(f"native pack failed with status {rc}")
    owner = n.BufOwner(
        lib,
        [res.ids_offsets_ptr or 0, res.sl_offsets_ptr or 0, res.sl_values_ptr or 0],
        [(res.ids_values_ptr or 0, res.ids_values_bytes, res.ids_values_mmap)],
    )

    def list_array(off_ptr: int, val_ptr: int, n_values: int, large: bool) -> pa.Array:
        t, w = (pa.int64(), 8) if large else (pa.int32(), 4)
        offsets = pa.Array.from_buffers(t, res.num_bins + 1, [None, pa.foreign_buffer(off_ptr, (res.num_bins + 1) * w, base=owner)])
        values = pa.Array.from_buffers(pa.int32(), n_values, [None, pa.foreign_buffer(val_ptr, n_values * 4, base=owner)])
        return (pa.LargeListArray if large else pa.ListArray).from_arrays(offsets, values)

    return pa.Table.from_arrays(
        [
            list_array(res.ids_offsets_ptr, res.ids_values_ptr, res.total_tokens, bool(res.large_offsets)),
            list_array(res.sl_offsets_ptr, res.sl_values_ptr, res.total_docs, False),
        ],
        names=["input_ids", "seq_lengths"],
    )


WRITE_SHARD_BYTES = 64 << 20


def write_shards(table: pa.Table, directory: str | os.PathLike[str], shards: int) -> list[str]:
    """Write ``table`` as ``shards`` Arrow IPC streams of consecutive rows, one thread each, and return their file names in row order.

    One writer is bound by a single core copying into the page cache, so independent streams scale with the cores.
    """
    shards = max(1, min(shards, table.num_rows))
    names = [f"data-{i:05d}-of-{shards:05d}.arrow" for i in range(shards)]
    os.makedirs(directory, exist_ok=True)

    def write(i: int) -> None:
        first, last = table.num_rows * i // shards, table.num_rows * (i + 1) // shards
        with pa.OSFile(os.path.join(directory, names[i]), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table.slice(first, last - first), max_chunksize=1024)

    with ThreadPoolExecutor(shards) as pool:
        list(pool.map(write, range(shards)))
    return names


def bake(
    parquet: str | os.PathLike[str],
    tokenizer_json: str | os.PathLike[str],
    out: str | os.PathLike[str],
    *,
    seq_length: int,
    column: str = "text",
    eos_token: str | None = None,
    max_length: int | None = None,
    split_overflow: bool = False,
    threads: int | None = None,
    shards: int = 1,
) -> dict:
    """Parquet text column to a packed Arrow IPC stream at ``out``; returns row, token and timing counts.

    With ``shards`` above 1, ``out`` is a directory that receives that many streams written in parallel (see ``write_shards``).
    """
    t0 = time.perf_counter()
    # Loading the tokenizer is mostly one core of parsing; it hides behind the parallel Parquet decode.
    with ThreadPoolExecutor(1) as loader:
        loading = loader.submit(Tokenizer.from_file, tokenizer_json, threads)
        table = read_parquet(parquet, columns=[column], threads=max(1, n.thread_count(threads) - 1))
        tokenizer = loading.result()
    eos_id = None
    if eos_token is not None:
        eos_id = tokenizer.token_to_id(eos_token)
        if eos_id is None:
            raise ValueError(f"{eos_token!r} is not in the tokenizer vocabulary")
    t1 = time.perf_counter()
    ids = encode(table.column(column), tokenizer, eos_id=eos_id, max_length=max_length, threads=threads)
    t2 = time.perf_counter()
    packed = pack(ids, seq_length, split_overflow=split_overflow, threads=threads)
    t3 = time.perf_counter()
    if shards > 1:
        write_shards(packed, out, shards)
    else:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with pa.OSFile(os.fspath(out), "wb") as sink, pa.ipc.new_stream(sink, packed.schema) as writer:
            writer.write_table(packed, max_chunksize=1024)
    t4 = time.perf_counter()
    tokens = sum(len(chunk.values) for chunk in ids.chunks)
    return {
        "rows": table.num_rows,
        "tokens": tokens,
        "sequences": packed.num_rows,
        "load_s": round(t1 - t0, 4),
        "encode_s": round(t2 - t1, 4),
        "pack_s": round(t3 - t2, 4),
        "write_s": round(t4 - t3, 4),
        "encode_tokens_per_s": round(tokens / max(t2 - t1, 1e-9)),
    }
