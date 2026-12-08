import json
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Regex, Tokenizer as HFTokenizer, decoders, models, normalizers, pre_tokenizers, trainers

import hastega
from hastega import _native
from hastega.cli import main

QWEN_REGEX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
EOS = "<|endoftext|>"
TEXTS = [
    "You can just do things.",
    "def add(a, b):\n    return a + b\n\n\nprint(add(1, 2))",
    "Café crème, naïve façade, über 12345 and 6789.",
    "emoji \U0001f600 \U0001f680 and CJK 日本語のテキスト",
    "   leading spaces,   multiple   gaps\t\ttabs\r\nwindows newline",
    "It's the dog's bone; we're sure they'll say you've won.",
    "x",
    "word " * 300,
]


@pytest.fixture(scope="session")
def tokenizer_path(tmp_path_factory):
    tok = HFTokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600, special_tokens=[EOS], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    tok.train_from_iterator(TEXTS * 20, trainer)
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    tok.save(str(path))
    return path


def test_encode_matches_huggingface_tokenizers(tokenizer_path):
    ours = hastega.Tokenizer.from_file(tokenizer_path)
    ref = HFTokenizer.from_file(str(tokenizer_path))
    eos_id = ours.token_to_id(EOS)
    got = hastega.encode(pa.array(TEXTS), ours, eos_id=eos_id).combine_chunks().to_pylist()
    want = [e.ids + [eos_id] for e in ref.encode_batch(TEXTS, add_special_tokens=False)]
    assert got == want
    assert ours.vocab_size == ref.get_vocab_size()


def test_max_length_cuts_each_row(tokenizer_path):
    ours = hastega.Tokenizer.from_file(tokenizer_path)
    rows = hastega.encode(pa.array(TEXTS), ours, max_length=4).combine_chunks().to_pylist()
    assert max(len(r) for r in rows) == 4


def test_encode_drops_null_and_empty_rows(tokenizer_path):
    ours = hastega.Tokenizer.from_file(tokenizer_path)
    assert hastega.encode(pa.array([], pa.string()), ours).num_chunks == 0
    rows = hastega.encode(pa.array(["a b", None, "", "c"]), ours).combine_chunks().to_pylist()
    assert len(rows) == 2


def test_pack_is_best_fit_decreasing():
    docs = pa.chunked_array([pa.array([[1] * 5, [2] * 3, [3] * 2, [4] * 4], pa.list_(pa.int32()))])
    packed = hastega.pack(docs, 8)
    assert sorted(map(sorted, packed.column("seq_lengths").to_pylist())) == [[2, 4], [3, 5]]
    assert sorted(len(r) for r in packed.column("input_ids").to_pylist()) == [6, 8]


def test_pack_keeps_every_token_and_respects_the_limit(tokenizer_path):
    ours = hastega.Tokenizer.from_file(tokenizer_path)
    ids = hastega.encode(pa.array(TEXTS * 40), ours, eos_id=ours.token_to_id(EOS))
    packed = hastega.pack(ids, 64, split_overflow=True)
    rows = packed.column("input_ids").to_pylist()
    assert all(len(r) <= 64 for r in rows)
    assert sum(map(len, rows)) == sum(len(c.values) for c in ids.chunks)
    assert all(sum(s) == len(r) for r, s in zip(rows, packed.column("seq_lengths").to_pylist(), strict=True))


def test_native_parquet_read_matches_pyarrow(tmp_path, monkeypatch):
    path = tmp_path / "t.parquet"
    rows = TEXTS + [None] * 3
    table = pa.table({"text": rows, "other": [("é", "b")[i % 2] for i in range(len(rows))]})
    monkeypatch.setattr(hastega.pq, "read_table", lambda *a, **k: pytest.fail("native decoder was not used"))
    pq.write_table(table, path, compression="snappy", row_group_size=len(table))
    assert hastega.read_parquet(path).equals(table)
    assert hastega.read_parquet(path, columns=["text"]).equals(table.select(["text"]))


def test_read_parquet_falls_back_for_other_shapes(tmp_path):
    path = tmp_path / "gzip.parquet"
    table = pa.table({"text": ["a", "b"], "n": [1, 2]})
    pq.write_table(table, path, compression="gzip")
    assert hastega.read_parquet(path).equals(table)


def test_encode_metaspace_byte_fallback_matches_huggingface(tmp_path):
    byte_tokens = [f"<0x{b:02X}>" for b in range(256)]
    tok = HFTokenizer(models.BPE(unk_token="<unk>", byte_fallback=True, fuse_unk=True))
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    tok.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<pad>", "<eos>", "<bos>", "<unk>"],
        initial_alphabet=["▁", "\n", "\t", "a", "b", "c", "e", "o", "r", "t"],
        show_progress=False,
    )
    tok.train_from_iterator(TEXTS[:3] * 10, trainer)
    raw = json.loads(tok.to_str())
    vocab = raw["model"]["vocab"]
    for bt in byte_tokens:
        if bt not in vocab:
            vocab[bt] = len(vocab)
    path = tmp_path / "gemma_like_tokenizer.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    ours = hastega.Tokenizer.from_file(path)
    ref = HFTokenizer.from_file(str(path))
    eos_id = ours.token_to_id("<eos>")
    probes = TEXTS + [
        "hello <eos> world",
        "hello▁ world▁test",
        "<div> </div> > </foo>",
        "a\x00b\x07c\r\nd",
        "   " + " " * 70 + "end\n\n\n\n",
        "\U0001f525\U0001f389 unseen \u2603 \u0905\u092d\u093f",
        "alpha,beta;gamma.(delta)[x]{y}<z> a1b22c333 t-r,o.r;e",
        "caf\u00e9,na\u00efve;\u03b1,\u03b2.\u65e5\u672c,\u8a9e a,\u00e9,b",
        "a,b;" * 4000,
    ]
    got = hastega.encode(pa.array(probes), ours, eos_id=eos_id).combine_chunks().to_pylist()
    want = [e.ids + [eos_id] for e in ref.encode_batch(probes, add_special_tokens=False)]
    assert got == want
    assert ours.vocab_size == ref.get_vocab_size()


def test_unsupported_tokenizer_is_refused(tmp_path):
    tok = HFTokenizer(models.BPE())
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous")
    tok.train_from_iterator(TEXTS, trainers.BpeTrainer(vocab_size=300, show_progress=False))
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    with pytest.raises(hastega.UnsupportedError):
        hastega.Tokenizer.from_file(path)


def test_text_that_is_not_nfc_is_refused(tokenizer_path):
    ours = hastega.Tokenizer.from_file(tokenizer_path)
    with pytest.raises(hastega.UnsupportedError):
        hastega.encode(pa.array(["café"]), ours)


def test_cli_bake_writes_a_packed_stream(tokenizer_path, tmp_path, capsys):
    src, out = tmp_path / "in.parquet", tmp_path / "out" / "packed.arrow"
    pq.write_table(pa.table({"text": TEXTS * 10}), src, compression="snappy")
    assert main(["bake", str(src), str(tokenizer_path), str(out), "--seq-length", "128", "--eos-token", EOS]) == 0
    stats = json.loads(capsys.readouterr().out)
    packed = pa.ipc.open_stream(out).read_all()
    assert stats["rows"] == len(TEXTS) * 10 and stats["sequences"] == packed.num_rows
    assert packed.column_names == ["input_ids", "seq_lengths"]
    assert all(len(r) <= 128 for r in packed.column("input_ids").to_pylist())


def test_non_nfc_text_deep_in_a_long_row_is_refused(tokenizer_path):
    ours = hastega.Tokenizer.from_file(tokenizer_path)
    rows = ["plain ascii words " * 400 + "cafe\u0301 " + "more words " * 400, "tail"]
    with pytest.raises(hastega.UnsupportedError):
        hastega.encode(pa.array(rows), ours)


def test_malformed_utf8_beside_an_nfc_unsafe_character_is_refused(tokenizer_path):
    ours = hastega.Tokenizer.from_file(tokenizer_path)
    raw = b"plain words " * 20 + b"cafe\xcc\x81\xff\xfe broken"
    offsets = pa.py_buffer(np.array([0, len(raw)], dtype=np.int32).tobytes())
    bad = pa.Array.from_buffers(pa.string(), 1, [None, offsets, pa.py_buffer(raw)])
    with pytest.raises(hastega.UnsupportedError):
        hastega.encode(bad, ours)


def test_shards_hold_the_same_rows_in_order(tokenizer_path, tmp_path):
    src = tmp_path / "in.parquet"
    pq.write_table(pa.table({"text": TEXTS * 10}), src, compression="snappy")
    single, shard_dir = tmp_path / "one.arrow", tmp_path / "shards"
    hastega.bake(src, tokenizer_path, single, seq_length=128, eos_token=EOS)
    stats = hastega.bake(src, tokenizer_path, shard_dir, seq_length=128, eos_token=EOS, shards=3)
    names = sorted(p.name for p in shard_dir.iterdir())
    assert names == [f"data-{i:05d}-of-00003.arrow" for i in range(3)]
    parts = [pa.ipc.open_stream(shard_dir / name).read_all() for name in names]
    assert pa.concat_tables(parts).equals(pa.ipc.open_stream(single).read_all())
    assert stats["sequences"] == sum(p.num_rows for p in parts)


def test_console_script_module_runs(tokenizer_path):
    done = subprocess.run([sys.executable, "-m", "hastega.cli", "--version"], capture_output=True, text=True, timeout=60)
    assert done.stdout.startswith("hastega ")


def test_bundled_library_is_preferred_and_force_jit_skips_it(tmp_path, monkeypatch):
    name = _native.BUNDLED.get((_native.platform.system(), _native.platform.machine()))
    if name is None:
        pytest.skip("no bundled library for this platform")
    monkeypatch.setattr(_native, "PACKAGE_DIR", tmp_path)
    monkeypatch.delenv("HASTEGA_FORCE_JIT", raising=False)
    assert _native.bundled_library() is None
    (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(_native, "_cpu_has_avx2", lambda: True)
    assert _native.bundled_library() == tmp_path / name
    monkeypatch.setenv("HASTEGA_FORCE_JIT", "1")
    assert _native.bundled_library() is None


def test_bundled_x86_library_needs_avx2(tmp_path, monkeypatch):
    monkeypatch.setattr(_native, "PACKAGE_DIR", tmp_path)
    monkeypatch.setattr(_native.platform, "system", lambda: "Linux")
    monkeypatch.setattr(_native.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("HASTEGA_FORCE_JIT", raising=False)
    (tmp_path / "hastega_linux_x86_64.so").write_bytes(b"")
    monkeypatch.setattr(_native, "_cpu_has_avx2", lambda: False)
    assert _native.bundled_library() is None
    monkeypatch.setattr(_native, "_cpu_has_avx2", lambda: True)
    assert _native.bundled_library() is not None


def test_thread_count_clamps_to_cgroup_v2_cpu_max(tmp_path, monkeypatch):
    monkeypatch.delenv("HASTEGA_THREADS", raising=False)
    monkeypatch.setattr(_native, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(_native, "_PROC_SELF_CGROUP", tmp_path / "missing_cgroup")
    monkeypatch.setattr(_native.os, "sched_getaffinity", lambda _pid: set(range(64)), raising=False)
    (tmp_path / "cpu.max").write_text("1600000 100000\n", encoding="utf-8")
    assert _native.cgroup_cpu_limit() == 16
    assert _native.thread_count(None) == 16
    assert _native.thread_count(64) == 16
    assert _native.thread_count(8) == 8
    (tmp_path / "cpu.max").write_text("1650000 100000\n", encoding="utf-8")
    assert _native.thread_count(None) == 16
    (tmp_path / "cpu.max").write_text("50000 100000\n", encoding="utf-8")
    assert _native.thread_count(None) == 1
    (tmp_path / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    assert _native.thread_count(None) == 64


def test_thread_count_walks_nested_cgroup_v2_hierarchy(tmp_path, monkeypatch):
    monkeypatch.delenv("HASTEGA_THREADS", raising=False)
    monkeypatch.setattr(_native, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(_native.os, "sched_getaffinity", lambda _pid: set(range(64)), raising=False)
    parent = tmp_path / "kubepods"
    leaf = parent / "burstable" / "pod1"
    leaf.mkdir(parents=True)
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/kubepods/burstable/pod1\n", encoding="utf-8")
    monkeypatch.setattr(_native, "_PROC_SELF_CGROUP", proc_cg)
    (parent / "cpu.max").write_text("1600000 100000\n", encoding="utf-8")
    (leaf / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    assert _native.thread_count(None) == 16
    (leaf / "cpu.max").write_text("600000 100000\n", encoding="utf-8")
    assert _native.thread_count(None) == 6


def test_thread_count_clamps_to_cgroup_v1_cfs_quota(tmp_path, monkeypatch):
    monkeypatch.delenv("HASTEGA_THREADS", raising=False)
    monkeypatch.setattr(_native, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(_native, "_PROC_SELF_CGROUP", tmp_path / "missing_cgroup")
    monkeypatch.setattr(_native.os, "sched_getaffinity", lambda _pid: set(range(64)), raising=False)
    v1 = tmp_path / "cpu"
    v1.mkdir()
    (v1 / "cpu.cfs_quota_us").write_text("1600000\n", encoding="utf-8")
    (v1 / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
    assert _native.cgroup_cpu_limit() == 16
    assert _native.thread_count(None) == 16
    (v1 / "cpu.cfs_quota_us").write_text("-1\n", encoding="utf-8")
    assert _native.cgroup_cpu_limit() is None
    assert _native.thread_count(None) == 64


def test_thread_count_honors_hastega_threads_env_override(tmp_path, monkeypatch):
    monkeypatch.setattr(_native, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(_native, "_PROC_SELF_CGROUP", tmp_path / "missing_cgroup")
    monkeypatch.setattr(_native.os, "sched_getaffinity", lambda _pid: set(range(64)), raising=False)
    (tmp_path / "cpu.max").write_text("1600000 100000\n", encoding="utf-8")
    monkeypatch.setenv("HASTEGA_THREADS", "8")
    assert _native.thread_count(None) == 8
    assert _native.thread_count(6) == 6
    assert _native.thread_count(16) == 8
    monkeypatch.setenv("HASTEGA_THREADS", "24")
    assert _native.thread_count(None) == 24
    monkeypatch.setenv("HASTEGA_THREADS", "not-a-number")
    assert _native.thread_count(None) == 16
    monkeypatch.setenv("HASTEGA_THREADS", "0")
    assert _native.thread_count(None) == 16
