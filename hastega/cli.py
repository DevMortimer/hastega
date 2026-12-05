"""Command line entry point: ``hastega bake``."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__, bake


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hastega", description="Bake Parquet text into packed Arrow sequences.")
    parser.add_argument("--version", action="version", version=f"hastega {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bake", help="tokenize and pack a Parquet text column into an Arrow IPC stream")
    b.add_argument("parquet")
    b.add_argument("tokenizer", help="path to a byte-level BPE tokenizer.json")
    b.add_argument("out", help="output Arrow IPC stream path, or a directory with --shards")
    b.add_argument("--seq-length", type=int, required=True)
    b.add_argument("--column", default="text")
    b.add_argument("--eos-token", help="token appended to every row, for example <|endoftext|>")
    b.add_argument("--max-length", type=int, help="cut each row at this many tokens before packing")
    b.add_argument("--split-overflow", action="store_true", help="split long rows across sequences instead of cutting")
    b.add_argument("--threads", type=int)
    b.add_argument("--shards", type=int, default=1, help="write this many IPC streams in parallel into the directory out")
    args = parser.parse_args(argv)
    stats = bake(
        args.parquet,
        args.tokenizer,
        args.out,
        seq_length=args.seq_length,
        column=args.column,
        eos_token=args.eos_token,
        max_length=args.max_length,
        split_overflow=args.split_overflow,
        threads=args.threads,
        shards=args.shards,
    )
    json.dump(stats, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
