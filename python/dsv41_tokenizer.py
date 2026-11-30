#!/usr/bin/env python3
"""DeepSeek V4.1 GGUF tokenizer driver."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

_SPECIAL = {
    "<｜begin▁of▁sentence｜>": 0,
    "<｜end▁of▁sentence｜>": 1,
    "<｜▁pad▁｜>": 2,
}


def build_tokenizer(path: Path, model: str = "", dump: str = "") -> Tokenizer:
    if model:
        subprocess.run([dump, model, str(path)], check=True)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    vocab = {token: index for index, token in enumerate(data["tokens"])}
    merges = []
    for item in data["merges"]:
        parts = item.split(" ", 1)
        if len(parts) != 2:
            raise ValueError(f"bad merge: {item!r}")
        merges.append((parts[0], parts[1]))
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default="/tmp/dsv41_tokenizer.json")
    parser.add_argument("--model", default="")
    parser.add_argument("--dump", default="bin/dump-tokenizer")
    parser.add_argument("--text", default="Hello")
    parser.add_argument("--ids", default="")
    args = parser.parse_args()
    tokenizer = build_tokenizer(Path(args.tokenizer), args.model, args.dump)
    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x]
        text = tokenizer.decode(ids, skip_special_tokens=False)
        print(json.dumps({"ids": ids, "text": text}, ensure_ascii=False))
        return 0
    encoded = tokenizer.encode(args.text, add_special_tokens=False)
    decoded = tokenizer.decode(encoded.ids, skip_special_tokens=False)
    print(json.dumps({"text": args.text, "ids": encoded.ids, "tokens": encoded.tokens, "decoded": decoded}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
