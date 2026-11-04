#!/usr/bin/env python3
"""Turn input.txt into the token files the hardware and the Python reference both read:
mem/bert/input_tokens.mem (32 BERT token IDs) and mem/gpt/prompt_tokens.mem (6 GPT IDs, padded to 32).
Usage: python3 tokens.py [bert|gpt]   (no argument: both)"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEQ = 32
GPT_PROMPT = 6


def read_input():
    vals = {}
    with open(os.path.join(HERE, "input.txt"), encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\s*(bert|gpt)\s*:(.*)", line)
            if m:
                vals[m.group(1)] = m.group(2).strip()
    for k in ("bert", "gpt"):
        if not vals.get(k):
            sys.exit(f"input.txt: missing a '{k}:' line")
    return vals


def write_mem(path, ids, digits):
    with open(path, "w") as f:
        f.write("\n".join(f"{i:0{digits}x}" for i in ids) + "\n")


def bert(text):
    """Same tokenizer as training: lowercase, split off punctuation, [CLS] ... [SEP], pad to 32."""
    with open(os.path.join(HERE, "mem/bert/vocab.json")) as f:
        vocab = json.load(f)
    words = re.sub(r"([.,!?'-])", r" \1 ", text.lower()).split()
    if len(words) > SEQ - 2:
        print(f"BERT: {len(words)} words, keeping the first {SEQ - 2}")
        words = words[:SEQ - 2]
    ids = [101] + [vocab.get(w, 100) for w in words] + [102]
    unk = [w for w in words if w not in vocab]
    write_mem(os.path.join(HERE, "mem/bert/input_tokens.mem"), ids + [0] * (SEQ - len(ids)), 3)
    print(f"BERT input: [CLS] {' '.join(words)} [SEP]" + (f"   (unknown -> [UNK]: {', '.join(unk)})" if unk else ""))


def gpt(text):
    """Same tokenizer as training: lowercase words and punctuation; exactly 6 prompt tokens."""
    with open(os.path.join(HERE, "mem/gpt/vocab.json")) as f:
        w2i = json.load(f)["word2id"]
    words = re.findall(r"\w+|[^\w\s]", text.lower())
    if len(words) != GPT_PROMPT:
        sys.exit(f"GPT prompt must be exactly {GPT_PROMPT} words, got {len(words)}: {words}")
    ids = [w2i.get(w, 1) for w in words]
    unk = [w for w in words if w not in w2i]
    if unk:
        sys.exit(f"GPT prompt has words outside the 512-word vocabulary: {', '.join(unk)}. Pick other words.")
    write_mem(os.path.join(HERE, "mem/gpt/prompt_tokens.mem"), ids + [0] * (SEQ - len(ids)), 4)
    print(f"GPT prompt: {' '.join(words)}  -> IDs {' '.join(map(str, ids))}")


def update(model=None):
    vals = read_input()
    if model in (None, "bert"):
        bert(vals["bert"])
    if model in (None, "gpt"):
        gpt(vals["gpt"])


if __name__ == "__main__":
    update(sys.argv[1] if len(sys.argv) > 1 else None)
