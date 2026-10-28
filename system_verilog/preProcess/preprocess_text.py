#!/usr/bin/env python3
"""
preprocess_text.py

NLP Text Preprocessor and Tokenizer for INT8 SST-2 Sentiment Transformer.
Converts raw English review sentences into 11-bit token IDs (range [0, 2047])
formatted for simulation and RTL testbench ingestion (input_tokens.mem).

Token Format:
  - Index 0:       Always [CLS] token (ID = 101)
  - Indices 1..M:  Tokenized words and punctuation (lowercase)
  - Index M+1:     [SEP] token (ID = 102)
  - Indices > M+1: Padded with [PAD] (ID = 0) up to SEQ_LEN = 32
"""

import os
import re
import sys
import json
import argparse

# ─── Standard Special Tokens ─────────────────────────────────────────────────
PAD_ID = 0
UNK_ID = 100
CLS_ID = 101
SEP_ID = 102

# ─── Curated Golden SST-2 Vocabulary Mappings ─────────────────────────────────
# Fixed IDs for key sentiment and benchmark words matching test vectors:
FIXED_VOCAB = {
    "[PAD]": PAD_ID,
    "[UNK]": UNK_ID,
    "[CLS]": CLS_ID,
    "[SEP]": SEP_ID,
    # Standard benchmark sentence tokens:
    "a": 6,
    "great": 259,
    "movie": 1137,
    "for": 2005,
    "the": 118,
    "whole": 39,
    "family": 90,
    ".": 1012,
    ",": 1010,
    "!": 999,
    "?": 1029,
    "-": 1011,
    # High-frequency sentiment & review words:
    "film": 150,
    "this": 120,
    "is": 130,
    "was": 140,
    "it": 160,
    "and": 170,
    "good": 200,
    "best": 210,
    "love": 220,
    "loved": 221,
    "wonderful": 230,
    "brilliant": 240,
    "funny": 250,
    "masterpiece": 260,
    "delightful": 270,
    "entertaining": 280,
    "charming": 290,
    "amazing": 300,
    "superb": 310,
    "bad": 400,
    "terrible": 410,
    "boring": 420,
    "worst": 430,
    "waste": 440,
    "awful": 450,
    "horrible": 460,
    "dull": 470,
    "flat": 480,
    "stupid": 490,
    "disaster": 500,
    "disappointing": 510,
    "mess": 520,
    "poor": 530,
    "not": 600,
    "never": 610,
    "no": 620,
    "acting": 700,
    "director": 710,
    "actors": 720,
    "cast": 730,
    "story": 740,
    "plot": 750,
    "script": 760,
    "characters": 770,
    "scenes": 780,
    "performance": 790,
    "very": 800,
    "really": 810,
    "so": 820,
    "too": 830,
    "with": 840,
    "of": 850,
    "in": 860,
    "to": 870,
    "by": 880,
    "an": 890,
    "all": 900,
    "one": 910,
    "see": 920,
    "watch": 930,
}


def build_vocab(vocab_size=2048, vocab_file=None):
    """
    Builds vocabulary table. If vocab_file exists (e.g. vocab.json from train_sst2.py),
    loads and returns the full corpus vocabulary mapping.
    Otherwise falls back to FIXED_VOCAB.
    Returns: (vocab_dict, is_fallback)
    """
    if vocab_file and os.path.exists(vocab_file):
        with open(vocab_file, "r", encoding="utf-8") as f:
            return json.load(f), False
    return dict(FIXED_VOCAB), True


def hash_token(word, vocab_size=2048):
    """Deterministic fallback hash mapping out-of-dict words into [200, vocab_size-1]."""
    h = 0
    for ch in word:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    # Reserve [0..199] for special tokens and core sentiment words
    return 200 + (h % (vocab_size - 200))


def tokenize_sentence(text, vocab, max_len=32, vocab_size=2048, use_hash_fallback=False):
    """
    Tokenizes a raw text string into token IDs.
    Returns:
      tokens: list of string tokens including [CLS] and [SEP]
      token_ids: list of integer IDs padded/truncated to max_len
    """
    # Normalize: lowercase and separate punctuation
    clean = text.lower()
    clean = re.sub(r"([.,!?'-])", r" \1 ", clean)
    words = clean.split()

    tokens = ["[CLS]"]
    token_ids = [CLS_ID]

    # Leave room for [CLS] and [SEP]
    max_words = max_len - 2
    for word in words[:max_words]:
        tokens.append(word)
        if word in vocab:
            tid = vocab[word]
        elif use_hash_fallback:
            # Deterministic word hash into valid vocabulary range for legacy tests
            tid = hash_token(word, vocab_size)
        else:
            # Out-of-vocabulary token for corpus-trained model
            tid = vocab.get("[UNK]", UNK_ID)
        token_ids.append(tid % vocab_size)

    # Append [SEP]
    tokens.append("[SEP]")
    token_ids.append(SEP_ID)

    # Pad with [PAD] = 0 up to max_len
    while len(token_ids) < max_len:
        tokens.append("[PAD]")
        token_ids.append(PAD_ID)

    return tokens[:max_len], token_ids[:max_len]


def write_mem_file(path, token_ids):
    """Writes 11-bit token IDs in hex (one per line) for $readmemh."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for tid in token_ids:
            f.write(f"{tid:03x}\n")


def generate_sv_literal(token_ids, tokens):
    """Generates SystemVerilog assignment statements for testbenches."""
    lines = []
    lines.append("        // Preprocessed 32-token input sequence:")
    for i, (tid, tok) in enumerate(zip(token_ids, tokens)):
        comment = f"// \"{tok}\"" if tok not in ["[PAD]"] else "// [PAD]"
        lines.append(f"        token_ids[{i:2d}] = 11'd{tid:<5d}; {comment}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="NLP Text Preprocessor for INT8 SST-2 Transformer Accelerator")
    ap.add_argument("--text", type=str, default="a great movie for the whole family .",
                    help="Input sentence string to tokenize")
    ap.add_argument("--file", type=str, default=None,
                    help="Path to input text file containing review string")
    ap.add_argument("--out-dir", type=str, default="/tmp/sst2_top",
                    help="Output directory to save input_tokens.mem")
    ap.add_argument("--seq-len", type=int, default=32,
                    help="Token sequence length (default: 32)")
    ap.add_argument("--vocab-size", type=int, default=2048,
                    help="Vocabulary size (default: 2048)")
    ap.add_argument("--vocab-file", type=str, default=None,
                    help="Path to vocab.json (default: checks out-dir/vocab.json then mem/bert/vocab.json)")
    ap.add_argument("--print-sv", action="store_true",
                    help="Print SystemVerilog assignment syntax to stdout")
    args = ap.parse_args()

    input_text = args.text
    if args.file:
        with open(args.file, "r") as f:
            input_text = f.read().strip()

    vocab_file = args.vocab_file
    if not vocab_file:
        cand1 = os.path.join(args.out_dir, "vocab.json")
        cand2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../mem/bert/vocab.json")
        if os.path.exists(cand1):
            vocab_file = cand1
        elif os.path.exists(cand2):
            vocab_file = cand2

    vocab, is_fallback = build_vocab(args.vocab_size, vocab_file)
    tokens, token_ids = tokenize_sentence(
        input_text, vocab, max_len=args.seq_len, vocab_size=args.vocab_size, use_hash_fallback=is_fallback
    )

    mem_path = os.path.join(args.out_dir, "input_tokens.mem")
    write_mem_file(mem_path, token_ids)

    print("================================================================================")
    print("   SST-2 TEXT PREPROCESSOR & TOKENIZER")
    print("================================================================================")
    print(f"Input Sentence:  \"{input_text}\"")
    print(f"Sequence Length: {args.seq_len} tokens")
    print(f"Vocabulary Size: {args.vocab_size} (11-bit IDs, range [0, {args.vocab_size-1}])")
    if vocab_file and not is_fallback:
        print(f"Loaded Vocab:    {vocab_file} ({len(vocab)} words)")
    else:
        print("Loaded Vocab:    FIXED_VOCAB fallback (~70 words)")
    print("--------------------------------------------------------------------------------")
    print(f"Token Sequence:  {' '.join(tokens[:12])} ...")
    print(f"Token IDs:       {token_ids[:12]} ...")
    print("--------------------------------------------------------------------------------")
    print(f"Wrote Token ROM: {mem_path}")
    print("================================================================================")

    if args.print_sv:
        print("\n// SystemVerilog Testbench Integration Snippet:")
        print(generate_sv_literal(token_ids, tokens))
        print("")


if __name__ == "__main__":
    main()
