#!/usr/bin/env python3
"""
Integer reference for the BERT/GPT waveform demo.
Computes the model outputs for the input in the given tables (the same .mem files the RTL loads) with a Python integer model of the datapath, and prints them in the same RESULT format as tb_demo_bert / tb_demo_gpt.
  python3 transformer_reference.py bert     (input from input.txt, weights from mem/bert)
  python3 transformer_reference.py gpt      (input from input.txt, weights from mem/gpt)
  --mem-dir DIR  use the weights and token file in DIR instead (input.txt is then ignored)
"""

import argparse
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SV = HERE

P = 16
EXP_STEP = 0.125      # exp ROM: round(127 * exp(-d * EXP_STEP)), d saturated at 255
RSQRT_DEPTH = 1024    # rsqrt ROM entries, Q8.8
ATTN_SHIFT = 7        # A.V requantisation in attention_core


def clamp8(v):
    return max(-128, min(127, int(v)))


def post_proc(v, mult=1, shift=0):
    return clamp8((v * mult + ((1 << (shift - 1)) if shift else 0)) >> shift)


def matmul(A, B):
    N = len(B[0])
    C = []
    for a_row in A:
        c = [0] * N
        for ak, b_row in zip(a_row, B):
            if ak:
                for n in range(N):
                    c[n] += ak * b_row[n]
        C.append(c)
    return C


def softmax_row(scores, last, div_bits, mult):
    """Entries after `last` are masked (causal); the result is INT8 probabilities."""
    s_max = max(scores[:last + 1])
    e = [int(round(127.0 * math.exp(-min(s_max - s, 255) * EXP_STEP))) for s in scores[:last + 1]]
    total = sum(e)
    out = [post_proc((x << div_bits) // total, mult, div_bits) if total else 0 for x in e]
    return out + [0] * (len(scores) - last - 1)


def layernorm_row(row, gamma, beta, eps, shift):
    d = len(row)
    mean = int(sum(row) / d)                       # truncates toward zero, as the RTL
    diff = [x - mean for x in row]
    var = int(sum(x * x for x in diff) / d)
    for idx, r_shift in ((var, 0), (var >> 2, 1), (var >> 4, 2), (RSQRT_DEPTH - 1, 2)):
        if idx < RSQRT_DEPTH:
            break
    rsqrt = int(round(256.0 / math.sqrt(idx + eps)))
    return [post_proc(((diff[i] * rsqrt) >> r_shift) * gamma[i] + beta[i], 1, shift) for i in range(d)]


def layer(x, t, l, k, m, causal):
    """One transformer layer: MHSA, residual + LN1, FFN, residual + LN2."""
    T = len(x)
    ln = lambda rows, gb: [layernorm_row(r, gb[0], gb[1], k[m + "_LN_EPSILON"], k[m + "_LN_SHIFT"]) for r in rows]
    proj = lambda w: [[post_proc(v, k[m + "_PROJ_MULT"], k[m + "_PROJ_SHIFT"]) for v in r] for r in matmul(x, w)]
    heads = []
    for wq, wk, wv in zip(t["wq"][l], t["wk"][l], t["wv"][l]):
        Q, K, V = proj(wq), proj(wk), proj(wv)
        S = [[v >> k[m + "_SCALE_SHIFT"] for v in r] for r in matmul(Q, [list(c) for c in zip(*K)])]
        A = [softmax_row(S[r], r if causal else T - 1, k[m + "_DIV_SCALE_BITS"], k[m + "_SOFTMAX_MULT"])
             for r in range(T)]
        heads.append([[post_proc(v, 1, ATTN_SHIFT) for v in r] for r in matmul(A, V)])
    concat = [sum((h[r] for h in heads), []) for r in range(T)]
    att = [[post_proc(v, k[m + "_WO_MULT"], k[m + "_WO_SHIFT"]) for v in r] for r in matmul(concat, t["wo"][l])]
    x_mid = ln([[clamp8(a + b) for a, b in zip(x[r], att[r])] for r in range(T)], t["ln1"][l])
    h = [[max(0, post_proc(v + b, k[m + "_FC1_MULT"], k[m + "_FC1_SHIFT"])) for v, b in zip(r, t["b1"][l])]
         for r in matmul(x_mid, t["w1"][l])]
    ffn = [[post_proc(v + b, k[m + "_FC2_MULT"], k[m + "_FC2_SHIFT"]) for v, b in zip(r, t["b2"][l])]
           for r in matmul(h, t["w2"][l])]
    return ln([[clamp8(a + b) for a, b in zip(x_mid[r], ffn[r])] for r in range(T)], t["ln2"][l])


def svh_params(name):
    vals = {}
    with open(os.path.join(SV, "include", name)) as f:
        for line in f:
            m = re.match(r"`define\s+(\w+)\s+(?:\d+'s?d)?(-?\d+)\b", line)
            if m:
                vals[m.group(1)] = int(m.group(2))
    return vals


def lines_of(mem_dir, name):
    with open(os.path.join(mem_dir, name)) as f:
        return [l.strip() for l in f if l.strip()]


def s8(v):
    return v - 256 if v >= 128 else v


def s32(v):
    return v - (1 << 32) if v >= (1 << 31) else v


def lanes8(hex_str):
    return [s8(int(hex_str[i:i + 2], 16)) for i in range(0, len(hex_str), 2)][::-1]


def lanes32(hex_str):
    return [s32(int(hex_str[i:i + 8], 16)) for i in range(0, len(hex_str), 8)][::-1]


def col_packed(lines, K, N):
    """K x N matrix stored group by group: line g*K + k holds columns g*P.. of row k."""
    M = [[0] * N for _ in range(K)]
    for g in range((N + P - 1) // P):
        for k in range(K):
            for l, v in enumerate(lanes8(lines[g * K + k])):
                if g * P + l < N:
                    M[k][g * P + l] = v
    return M


def row_packed(lines, R, N):
    """R x N matrix stored row by row, P lanes per line."""
    G = (N + P - 1) // P
    return [[v for g in range(G) for v in lanes8(lines[r * G + g])][:N] for r in range(R)]


def slices(lines, count, K, N):
    per = ((N + P - 1) // P) * K
    return [col_packed(lines[i * per:(i + 1) * per], K, N) for i in range(count)]


def bias_slices(lines, count, N):
    per = (N + P - 1) // P
    return [[v for line in lines[i * per:(i + 1) * per] for v in lanes32(line)][:N] for i in range(count)]


def vec(lines, signed32):
    return [s32(int(l, 16)) if signed32 else s8(int(l, 16)) for l in lines]


def load_block_tables(mem_dir, L, H, DM, DK, DFF):
    t = {}
    for w in ("wq", "wk", "wv"):
        flat = slices(lines_of(mem_dir, f"top_{w}.mem"), L * H, DM, DK)
        t[w] = [flat[l * H:(l + 1) * H] for l in range(L)]
    t["wo"] = slices(lines_of(mem_dir, "top_wo.mem"), L, DM, DM)
    t["w1"] = slices(lines_of(mem_dir, "top_w1.mem"), L, DM, DFF)
    t["w2"] = slices(lines_of(mem_dir, "top_w2.mem"), L, DFF, DM)
    t["b1"] = bias_slices(lines_of(mem_dir, "top_b1.mem"), L, DFF)
    t["b2"] = bias_slices(lines_of(mem_dir, "top_b2.mem"), L, DM)
    for ln in ("ln1", "ln2"):
        g = vec(lines_of(mem_dir, f"top_{ln}_gamma.mem"), False)
        b = vec(lines_of(mem_dir, f"top_{ln}_beta.mem"), True)
        t[ln] = [(g[l * DM:(l + 1) * DM], b[l * DM:(l + 1) * DM]) for l in range(L)]
    t["embed_ln"] = (vec(lines_of(mem_dir, "top_embed_ln_gamma.mem"), False),
                     vec(lines_of(mem_dir, "top_embed_ln_beta.mem"), True))
    return t


def embed(token_embed, pos_embed, seq, ln, eps, shift):
    return [layernorm_row([clamp8(a + b) for a, b in zip(token_embed[t], pos_embed[i])], ln[0], ln[1], eps, shift)
            for i, t in enumerate(seq)]


def run_bert(mem_dir):
    k = svh_params("bert_params.svh")
    V, T, DM, H, DK, DFF, L = (k["BERT_VOCAB_SIZE"], k["BERT_SEQ_LEN"], k["BERT_D_MODEL"],
                               k["BERT_NUM_HEADS"], k["BERT_D_K"], k["BERT_D_FF"], k["BERT_NUM_LAYERS"])
    t = load_block_tables(mem_dir, L, H, DM, DK, DFF)
    token_embed = row_packed(lines_of(mem_dir, "token_embed.mem"), V, DM)
    pos_embed = row_packed(lines_of(mem_dir, "pos_embed.mem"), T, DM)
    w_cls = vec(lines_of(mem_dir, "w_cls.mem"), False)
    b_cls = vec(lines_of(mem_dir, "b_cls.mem"), True)
    tokens = [int(l, 16) % V for l in lines_of(mem_dir, "input_tokens.mem")][:T]

    x = embed(token_embed, pos_embed, tokens, t["embed_ln"], k["BERT_LN_EPSILON"], k["BERT_LN_SHIFT"])
    for l in range(L):
        x = layer(x, t, l, k, "BERT", causal=False)
    # The reference computes every row of the last layer; only [CLS] (row 0) is used
    cls_vec = x[0]
    logit_neg = sum(cls_vec[i] * w_cls[i] for i in range(DM)) + b_cls[0]
    logit_pos = sum(cls_vec[i] * w_cls[DM + i] for i in range(DM)) + b_cls[1]
    return {
        "tokens": tokens,
        "cls_vec": cls_vec,
        "logit_neg": [logit_neg],
        "logit_pos": [logit_pos],
        "prediction": [1 if logit_pos > logit_neg else 0],
    }


def run_gpt(mem_dir):
    k = svh_params("gpt_params.svh")
    V, T, DM, H, DK, DFF, L = (k["GPT_VOCAB_SIZE"], k["GPT_SEQ_LEN"], k["GPT_D_MODEL"],
                               k["GPT_NUM_HEADS"], k["GPT_D_K"], k["GPT_D_FF"], k["GPT_NUM_LAYERS"])
    prompt_len, max_gen, eos = k["GPT_PROMPT_LEN"], k["GPT_MAX_GEN"], k["GPT_EOS_ID"]
    t = load_block_tables(mem_dir, L, H, DM, DK, DFF)
    token_embed = row_packed(lines_of(mem_dir, "token_embed.mem"), V, DM)
    pos_embed = row_packed(lines_of(mem_dir, "pos_embed.mem"), T, DM)
    w_lm = col_packed(lines_of(mem_dir, "w_lm.mem"), DM, V)
    b_lm = vec(lines_of(mem_dir, "b_lm.mem"), True)
    seq = [int(l, 16) % V for l in lines_of(mem_dir, "prompt_tokens.mem")][:prompt_len]

    # Full recomputation of the whole sequence for every new token: no KV cache
    generated = []
    while len(seq) < max_gen:
        pos = len(seq) - 1
        x = embed(token_embed, pos_embed, seq + [0] * (T - len(seq)), t["embed_ln"],
                  k["GPT_LN_EPSILON"], k["GPT_LN_SHIFT"])
        for l in range(L):
            x = layer(x, t, l, k, "GPT", causal=True)
        row = x[pos]
        logits = [sum(row[c] * w_lm[c][v] for c in range(DM)) + b_lm[v] for v in range(V)]
        nxt = max(range(V), key=lambda v: (logits[v], -v))  # first maximum, as the argmax tree
        seq.append(nxt)
        generated.append(nxt)
        if nxt == eos:
            break
    return {"prompt": seq[:prompt_len], "generated": generated}


def words(ids, vocab_file):
    if not os.path.exists(vocab_file):
        return None
    with open(vocab_file) as f:
        data = json.load(f)
    id2word = {v: w for w, v in data.get("word2id", data).items()}
    return " ".join(id2word.get(i, f"<{i}>") for i in ids if id2word.get(i) not in ("[PAD]", "<pad>"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["bert", "gpt"])
    ap.add_argument("--mem-dir", help="weights + tokens (default: mem/<model>, with tokens from input.txt)")
    ap.add_argument("--vocab", help="vocab.json for decoding the token IDs")
    a = ap.parse_args()
    if a.mem_dir is None:
        import tokens  # input.txt -> mem/<model>/ token file, the same one the waveform scripts use
        tokens.update(a.model)
        a.mem_dir = os.path.join(SV, "mem", a.model)
    if a.vocab is None:
        a.vocab = os.path.join(SV, "mem/bert/vocab.json" if a.model == "bert" else "mem/gpt/vocab.json")
    out = run_bert(a.mem_dir) if a.model == "bert" else run_gpt(a.mem_dir)

    # Same RESULT format as tb_demo_bert / tb_demo_gpt
    for key, vals in out.items():
        if a.model == "bert" and key in ("tokens", "cls_vec"):
            continue
        print(f"RESULT {key} {' '.join(map(str, vals))}")
    if a.model == "bert":
        print(f"label: {'POSITIVE' if out['prediction'][0] else 'NEGATIVE'}")
    else:
        text = words(out["prompt"] + out["generated"], a.vocab)
        if text:
            print(f"text: {text}")


if __name__ == "__main__":
    main()
