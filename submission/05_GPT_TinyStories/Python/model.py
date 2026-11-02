"""Integer transformer model definition, extracted from the project's reference.
Two layers, four heads, D_MODEL=64, D_FF=256, sequence length 32.
Only forward arithmetic is retained; no training or checkpoint code.
"""
import math
def clamp8(val):
    return max(-128, min(127, int(val)))

def post_proc(val_int32, mult=1, shift=0):
    prod = int(val_int32) * mult
    round_offset = 0 if shift == 0 else (1 << (shift - 1))
    shifted = (prod + round_offset) >> shift
    return clamp8(shifted)

def exp_lut(diff_mag, scale=127.0, step=0.125):
    return int(round(scale * math.exp(-float(diff_mag) * step)))

def causal_softmax_row(scores, cur_row, div_scale_bits=15, step=0.125):
    valid_scores = [scores[i] for i in range(cur_row + 1)]
    s_max = max(valid_scores)
    exp_vals = [exp_lut(min(int(s_max - s), 255), step=step) for s in valid_scores]
    exp_sum = sum(exp_vals)

    out = []
    for i in range(len(scores)):
        if i <= cur_row:
            e = exp_vals[i]
            quot = (e << div_scale_bits) // exp_sum if exp_sum > 0 else 0
            out.append(post_proc(quot, mult=127, shift=div_scale_bits))
        else:
            out.append(0)
    return out

def rsqrt_q88(variance, epsilon=1):
    val = 256.0 / math.sqrt(float(variance + epsilon))
    return int(round(val))

def c_div(num, den):
    return int(float(num) / float(den))

def rsqrt_lookup(var_val, epsilon=1, rom_depth=1024):
    if var_val < rom_depth:
        idx, r_shift = var_val, 0
    elif (var_val >> 2) < rom_depth:
        idx, r_shift = var_val >> 2, 1
    elif (var_val >> 4) < rom_depth:
        idx, r_shift = var_val >> 4, 2
    else:
        idx, r_shift = rom_depth - 1, 2
    return rsqrt_q88(idx, epsilon=epsilon), r_shift

def layernorm_row(row, gamma, beta, epsilon=1, mult=1, shift=8):
    d = len(row)
    mean = c_div(sum(row), d)
    diff = [x - mean for x in row]
    var_val = c_div(sum(df * df for df in diff), d)
    rsqrt, r_shift = rsqrt_lookup(var_val, epsilon=epsilon)
    out = []
    for i in range(d):
        norm = (diff[i] * rsqrt) >> r_shift
        scaled = (norm * gamma[i]) + beta[i]
        out.append(post_proc(scaled, mult=mult, shift=shift))
    return out

def matmul_int32(A, B):
    M = len(A)
    K = len(A[0])
    N = len(B[0])
    C = [[0] * N for _ in range(M)]
    for m in range(M):
        a_row = A[m]
        c_row = C[m]
        for k in range(K):
            ak = a_row[k]
            if ak != 0:
                b_row = B[k]
                for n in range(N):
                    c_row[n] += ak * b_row[n]
    return C

def transpose_2d(M):
    return [list(col) for col in zip(*M)]

def compute_decoder_layer_golden(
    X, Wq_heads, Wk_heads, Wv_heads, Wo,
    gamma1, beta1,
    W1, b1, W2, b2,
    gamma2, beta2,
    proj_mult=1, proj_shift=5, scale_shift=4, wo_mult=1, wo_shift=5,
    ln1_mult=1, ln1_shift=8,
    fc1_mult=1, fc1_shift=5, fc2_mult=1, fc2_shift=5,
    ln2_mult=1, ln2_shift=8
):
    T = len(X)
    DM = len(X[0])
    H = len(Wq_heads)

    heads_O = []
    for h in range(H):
        Qh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wq_heads[h])]
        Kh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wk_heads[h])]
        Vh = [[post_proc(v, proj_mult, proj_shift) for v in row] for row in matmul_int32(X, Wv_heads[h])]

        KT_h = transpose_2d(Kh)
        S_raw = matmul_int32(Qh, KT_h)
        Sh = [[v >> scale_shift for v in row] for row in S_raw]

        Ah = [causal_softmax_row(Sh[r], r) for r in range(T)]
        Oh = [[post_proc(v, 1, 7) for v in row] for row in matmul_int32(Ah, Vh)]
        heads_O.append(Oh)

    O_concat = []
    for r in range(T):
        row_concat = []
        for h in range(H):
            row_concat.extend(heads_O[h][r])
        O_concat.append(row_concat)

    Att_X = [[post_proc(v, wo_mult, wo_shift) for v in row] for row in matmul_int32(O_concat, Wo)]
    Res1 = [[clamp8(X[r][c] + Att_X[r][c]) for c in range(DM)] for r in range(T)]
    X_mid = [layernorm_row(row, gamma1, beta1, epsilon=1, mult=ln1_mult, shift=ln1_shift) for row in Res1]

    H_lin = matmul_int32(X_mid, W1)
    H_relu = [[max(0, post_proc(H_lin[r][c] + b1[c], fc1_mult, fc1_shift)) for c in range(len(b1))] for r in range(T)]

    FFN_lin = matmul_int32(H_relu, W2)
    FFN_X = [[post_proc(FFN_lin[r][c] + b2[c], fc2_mult, fc2_shift) for c in range(DM)] for r in range(T)]

    Res2 = [[clamp8(X_mid[r][c] + FFN_X[r][c]) for c in range(DM)] for r in range(T)]
    Y = [layernorm_row(row, gamma2, beta2, epsilon=1, mult=ln2_mult, shift=ln2_shift) for row in Res2]
    return Y
