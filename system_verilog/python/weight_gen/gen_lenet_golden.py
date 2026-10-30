#!/usr/bin/env python3
"""Generate deterministic LeNet memories and final-logit golden data for one P/K_PAR."""
from pathlib import Path
import argparse
import random

MEM = Path(__file__).resolve().parents[2] / "mem" / "lenet"
P = 16
KP = 1      # conv reduction terms per ROM row, set from --kpar
KP_BY_LAYER = {}
RNG = None  # random fixture when --seed is given
WEIGHT_BITS = None

def pack(values, bits):
    mask = (1 << bits) - 1
    word = sum((int(v) & mask) << (i * bits) for i, v in enumerate(values))
    return f"{word:0{len(values)*bits//4}x}"

def layer_lanes(c):
    # lenet's layer-local width: the fewest lanes that keep ceil(c/P) groups
    groups = (c + P - 1) // P
    return (c + groups - 1) // groups

def sat_relu(x):
    return max(0, max(-128, min(127, x)))

def make_weights(name, kdim, out_c, seed, row_terms=None):
    # Layout consumed by convLayer/mlp_core: output-group, reduction index, lane.
    # conv layers (row_terms = kernel*in_c) with KP > 1 store one chunk of KP
    # terms of a kernel row per ROM row: term i of the chunk in lanes i*L..i*L+L-1,
    # where L = layer_lanes(out_c) is the layer's own width.
    L = layer_lanes(out_c)
    rows = []
    matrix = [[0] * out_c for _ in range(kdim)]
    for k in range(kdim):
        for oc in range(out_c):
            if RNG:
                matrix[k][oc] = RNG.randint(-(1 << (WEIGHT_BITS-1)), (1 << (WEIGHT_BITS-1))-1) if WEIGHT_BITS else RNG.randint(-2, 2)
            else: matrix[k][oc] = ((k * 3 + oc * 5 + seed) % 3) - 1
    def lanes(k, group):
        return [matrix[k][group*L+l] if k is not None and group*L+l < out_c else 0 for l in range(L)]
    kp = KP_BY_LAYER.get(name, KP) if row_terms else 1
    for group in range((out_c + L - 1) // L):
        if kp == 1:
            for k in range(kdim):
                rows.append(lanes(k, group))
        else:
            chunks = (row_terms + kp - 1) // kp
            for ky in range(kdim // row_terms):
                for ch in range(chunks):
                    row = []
                    for i in range(kp):
                        t = ch*kp + i
                        row += lanes(ky*row_terms + t if t < row_terms else None, group)
                    rows.append(row)
    text = "\n".join(pack(r, 8) for r in rows) + "\n"
    (MEM / f"{name}_weights_p{P}.hex").write_text(text)
    (MEM / f"tb_{name}_weights.hex").write_text(text)
    return matrix

def make_bias(name, out_c, seed):
    if RNG: values = [RNG.randint(-8, 8) for _ in range(out_c)]
    else: values = [((i * 7 + seed) % 9) - 4 for i in range(out_c)]
    L = layer_lanes(out_c)
    rows = []
    for base in range(0, out_c, L): rows.append(values[base:base+L] + [0] * (L-len(values[base:base+L])))
    text = "\n".join(pack(r, 32) for r in rows) + "\n"
    (MEM / f"{name}_bias_p{P}.hex").write_text(text)
    (MEM / f"tb_{name}_bias.hex").write_text(text)
    return values

def conv(inp, h, w, cin, cout, kernel, weights, bias):
    oh, ow = h-kernel+1, w-kernel+1
    out = [0] * (oh*ow*cout)
    for oy in range(oh):
        for ox in range(ow):
            for oc in range(cout):
                acc = bias[oc]
                for ky in range(kernel):
                    for kx in range(kernel):
                        for ic in range(cin):
                            k = (ky*kernel+kx)*cin+ic
                            acc += inp[((oy+ky)*w+ox+kx)*cin+ic] * weights[k][oc]
                out[(oy*ow+ox)*cout+oc] = sat_relu(acc)
    return out, oh, ow

def pool(inp, h, w, channels):
    oh, ow = h//2, w//2
    out = [0] * (oh*ow*channels)
    for oy in range(oh):
        for ox in range(ow):
            for c in range(channels):
                out[(oy*ow+ox)*channels+c] = max(
                    inp[((oy*2+dy)*w+ox*2+dx)*channels+c]
                    for dy in range(2) for dx in range(2))
    return out, oh, ow

def write_map(name, fmap, h, w, channels):
    # pooled map as lenet stores it: one row per (position, group) of layer_lanes(channels)
    L = layer_lanes(channels)
    rows = []
    for pos in range(h*w):
        for base in range(0, channels, L):
            vals = fmap[pos*channels+base:pos*channels+min(base+L, channels)]
            rows.append(pack(vals + [0]*(L-len(vals)), 8))
    (MEM / f"tb_lenet_{name}.hex").write_text("\n".join(rows) + "\n")

def fc(inp, out_dim, weights, bias, relu):
    out = [bias[o] + sum(inp[k]*weights[k][o] for k in range(len(inp))) for o in range(out_dim)]
    return [sat_relu(x) for x in out] if relu else out

def input_image(args):
    if args.mnist_root:
        try:
            from torchvision.datasets import MNIST
        except ImportError as exc:
            raise SystemExit("torchvision is required for --mnist-root") from exc
        sample, label = MNIST(args.mnist_root, train=False,
                              download=args.download)[args.index]
        pixels = list(sample.getdata())
        # Quantize uint8 MNIST pixels to signed-int8-friendly 0..15. Padding is
        # performed here, so RTL always receives the final 32x32 tensor.
        q28 = [(p*15 + 127)//255 for p in pixels]
        padded = [0] * (32*32)
        for y in range(28):
            for x in range(28): padded[(y+2)*32+x+2] = q28[y*28+x]
        print(f"MNIST test index {args.index}, label {label}")
        return padded
    if RNG:
        print("using random input and weights")
        base = [RNG.randint(-8, 8) for _ in range(32*32)]
        if args.input_variant == 0:
            return base
        alternate = random.Random(args.seed + args.input_variant*1000003)
        return [alternate.randint(-8, 8) for _ in range(32*32)]
    print("using deterministic offline input (pass --mnist-root to use MNIST)")
    return [((i*(3+2*args.input_variant)+7*args.input_variant) %
             (17+2*args.input_variant))-(8+args.input_variant)
            for i in range(32*32)]

ap=argparse.ArgumentParser()
ap.add_argument("--p",type=int,default=16)
ap.add_argument("--outdir",type=Path,default=MEM)
ap.add_argument("--mnist-root",type=Path)
ap.add_argument("--index",type=int,default=0)
ap.add_argument("--download",action="store_true")
ap.add_argument("--kpar",type=int,default=5,help="lenet K_PAR (capped at P+1 when --line-buf 0, like the RTL)")
ap.add_argument("--c1-kpar",type=int)
ap.add_argument("--c2-kpar",type=int)
ap.add_argument("--c3-kpar",type=int)
ap.add_argument("--line-buf",type=int,choices=(0,1),default=1,help="lenet LINE_BUF")
ap.add_argument("--seed",type=int,help="random k-dependent weights and input")
ap.add_argument("--weight-bits",type=int,choices=range(2,9),help="signed random weight width; omit for historical -2..2 fixture")
ap.add_argument("--input-variant",type=int,default=0,
                help="alternate deterministic image while keeping the same weights")
args=ap.parse_args()
MEM=args.outdir
MEM.mkdir(parents=True, exist_ok=True)
WEIGHT_BITS=args.weight_bits
if WEIGHT_BITS and args.seed is None: ap.error("--weight-bits requires --seed")
P = args.p
KP = args.kpar if args.line_buf else min(args.kpar, P+1)
KP_BY_LAYER = {name: value for name, value in
               (("c1", args.c1_kpar), ("c2", args.c2_kpar), ("c3", args.c3_kpar))
               if value is not None}
if args.seed is not None: RNG = random.Random(args.seed)
image = input_image(args)
(MEM / "tb_lenet_input.hex").write_text("\n".join(
    pack(image[b:b+P] + [0]*(P-len(image[b:b+P])), 8) for b in range(0,len(image),P)) + "\n")

c1w=make_weights("c1",25,6,1,5); c1b=make_bias("c1",6,1)
c2w=make_weights("c2",150,16,2,30); c2b=make_bias("c2",16,2)
c3w=make_weights("c3",400,120,3,80); c3b=make_bias("c3",120,3)
f1w=make_weights("fc1",120,84,4); f1b=make_bias("fc1",84,4)
f2w=make_weights("fc2",84,10,5); f2b=make_bias("fc2",10,5)

x,h,w=(*conv(image,32,32,1,6,5,c1w,c1b),)
x,h,w=pool(x,h,w,6)
write_map("pool1",x,h,w,6)
x,h,w=(*conv(x,h,w,6,16,5,c2w,c2b),)
x,h,w=pool(x,h,w,16)
write_map("pool2",x,h,w,16)
x,h,w=(*conv(x,h,w,16,120,5,c3w,c3b),)
fc1=fc(x,84,f1w,f1b,True)
logits=fc(fc1,10,f2w,f2b,False)
logit_rows=[]
for base in range(0,len(logits),P):
    row=logits[base:base+P]
    logit_rows.append(pack(row+[0]*(P-len(row)),32))
(MEM / "tb_lenet_expected_logits.hex").write_text("\n".join(logit_rows)+"\n")
(MEM / "tb_lenet_expected_class.txt").write_text(str(max(range(10),key=logits.__getitem__))+"\n")
print("logits:", " ".join(map(str,logits)))
