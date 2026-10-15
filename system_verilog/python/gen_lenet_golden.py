#!/usr/bin/env python3
"""Generate deterministic P=16 LeNet memories and final-logit golden data."""
from pathlib import Path
import argparse

MEM = Path(__file__).resolve().parents[1] / "mem"
MEM.mkdir(exist_ok=True)
P = 16

def pack(values, bits):
    mask = (1 << bits) - 1
    word = sum((int(v) & mask) << (i * bits) for i, v in enumerate(values))
    return f"{word:0{P*bits//4}x}"

def sat_relu(x):
    return max(0, max(-128, min(127, x)))

def make_weights(name, kdim, out_c, seed):
    # Layout consumed by convLayer/mlp_core: output-group, reduction index, lane.
    rows = []
    matrix = [[0] * out_c for _ in range(kdim)]
    for k in range(kdim):
        for oc in range(out_c):
            matrix[k][oc] = ((k * 3 + oc * 5 + seed) % 3) - 1
    for group in range((out_c + P - 1) // P):
        for k in range(kdim):
            rows.append([matrix[k][group*P+l] if group*P+l < out_c else 0 for l in range(P)])
    text = "\n".join(pack(r, 8) for r in rows) + "\n"
    (MEM / f"{name}_weights_p{P}.hex").write_text(text)
    (MEM / f"tb_{name}_weights.hex").write_text(text)
    return matrix

def make_bias(name, out_c, seed):
    values = [((i * 7 + seed) % 9) - 4 for i in range(out_c)]
    rows = []
    for base in range(0, out_c, P): rows.append(values[base:base+P] + [0] * (P-len(values[base:base+P])))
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
    print("using deterministic offline input (pass --mnist-root to use MNIST)")
    return [((i*3) % 17)-8 for i in range(32*32)]

ap=argparse.ArgumentParser()
ap.add_argument("--p",type=int,default=16)
ap.add_argument("--mnist-root",type=Path)
ap.add_argument("--index",type=int,default=0)
ap.add_argument("--download",action="store_true")
args=ap.parse_args()
P = args.p
image = input_image(args)
(MEM / "tb_lenet_input.hex").write_text("\n".join(
    pack(image[b:b+P] + [0]*(P-len(image[b:b+P])), 8) for b in range(0,len(image),P)) + "\n")

c1w=make_weights("c1",25,6,1); c1b=make_bias("c1",6,1)
c2w=make_weights("c2",150,16,2); c2b=make_bias("c2",16,2)
c3w=make_weights("c3",400,120,3); c3b=make_bias("c3",120,3)
f1w=make_weights("fc1",120,84,4); f1b=make_bias("fc1",84,4)
f2w=make_weights("fc2",84,10,5); f2b=make_bias("fc2",10,5)

x,h,w=(*conv(image,32,32,1,6,5,c1w,c1b),)
x,h,w=pool(x,h,w,6)
x,h,w=(*conv(x,h,w,6,16,5,c2w,c2b),)
x,h,w=pool(x,h,w,16)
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
