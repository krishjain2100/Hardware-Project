#!/usr/bin/env python3
"""Create deterministic packed int8 demonstration parameters for cnn.sv."""
from pathlib import Path
import argparse, random
# (reduction size K, output channels N) for classic LeNet-5:
# C1: 5*5*1 -> 6, C2: 5*5*6 -> 16, C3: 5*5*16 -> 120,
# followed by fully connected 120 -> 84 -> 10.
LAYERS=[(25,6),(150,16),(400,120),(120,84),(84,10)]
def hx(x): return f"{x&255:02x}"
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--p",type=int,default=4)
    ap.add_argument("--seed",type=int,default=8085); ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[2]/"mem"/"lenet")
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True); rng=random.Random(a.seed); rows=[]
    for k,n in LAYERS:
        w=[[rng.randint(-2,2) for _ in range(n)] for _ in range(k)]
        for g in range((n+a.p-1)//a.p):
            for x in range(k):
                lanes=[w[x][g*a.p+i] if g*a.p+i<n else 0 for i in range(a.p)]
                rows.append("".join(hx(v) for v in reversed(lanes)))
    (a.out/f"cnn_weights_p{a.p}.hex").write_text("\n".join(rows)+"\n")
    (a.out/"cnn_bias.hex").write_text("00000000\n"*236)
    print(f"wrote {len(rows)} packed rows and 236 biases")
if __name__=="__main__": main()
