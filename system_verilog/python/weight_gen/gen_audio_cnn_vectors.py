#!/usr/bin/env python3
"""Generate deterministic audioCNN weights, one WAV/input vector, and golden logits."""
from pathlib import Path
import argparse,sys,wave
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; MEM=ROOT/"mem"/"audio"; SAMPLE=ROOT/"preProcess"/"samples"
sys.path.insert(0,str(ROOT/"preProcess")); from preprocess_audio import preprocess,write_packed_hex,SR
ap=argparse.ArgumentParser(description="Generate packed audioCNN vectors")
ap.add_argument("wav",nargs="?",help="WAV to evaluate; default is the generated offline sample")
ap.add_argument("-p","--parallelism",type=int,default=16,dest="p")
ap.add_argument("--c1-kpar",type=int,default=3)
ap.add_argument("--c2-kpar",type=int,default=3)
args=ap.parse_args()
P=args.p
if P<1:
    ap.error("P must be at least 1")
rng=np.random.default_rng(8085)

def sample_wav(path):
    t=np.arange(SR)/SR; x=.42*np.sin(2*np.pi*440*t)+.18*np.sin(2*np.pi*880*t)
    x*=np.minimum(1,np.arange(SR)/800)*np.minimum(1,np.arange(SR)[::-1]/800)
    pcm=np.rint(np.clip(x,-1,1)*32767).astype("<i2")
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),"wb") as f: f.setnchannels(1);f.setsampwidth(2);f.setframerate(SR);f.writeframes(pcm.tobytes())

def sat8(x): return np.clip(x,-128,127).astype(np.int8)
def conv(x,w,b):
    h,wid,ic=x.shape; k=w.shape[0]; oc=w.shape[3]; y=np.empty((h-k+1,wid-k+1,oc),np.int8)
    for iy in range(y.shape[0]):
      for ix in range(y.shape[1]): y[iy,ix]=sat8(np.tensordot(x[iy:iy+k,ix:ix+k].astype(np.int32),w.astype(np.int32),axes=((0,1,2),(0,1,2)))+b)
    return np.maximum(y,0).astype(np.int8)
def pool(x):
    oh,ow=x.shape[0]//2,x.shape[1]//2; return np.maximum.reduce([x[0:2*oh:2,0:2*ow:2],x[0:2*oh:2,1:2*ow:2],x[1:2*oh:2,0:2*ow:2],x[1:2*oh:2,1:2*ow:2]])
def fc(x,w,b,relu):
    raw=w.astype(np.int32)@x.astype(np.int32)+b
    return (np.maximum(sat8(raw),0) if relu else sat8(raw)),raw
def sparse(shape):
    a=rng.integers(-1,2,size=shape,dtype=np.int8); a[rng.random(shape)<.72]=0; return a
def packed_weights(path,w,lanes):
    # w is [out,in]; ROM order is output group, then input, lane.
    lines=[]
    for g in range((w.shape[0]+lanes-1)//lanes):
      for k in range(w.shape[1]):
        word=0
        for lane in range(lanes):
          n=g*lanes+lane
          if n<w.shape[0]: word|=(int(w[n,k])&255)<<(8*lane)
        lines.append(f"{word:0{2*lanes}x}")
    path.write_text("\n".join(lines)+"\n")
def conv_weights(path,w,kpar,lanes):
    # Match convLayer's kernel-row chunk layout: each ROM word has K_PAR
    # adjacent HWC terms, with zero padding only at a kernel-row tail.
    kernel,_,ic,oc=w.shape; terms=kernel*ic
    chunks=(terms+kpar-1)//kpar
    lines=[]
    for g in range((oc+lanes-1)//lanes):
      for ky in range(kernel):
        for ch in range(chunks):
          word=0
          for i in range(kpar):
            t=ch*kpar+i
            for lane in range(lanes):
              o=g*lanes+lane
              if t<terms and o<oc:
                value=int(w[ky,t//ic,t%ic,o])&255
                word |= value << (8*(i*lanes+lane))
          lines.append(f"{word:0{2*kpar*lanes}x}")
    path.write_text("\n".join(lines)+"\n")
def biases(path,b,lanes):
    lines=[]
    for g in range((len(b)+lanes-1)//lanes):
      word=0
      for lane in range(lanes):
        n=g*lanes+lane
        if n<len(b): word|=(int(b[n])&0xffffffff)<<(32*lane)
      lines.append(f"{word:0{8*lanes}x}")
    path.write_text("\n".join(lines)+"\n")

MEM.mkdir(parents=True,exist_ok=True)
if args.wav:
    wav=Path(args.wav)
else:
    wav=SAMPLE/"synthetic_command.wav"; sample_wav(wav)
x=preprocess(wav)[:,:,None]; write_packed_hex(x,MEM/"audio_input.hex",P)
c1w=sparse((3,3,1,8)); c1b=rng.integers(-2,3,8,dtype=np.int32)
c2w=sparse((3,3,8,16)); c2b=rng.integers(-2,3,16,dtype=np.int32)
f1w=sparse((64,8*23*16)); f1b=rng.integers(-8,9,64,dtype=np.int32)
f2w=sparse((10,64)); f2b=rng.integers(-8,9,10,dtype=np.int32)
p1=pool(conv(x,c1w,c1b)); p2=pool(conv(p1,c2w,c2b)); flat=p2.reshape(-1)
def pooled_hex(path,arr,lanes):
    h,w,c=arr.shape
    lines=[]
    for y in range(h):
      for x0 in range(w):
        for g in range((c+lanes-1)//lanes):
          word=0
          for lane in range(lanes):
            ch=g*lanes+lane
            if ch<c: word|=(int(arr[y,x0,ch])&255)<<(8*lane)
          lines.append(f"{word:0{2*lanes}x}")
    path.write_text("\n".join(lines)+"\n")
h,_=fc(flat,f1w,f1b,True); _,logits=fc(h,f2w,f2b,False)
pc1=min(P,8);pc2=min(P,16);pf1=min(P,64);pf2=min(P,10)
pooled_hex(MEM/"audio_pool1_expected.hex",p1,pc1)
pooled_hex(MEM/"audio_pool2_expected.hex",p2,pc2)
for name,w,kpar,lanes in (("audio_c1_weights.hex",c1w,args.c1_kpar,pc1),
                          ("audio_c2_weights.hex",c2w,args.c2_kpar,pc2)):
    conv_weights(MEM/name,w,kpar,lanes)
for name,w,lanes in (("audio_fc1_weights.hex",f1w,pf1),("audio_fc2_weights.hex",f2w,pf2)):
    packed_weights(MEM/name,w,lanes)
for name,b,lanes in (("audio_c1_bias.hex",c1b,pc1),("audio_c2_bias.hex",c2b,pc2),
                     ("audio_fc1_bias.hex",f1b,pf1),("audio_fc2_bias.hex",f2b,pf2)):
    biases(MEM/name,b,lanes)
rows=[]
for base in range(0,len(logits),P):
    chunk=logits[base:base+P]; word=sum((int(v)&0xffffffff)<<(32*i) for i,v in enumerate(chunk))
    rows.append(f"{word:0{8*P}x}")
(MEM/"audio_expected.hex").write_text("\n".join(rows)+"\n")
np.savez(MEM/"audio_reference.npz",input=x,pool1=p1,pool2=p2,logits=logits)
print("P",P); print("sample",wav); print("golden logits",logits.tolist()); print("class",int(np.argmax(logits)))
