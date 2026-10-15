#!/usr/bin/env python3
"""Generate deterministic audioCNN weights, one WAV/input vector, and golden logits."""
from pathlib import Path
import argparse,sys,wave
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; MEM=ROOT/"mem"; SAMPLE=ROOT/"preProcess"/"samples"
sys.path.insert(0,str(ROOT/"preProcess")); from preprocess_audio import preprocess,write_packed_hex,SR
ap=argparse.ArgumentParser(description="Generate packed audioCNN vectors")
ap.add_argument("wav",nargs="?",help="WAV to evaluate; default is the generated offline sample")
ap.add_argument("-p","--parallelism",type=int,default=16,dest="p")
args=ap.parse_args()
P=args.p
if P<2:
    ap.error("P must be at least 2")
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
def packed_weights(path,w):
    # w is [out,in]; ROM order is output group, then input, lane.
    lines=[]
    for g in range((w.shape[0]+P-1)//P):
      for k in range(w.shape[1]):
        word=0
        for lane in range(P):
          n=g*P+lane
          if n<w.shape[0]: word|=(int(w[n,k])&255)<<(8*lane)
        lines.append(f"{word:0{2*P}x}")
    path.write_text("\n".join(lines)+"\n")
def conv_weights(path,w): packed_weights(path,w.transpose(3,0,1,2).reshape(w.shape[3],-1))
def biases(path,b):
    lines=[]
    for g in range((len(b)+P-1)//P):
      word=0
      for lane in range(P):
        n=g*P+lane
        if n<len(b): word|=(int(b[n])&0xffffffff)<<(32*lane)
      lines.append(f"{word:0{8*P}x}")
    path.write_text("\n".join(lines)+"\n")

MEM.mkdir(exist_ok=True)
if args.wav:
    wav=Path(args.wav)
else:
    wav=SAMPLE/"synthetic_command.wav"; sample_wav(wav)
x=preprocess(wav)[:,:,None]; write_packed_hex(x,MEM/"audio_input.hex",P)
c1w=sparse((3,3,1,8)); c1b=rng.integers(-2,3,8,dtype=np.int32)
c2w=sparse((3,3,8,16)); c2b=rng.integers(-2,3,16,dtype=np.int32)
f1w=sparse((64,8*23*16)); f1b=rng.integers(-8,9,64,dtype=np.int32)
f2w=sparse((10,64)); f2b=rng.integers(-8,9,10,dtype=np.int32)
z=pool(conv(x,c1w,c1b)); z=pool(conv(z,c2w,c2b)); flat=z.reshape(-1)
h,_=fc(flat,f1w,f1b,True); _,logits=fc(h,f2w,f2b,False)
for name,w in (("audio_c1_weights.hex",c1w),("audio_c2_weights.hex",c2w)):
    conv_weights(MEM/name,w)
for name,w in (("audio_fc1_weights.hex",f1w),("audio_fc2_weights.hex",f2w)):
    packed_weights(MEM/name,w)
for name,b in (("audio_c1_bias.hex",c1b),("audio_c2_bias.hex",c2b),("audio_fc1_bias.hex",f1b),("audio_fc2_bias.hex",f2b)):
    biases(MEM/name,b)
rows=[]
for base in range(0,len(logits),P):
    chunk=logits[base:base+P]; word=sum((int(v)&0xffffffff)<<(32*i) for i,v in enumerate(chunk))
    rows.append(f"{word:0{8*P}x}")
(MEM/"audio_expected.hex").write_text("\n".join(rows)+"\n")
np.savez(MEM/"audio_reference.npz",input=x,logits=logits)
print("P",P); print("sample",wav); print("golden logits",logits.tolist()); print("class",int(np.argmax(logits)))
