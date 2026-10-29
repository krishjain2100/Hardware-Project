#!/usr/bin/env python3
"""Pack trained or explicit synthetic AudioCNN weights and arbitrary WAV streams with integer golden tensors."""
from pathlib import Path
import argparse,sys,wave
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; MEM=ROOT/"mem"/"audio"; SAMPLE=ROOT/"preProcess"/"samples"
sys.path.insert(0,str(ROOT/"preProcess")); from preprocess_audio import preprocess,write_packed_hex,SR
def sample_wav(path):
    t=np.arange(SR)/SR; x=.42*np.sin(2*np.pi*440*t)+.18*np.sin(2*np.pi*880*t)
    x*=np.minimum(1,np.arange(SR)/800)*np.minimum(1,np.arange(SR)[::-1]/800)
    pcm=np.rint(np.clip(x,-1,1)*32767).astype("<i2")
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),"wb") as f: f.setnchannels(1);f.setsampwidth(2);f.setframerate(SR);f.writeframes(pcm.tobytes())

def sat8(x,shift=0):
    if shift: x=(x+(1<<(shift-1)))>>shift
    return np.clip(x,-128,127).astype(np.int8)
def conv(x,w,b,shift=0):
    h,wid,ic=x.shape; k=w.shape[0]; oc=w.shape[3]; y=np.empty((h-k+1,wid-k+1,oc),np.int8)
    for iy in range(y.shape[0]):
      for ix in range(y.shape[1]): y[iy,ix]=sat8(np.tensordot(x[iy:iy+k,ix:ix+k].astype(np.int32),w.astype(np.int32),axes=((0,1,2),(0,1,2)))+b,shift)
    return np.maximum(y,0).astype(np.int8)
def pool(x):
    oh,ow=x.shape[0]//2,x.shape[1]//2; return np.maximum.reduce([x[0:2*oh:2,0:2*ow:2],x[0:2*oh:2,1:2*ow:2],x[1:2*oh:2,0:2*ow:2],x[1:2*oh:2,1:2*ow:2]])
def fc(x,w,b,relu,shift=0):
    raw=w.astype(np.int32)@x.astype(np.int32)+b
    return (np.maximum(sat8(raw,shift),0) if relu else sat8(raw,shift)),raw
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

def generate(args):
    global rng
    rng=np.random.default_rng(8085)
    mem=args.outdir;mem.mkdir(parents=True,exist_ok=True);p=args.p
    if args.weights:
        with np.load(args.weights) as z: weights={k:z[k] for k in z.files}
        shifts=list(map(int,weights['shifts']))
    else:
        weights={'c1w':sparse((3,3,1,8)),'c1b':rng.integers(-2,3,8,dtype=np.int32),
                 'c2w':sparse((3,3,8,16)),'c2b':rng.integers(-2,3,16,dtype=np.int32),
                 'fc1w':sparse((64,2944)),'fc1b':rng.integers(-8,9,64,dtype=np.int32),
                 'fc2w':sparse((10,64)),'fc2b':rng.integers(-8,9,10,dtype=np.int32)}
        shifts=[0,0,0]
    pc1=min(p,8);pc2=min(p,16);pf1=min(p,64);pf2=min(p,10)
    for name,kpar,lanes in [('c1',args.c1_kpar,pc1),('c2',args.c2_kpar,pc2)]:
        conv_weights(mem/f'audio_{name}_weights.hex',weights[name+'w'],kpar,lanes)
    for name,lanes in [('fc1',pf1),('fc2',pf2)]:
        packed_weights(mem/f'audio_{name}_weights.hex',weights[name+'w'],lanes)
    for name,lanes in [('c1',pc1),('c2',pc2),('fc1',pf1),('fc2',pf2)]:
        biases(mem/f'audio_{name}_bias.hex',weights[name+'b'],lanes)
    wavs=args.wav
    if not wavs:
        wav=SAMPLE/'synthetic_command.wav';sample_wav(wav);wavs=[wav]
    outputs={name:[] for name in ['audio_input.hex','audio_pool1_expected.hex','audio_pool2_expected.hex','audio_expected.hex']}
    logits_list=[]
    for wav in wavs:
        x=preprocess(wav)[:,:,None]
        p1=pool(conv(x,weights['c1w'],weights['c1b'],shifts[0]))
        p2=pool(conv(p1,weights['c2w'],weights['c2b'],shifts[1]))
        h,_=fc(p2.reshape(-1),weights['fc1w'],weights['fc1b'],True,shifts[2])
        _,logits=fc(h,weights['fc2w'],weights['fc2b'],False)
        write_packed_hex(x,mem/'audio_input.hex',p)
        pooled_hex(mem/'audio_pool1_expected.hex',p1,pc1)
        pooled_hex(mem/'audio_pool2_expected.hex',p2,pc2)
        (mem/'audio_expected.hex').write_text(''.join(f"{sum((int(v)&0xffffffff)<<(32*i) for i,v in enumerate(logits[base:base+p])):0{8*p}x}\n" for base in range(0,10,p)))
        for name in outputs: outputs[name].append((mem/name).read_text())
        logits_list.append(logits)
        print('sample',wav,'logits',logits.tolist(),'class',int(np.argmax(logits)))
    for name,parts in outputs.items(): (mem/name).write_text(''.join(parts))
    np.savez(mem/'audio_reference.npz',logits=logits_list[0] if len(wavs)==1 else np.array(logits_list))
    import json,hashlib
    meta={'p':p,'c1_kpar':args.c1_kpar,'c2_kpar':args.c2_kpar,'shifts':shifts,
          'samples':[str(w) for w in wavs], 'weights':str(args.weights) if args.weights else 'synthetic verification fixture',
          'weight_sha256':hashlib.sha256(args.weights.read_bytes()).hexdigest() if args.weights else None}
    (mem/'vectors.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('wav',nargs='*',type=Path)
    ap.add_argument('-p','--p','--parallelism',type=int,default=16,dest='p')
    ap.add_argument('--c1-kpar',type=int,default=3)
    ap.add_argument('--c2-kpar',type=int,default=3)
    ap.add_argument('--weights',type=Path,help='trained weights.npz; omitted only for deterministic regression')
    ap.add_argument('--outdir',type=Path,default=MEM)
    args=ap.parse_args()
    if min(args.p,args.c1_kpar,args.c2_kpar)<1:ap.error('parallelism must be positive')
    generate(args)

if __name__=='__main__': main()
