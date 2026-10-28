#!/usr/bin/env python3
"""Convert a mono WAV file into the 40x100 signed-int8 log-mel input used by audioCNN."""
from pathlib import Path
import argparse, wave
import numpy as np

SR, N_FFT, HOP, N_MELS, FRAMES = 16000, 400, 160, 40, 100

def read_wav(path):
    with wave.open(str(path), "rb") as f:
        if f.getnchannels()!=1 or f.getsampwidth()!=2:
            raise ValueError("expected mono 16-bit PCM WAV")
        sr=f.getframerate(); x=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
    if sr!=SR:
        old=np.arange(len(x))/sr; new=np.arange(round(len(x)*SR/sr))/SR
        x=np.interp(new,old,x).astype(np.float32)
    x=np.pad(x[:SR],(0,max(0,SR-len(x))))
    return x

def hz_to_mel(x): return 2595*np.log10(1+x/700)
def mel_to_hz(x): return 700*(10**(x/2595)-1)

def mel_bank():
    hz=mel_to_hz(np.linspace(hz_to_mel(20),hz_to_mel(SR/2),N_MELS+2))
    bins=np.floor((N_FFT+1)*hz/SR).astype(int); bank=np.zeros((N_MELS,N_FFT//2+1),np.float32)
    for m in range(N_MELS):
        a,b,c=bins[m:m+3]
        for k in range(a,b): bank[m,k]=(k-a)/max(1,b-a)
        for k in range(b,c): bank[m,k]=(c-k)/max(1,c-b)
    return bank

def preprocess(path):
    x=read_wav(path); win=np.hanning(N_FFT).astype(np.float32)
    rows=[]
    for pos in range(0,len(x)-N_FFT+1,HOP):
        rows.append(np.abs(np.fft.rfft(x[pos:pos+N_FFT]*win))**2)
    spec=np.asarray(rows).T
    mel=np.log1p(mel_bank()@spec)
    mel=np.pad(mel[:,:FRAMES],((0,0),(0,max(0,FRAMES-mel.shape[1]))))
    lo,hi=np.percentile(mel,(1,99)); q=np.rint((np.clip(mel,lo,hi)-lo)*31/max(1e-9,hi-lo)).astype(np.int8)
    return q                         # HWC H=mel, W=time, C=1

def write_packed_hex(q,path,p=16):
    flat=q.reshape(-1); lines=[]
    for base in range(0,len(flat),p):
        word=0
        for lane,v in enumerate(flat[base:base+p]): word|=(int(v)&255)<<(8*lane)
        lines.append(f"{word:0{2*p}x}")
    Path(path).write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("wav"); ap.add_argument("--output",default="system_verilog/mem/audio/audio_input.hex"); ap.add_argument("--p",type=int,default=16)
    a=ap.parse_args(); q=preprocess(a.wav); Path(a.output).parent.mkdir(parents=True,exist_ok=True); write_packed_hex(q,a.output,a.p)
    print(f"wrote {a.output}: {q.shape}, range {q.min()}..{q.max()}")
