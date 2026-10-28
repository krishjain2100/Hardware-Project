#!/usr/bin/env python3
"""Compare logits written by tb_audio_cnn with the Python golden reference."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]; ref=np.load(root/"mem"/"audio"/"audio_reference.npz")["logits"]
rtl=np.loadtxt(root/"mem"/"audio"/"audio_rtl_logits.txt",dtype=np.int64,ndmin=1)
if rtl.shape!=ref.shape or not np.array_equal(rtl,ref):
    raise SystemExit(f"FAIL\nPython: {ref.tolist()}\nRTL:    {rtl.tolist()}")
print("PASS Python == RTL",rtl.tolist(),"class",int(rtl.argmax()))
