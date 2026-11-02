from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'common/Python'))
from memory import read, matrix, check
import numpy as np
import torch
from model import integer_reference, SHIFTS, SAMPLES
from preprocess_audio import preprocess

def main():
    torch.set_num_threads(1)
    workload=Path(__file__).resolve().parents[1]
    mem=workload/'HDL/mem/p8'
    weights={'shifts':np.array(SHIFTS)}
    for i in range(9):
        shape=(64,1,10,4) if i==0 else (64,1,3,3) if i%2 else (64,64,1,1)
        weights[f'w{i}']=read(mem/f'audio_w{i}.hex').reshape(shape)
        weights[f'b{i}']=read(mem/f'audio_b{i}.hex',bits=32)
    weights['wf']=read(mem/'audio_wf.hex').reshape(12,64)
    weights['bf']=read(mem/'audio_bf.hex',bits=32)
    inputs=read(mem/'audio_input.hex',8).reshape(4,496)[:,:490].reshape(4,49,10)
    logits=[];features=[];gaps=[]
    for i,sample in enumerate(SAMPLES):
        x=preprocess(workload/sample)
        check(x,inputs[i],f'MFCC sample {i}')
        f,g,l=integer_reference(x,weights)
        features.append(f[-1]);gaps.append(g);logits.append(l)
    check(features,read(mem/'audio_final_feature.hex',8).reshape(4,25,5,64),'final features')
    check(gaps,read(mem/'audio_gap.hex',8).reshape(4,64),'GAP')
    check(logits,read(mem/'audio_expected.hex',8,32).reshape(4,16)[:,:12],'logits')
    print('PASS Python DS-CNN-S: WAV preprocessing, features, GAP, logits; classes',np.argmax(logits,axis=1).tolist())
if __name__ == '__main__':main()
