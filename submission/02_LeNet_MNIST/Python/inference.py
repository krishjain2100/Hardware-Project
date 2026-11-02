from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'common/Python'))
from memory import read, matrix, check
import numpy as np
import lenet_model as model

def main():
    mem=Path(__file__).resolve().parents[1]/'HDL/mem/p8_k5_8_3'
    model.ROM=mem
    images=read(mem/'lenet_input.hex',8).reshape(4,32,32,1)
    outputs=[model.forward(x) for x in images]
    gold=[model.packed_map(mem/'lenet_pool1.hex',14,14,6),model.packed_map(mem/'lenet_pool2.hex',5,5,16),read(mem/'lenet_c3.hex').reshape(4,120),read(mem/'lenet_fc1.hex').reshape(4,84),read(mem/'lenet_logits.hex',bits=32).reshape(4,10)]
    for i,name in enumerate(('pool1','pool2','c3','fc1','logits')):check([o[i] for o in outputs],gold[i],name)
    preds=np.argmax(gold[-1],axis=1)
    check(preds,read(mem/'lenet_pred.hex'),'prediction')
    print('PASS Python LeNet: all intermediate maps and logits; digits',preds.tolist())
if __name__ == '__main__':main()
