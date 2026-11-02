from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'common/Python'))
from memory import read, matrix, check
import numpy as np
import model
from transformer_memory import load,embed,layers

def main():
    mem=Path(__file__).resolve().parents[1]/'HDL/mem/p16'
    q=load(mem,2048)
    tokens=read(mem/'input_tokens.mem',bits=16).tolist()
    cls=layers(embed(tokens,q,model),q,model,bert=True)[0]
    check(cls,read(mem/'expected_cls_vec.mem'),'CLS vector')
    # Classifier scalar ROM order is class, input dimension.
    weights=read(mem/'w_cls.mem').reshape(2,64).T
    logits=np.array(cls)@weights+read(mem/'b_cls.mem',bits=32)
    check(logits,read(mem/'expected_logits.mem',bits=32),'sentiment logits')
    print('PASS Python BERT: CLS and logits',logits.tolist(),'class',int(np.argmax(logits)))
if __name__ == '__main__':main()
