from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'common/Python'))
from memory import read, matrix, check
import numpy as np
import lenet_model as model

def main():
    base=Path(__file__).resolve().parents[1]/'HDL/mem'
    for p,a,b,c in [(4,8,8,8),(8,8,8,8),(16,8,8,8),(8,5,8,3),(8,5,8,2)]:
        mem=base/f'p{p}_k{a}_{b}_{c}'
        model.ROM=mem;model.P=p;model.FACTORS=dict(zip(('c1','c2','c3'),(a,b,c)))
        images=read(mem/'tb_stream_input.hex',p).reshape(4,32,32,1)
        outputs=[model.forward(x,(0,0,0,0)) for x in images]
        check([o[0] for o in outputs],model.packed_map(mem/'tb_stream_pool1.hex',14,14,6),'pool1')
        check([o[1] for o in outputs],model.packed_map(mem/'tb_stream_pool2.hex',5,5,16),'pool2')
        check([o[-1] for o in outputs],read(mem/'tb_stream_logits.hex',p,32).reshape(4,-1)[:,:10],'logits')
        print('PASS Python sweep',mem.name, 'all four images')
if __name__ == '__main__':main()
