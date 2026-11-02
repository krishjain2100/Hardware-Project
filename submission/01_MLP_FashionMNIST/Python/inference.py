from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'common/Python'))
from memory import read, matrix, check
import numpy as np
from model import forward, QUANT

def main():
    mem = Path(__file__).resolve().parents[1] / 'HDL/mem/p16'
    quant = QUANT
    dims = [(784,256),(256,128),(128,10)]
    weights = [matrix(mem/f'l{i}_w_p16.hex', k,n,16)[0] for i,(k,n) in enumerate(dims)]
    biases = [read(mem/f'l{i}_b_p16.hex',16,32)[:n] for i,(_,n) in enumerate(dims)]
    x = read(mem/'net_img.hex').reshape(4,784)
    values = forward(x, weights, biases, quant)
    for name, actual, bits in zip(('h1','h2','logits'),values,(8,8,32)):
        check(actual, read(mem/f'net_{name}.hex',bits=bits).reshape(actual.shape),name)
    check(np.argmax(values[-1],axis=1),read(mem/'net_pred.hex'),'prediction')
    print('PASS Python MLP: hidden layers and all logits; classes',np.argmax(values[-1],axis=1).tolist())
if __name__ == '__main__': main()
