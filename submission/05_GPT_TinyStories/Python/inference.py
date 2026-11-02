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
    q=load(mem,512)
    tokens=read(mem/'prompt_tokens.mem',bits=16).tolist()[:6]
    w=matrix(mem/'w_lm.mem',64,512,16)[0]
    b=read(mem/'b_lm.mem',bits=32)
    while len(tokens)<11:
        x=layers(embed(tokens+[0]*(32-len(tokens)),q,model),q,model)
        logits=np.asarray(x[len(tokens)-1])@w+b
        tokens.append(int(np.argmax(logits)))
    check(tokens,read(mem/'expected_tokens.mem',bits=16)[:11],'generated tokens')
    print('PASS Python GPT: all prompt/generated token IDs',tokens)
if __name__ == '__main__':main()
