from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'common/Python'))
from memory import read, matrix, check
import numpy as np
import subprocess
import lenet_model as model

def main():
    # Run the five model definitions, then independently check the wrapper-specific LeNet fixture.
    for folder in ('01_MLP_FashionMNIST','02_LeNet_MNIST','03_DSCNN_SpeechCommands','04_BERT_SST2','05_GPT_TinyStories'):
        subprocess.run([sys.executable,str(ROOT/folder/'Python/inference.py')],check=True)
    mem=Path(__file__).resolve().parents[1]/'HDL/mem/lenet_p8_k5'
    model.ROM=mem;model.P=8;model.FACTORS={'c1':5,'c2':5,'c3':5}
    x=read(mem/'tb_lenet_input.hex',8).reshape(32,32,1)
    logits=model.forward(x,(0,0,0,0))[-1]
    check(logits,read(mem/'tb_lenet_expected_logits.hex',8,32)[:10],'wrapper LeNet logits')
    print('PASS Python unified model references and wrapper LeNet fixture')
if __name__ == '__main__':main()
