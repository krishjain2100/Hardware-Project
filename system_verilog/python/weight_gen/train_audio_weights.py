#!/usr/bin/env python3
"""Train/export the exact AudioCNN using integer-forward STE quantization.

Eight real command classes; reserved logits 8/9 remain untrained classes.
Split by speaker (filename prefix before _nohash_) to prevent speaker leakage.
"""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train_weights import weight_q, bias_q, activation_q

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'preProcess'))
from preprocess_audio import preprocess
CLASSES = ['yes', 'no', 'up', 'down', 'left', 'right', 'go', 'stop']
SHIFTS = {'c1': 1, 'c2': 3, 'fc1': 5}

class AudioRTL(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 8, 3)
        self.c2 = nn.Conv2d(8, 16, 3)
        self.fc1 = nn.Linear(2944, 64)
        self.fc2 = nn.Linear(64, 10)
        for layer in (self.c1, self.c2, self.fc1, self.fc2):
            nn.init.normal_(layer.weight, std=.7)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = x.float().unsqueeze(1)
        for name in ('c1', 'c2'):
            layer = getattr(self, name)
            x = F.max_pool2d(activation_q(F.conv2d(x, weight_q(layer.weight), bias_q(layer.bias)), SHIFTS[name]), 2)
        # RTL flattens HWC, whereas PyTorch convolution outputs NCHW.
        x = x.permute(0, 2, 3, 1).reshape(-1, 2944)
        x = activation_q(F.linear(x, weight_q(self.fc1.weight), bias_q(self.fc1.bias)), SHIFTS['fc1'])
        return F.linear(x, weight_q(self.fc2.weight), bias_q(self.fc2.bias))

def data(cache):
    if cache.exists():
        return np.load(cache)
    archive = ROOT / 'preProcess/mini_speech_commands.zip'
    if not archive.exists():
        raise FileNotFoundError('Run python3 system_verilog/preProcess/fetch_speech_commands.py first')
    samples = ROOT / 'data/audio_speech_commands'
    xs, ys, splits, paths = [], [], [], []
    with zipfile.ZipFile(archive) as z:
        for label, name in enumerate(CLASSES):
            files = sorted(n for n in z.namelist() if n.startswith('mini_speech_commands/'+name+'/') and n.endswith('.wav'))
            for item in files:
                target = samples / name / Path(item).name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists(): target.write_bytes(z.read(item))
                speaker = target.name.split('_nohash_')[0]
                split = int(hashlib.sha256(speaker.encode()).hexdigest()[:8], 16) % 10
                xs.append(preprocess(target)); ys.append(label)
                splits.append(0 if split < 8 else 1 if split == 8 else 2)
                paths.append(str(target.relative_to(ROOT)))
            print(f'preprocessed {name}: {len(files)}', flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=np.array(xs), y=np.array(ys), split=np.array(splits), paths=np.array(paths))
    return np.load(cache)

def evaluate(model, loader):
    model.eval(); correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += int((model(x).argmax(1) == y).sum()); total += len(y)
    return correct, total

def export(model, outdir):
    arrays = {}
    for name in ('c1', 'c2', 'fc1', 'fc2'):
        layer = getattr(model, name)
        w = torch.round(layer.weight.detach()).clamp(-128, 127).to(torch.int8).numpy()
        if w.ndim == 4: w = w.transpose(2, 3, 1, 0)
        arrays[name+'w'] = w
        arrays[name+'b'] = torch.round(layer.bias.detach()).to(torch.int32).numpy()
    arrays['shifts'] = np.array([SHIFTS[k] for k in ('c1','c2','fc1')])
    np.savez(outdir/'weights.npz', **arrays)
    return {k: {'count': int(v.size), 'zeros': int((v==0).sum()), 'min': int(v.min()), 'max': int(v.max())} for k,v in arrays.items() if k.endswith('w')}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=.003)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--outdir', type=Path, default=ROOT/'mem/audio/trained')
    ap.add_argument('--checkpoint', type=Path)
    args = ap.parse_args()
    torch.set_num_threads(4); torch.manual_seed(args.seed)
    arrays = data(ROOT/'data/audio_speech_commands/features_v1.npz')
    loaders=[]
    for split in range(3):
        select = arrays['split']==split
        ds = torch.utils.data.TensorDataset(torch.from_numpy(arrays['x'][select]), torch.from_numpy(arrays['y'][select]).long())
        loaders.append(torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=split==0))
    print('train/validation/test:', [len(l.dataset) for l in loaders], flush=True)
    model=AudioRTL(); args.outdir.mkdir(parents=True, exist_ok=True)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    else:
        optim=torch.optim.Adam(model.parameters(), lr=args.lr)
        best=-1; history=[]
        for epoch in range(args.epochs):
            model.train(); total_loss=0
            for x,y in loaders[0]:
                optim.zero_grad(set_to_none=True)
                loss=F.cross_entropy(model(x)/32, y)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 100)
                optim.step(); total_loss+=float(loss.detach())*len(y)
            correct,total=evaluate(model, loaders[1])
            row={'epoch':epoch+1, 'loss':total_loss/len(loaders[0].dataset), 'validation_accuracy':correct/total}
            history.append(row); print(json.dumps(row), flush=True)
            if correct>best:
                best=correct; torch.save(model.state_dict(), args.outdir/'checkpoint.pt')
            (args.outdir/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        model.load_state_dict(torch.load(args.outdir/'checkpoint.pt', weights_only=True))
    correct,total=evaluate(model, loaders[2])
    stats=export(model,args.outdir)
    metrics={'test_accuracy':correct/total, 'test_correct':correct, 'test_samples':total,
             'training_samples':len(loaders[0].dataset), 'validation_samples':len(loaders[1].dataset),
             'epochs':args.epochs if not args.checkpoint else None,'seed':args.seed,
             'classes':CLASSES, 'reserved_classes':[8,9], 'shifts':SHIFTS,
             'split':'SHA256(speaker) first 8 hex digits modulo 10: 0..7 train, 8 validation, 9 test',
             'checkpoint_selection':'highest validation correct count, first tie', 'layers':stats}
    (args.outdir/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__': main()
