#!/usr/bin/env python3
"""Diagnostic comparisons only; never replace submitted weights or main metrics."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
import evaluate_submitted_gpt as e

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();out=a.out
 torch.set_num_threads(1)
 mem=e.ROOT/'submission/05_GPT_TinyStories/HDL/mem/p16'
 q={k:np.array(v) for k,v in e.load(mem,512).items()};q['W_lm']=e.matrix(mem/'w_lm.mem',64,512,16)[0];q['b_lm']=e.read(mem/'b_lm.mem',bits=32)
 m=e.training.TinyStoriesGPT();sd=m.state_dict()
 put=lambda key,x:sd.__setitem__(key,torch.tensor(x,dtype=torch.float32))
 put('token_embed.weight',q['token_embed']/16);put('pos_embed.weight',q['pos_embed']/16)
 put('embed_ln.weight',q['embed_ln_gamma']/16);put('embed_ln.bias',q['embed_ln_beta']/4096)
 for i in range(2):
  for letter in ['q','k','v']:
   for h in range(4):put(f'layers.{i}.attn.{letter}_heads.{h}.weight',q['W'+letter][i,h].T/32)
  put(f'layers.{i}.attn.wo.weight',q['Wo'][i].T/32)
  for n in [1,2]:
   put(f'layers.{i}.ln{n}.weight',q[f'ln{n}_gamma'][i]/16);put(f'layers.{i}.ln{n}.bias',q[f'ln{n}_beta'][i]/4096)
   put(f'layers.{i}.fc{n}.weight',q[f'W{n}'][i].T/32);put(f'layers.{i}.fc{n}.bias',q[f'b{n}'][i]/512)
 put('lm_head.weight',q['W_lm'].T/32);put('lm_head.bias',q['b_lm']/512)
 m.load_state_dict(sd);m.eval()
 h=np.load(out/'historical_outputs.npz');oldfp=h['fp_logits'];oldint=h['old_int8_logits'];y=h['targets'];masked=oldfp.copy();masked[:,:,[0,1,2]]=-1e20
 fair={'original_fp32':e.metrics(oldfp,y),'fp32_same_suppression_as_int8':e.metrics(masked,y),'old_int8':e.metrics(oldint,y),'original_gap_pp':float(((oldfp.argmax(-1)==y).mean()-(oldint.argmax(-1)==y).mean())*100),'same_policy_gap_pp':float(((masked.argmax(-1)==y).mean()-(oldint.argmax(-1)==y).mean())*100),'fp32_correct_unknown_targets':int(((oldfp.argmax(-1)==y)&(y==1)).sum())}
 d=np.load(out/'submitted_outputs.npz');x=d['inputs'];y=d['targets'];zi=d['logits']
 with torch.inference_mode():zf=m(torch.tensor(x)).numpy()
 # Raw INT32 logits represent real logits at scale 16*32=512.
 # Historical INT8 perplexity incorrectly softmaxed unscaled integer values.
 def loss(z,y):
  z=torch.tensor(z,dtype=torch.float64).reshape(-1,512);y=torch.tensor(y).reshape(-1)
  v=torch.nn.functional.cross_entropy(z,y,reduction='none').numpy();known=y.numpy()!=1
  return {'cross_entropy_all':float(v.mean()),'cross_entropy_known_targets':float(v[known].mean()),'perplexity_known_targets':float(np.exp(v[known].mean())),'note':'all-target perplexity is dominated by deliberately suppressed UNK, so not a model-quality summary'}
 results={'historical_output_policy_audit':fair,'submitted_weight_float_diagnostic':{'definition':'Float arithmetic using DEQUANTIZED submitted integer weights, NOT the original trained FP32 checkpoint; retains identical special-token output suppression','float':e.metrics(zf,y),'int8':e.metrics(zi,y),'float_minus_int8_accuracy_pp':float(((zf.argmax(-1)==y).mean()-(zi.argmax(-1)==y).mean())*100),'prediction_disagreements':int((zf.argmax(-1)!=zi.argmax(-1)).sum()),'float_loss':loss(zf,y),'int8_loss_after_dividing_logits_by_512':loss(zi/512,y)}}
 # Cluster-bootstrap over stories: one sample/window per independent story.
 rng=np.random.default_rng(861);per=(zi.argmax(-1)==y).mean(-1);boot=per[rng.integers(0,len(per),(10000,len(per)))].mean(-1)
 results['submitted_top1_story_bootstrap_95pct_interval']=np.quantile(boot,[.025,.975]).tolist()
 # Baselines with the same PAD/UNK/BOS exclusion as the submitted generator.
 import collections
 tok=e.training.TinyStoriesTokenizer();tok.load(str(e.ROOT/'demo_transformer/mem/gpt/vocab.json'))
 train=tok.encode((e.ROOT/'system_verilog/data/tinystories/TinyStories-subset.txt').read_text())
 counts=collections.Counter(t for t in train if t not in (0,1,2));uni=counts.most_common(1)[0][0]
 big=collections.defaultdict(collections.Counter)
 for aa,bb in zip(train,train[1:]):
  if bb not in (0,1,2):big[aa][bb]+=1
 bp=np.array([[big[int(aa)].most_common(1)[0][0] if big[int(aa)] else uni for aa in row] for row in x])
 results['same_output_policy_baselines']={'unigram_token':tok.id2word[uni],'unigram_accuracy':float((y==uni).mean()),'bigram_accuracy':float((y==bp).mean()),'bigram_known_target_accuracy':float((y[y!=1]==bp[y!=1]).mean()),'source':'original training text; suppress PAD/UNK/BOS exactly as model does'}

 e.dump(out/'diagnostics.json',results)
 print(json.dumps(results,indent=2))
if __name__=='__main__':main()
