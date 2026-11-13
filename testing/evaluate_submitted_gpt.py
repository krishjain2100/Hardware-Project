#!/usr/bin/env python3
"""Audit submitted GPT memories; evaluate frozen token samples without retraining.

NumPy integer model is checked against the submitted scalar Python reference.
All primary INT8 weights are decoded from the submitted .mem files.
"""
import argparse, collections, hashlib, importlib.util, json, math, re, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'submission/common/Python'))
from memory import matrix,read
from transformer_memory import load,embed,layers
sys.path.insert(0,str(ROOT/'system_verilog/python/weight_gen'))
import train_tinystories as training

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def rq(x,shift): return np.clip((x+(1<<(shift-1)))>>shift,-128,127)
def ln(x,g,b):
    mean=np.trunc(x.sum(-1,keepdims=True)/64).astype(np.int64)
    d=x-mean; v=(d*d).sum(-1,keepdims=True)//64
    shift=np.where(v<1024,0,np.where((v>>2)<1024,1,2))
    index=np.minimum(v>>(2*shift),1023)
    rom=np.rint(256/np.sqrt(np.arange(1024)+1)).astype(np.int64)
    return rq(((d*rom[index])>>shift)*g+b,8)
EXP=np.array([round(127*math.exp(-i/8)) for i in range(256)],dtype=np.int64)
def integer(tokens,q,return_x=False):
    t=len(tokens); x=ln(np.clip(q['token_embed'][tokens]+q['pos_embed'][:t],-128,127),q['embed_ln_gamma'],q['embed_ln_beta'])
    mask=np.tri(t,dtype=bool)
    for layer in range(2):
        heads=[]
        for head in range(4):
            Q=rq(x@q['Wq'][layer,head],5);K=rq(x@q['Wk'][layer,head],5);V=rq(x@q['Wv'][layer,head],5)
            scores=(Q@K.T)>>7
            mx=np.where(mask,scores,np.iinfo(np.int64).min).max(-1,keepdims=True)
            e=np.where(mask,EXP[np.clip(mx-scores,0,255)],0)
            a=rq(((e<<15)//e.sum(-1,keepdims=True))*127,15)
            heads.append(rq(a@V,7))
        a=rq(np.concatenate(heads,axis=-1)@q['Wo'][layer],5)
        mid=ln(np.clip(x+a,-128,127),q['ln1_gamma'][layer],q['ln1_beta'][layer])
        h=np.maximum(rq(mid@q['W1'][layer]+q['b1'][layer],5),0)
        ff=rq(h@q['W2'][layer]+q['b2'][layer],5)
        x=ln(np.clip(mid+ff,-128,127),q['ln2_gamma'][layer],q['ln2_beta'][layer])
    return x if return_x else x@q['W_lm']+q['b_lm']

def metrics(logits,targets,mask=None):
    z=np.asarray(logits).reshape(-1,512); y=np.asarray(targets).reshape(-1)
    if mask is not None: z=z[mask.reshape(-1)];y=y[mask.reshape(-1)]
    pred=z.argmax(-1); order=np.argsort(-z,axis=-1,kind='stable')[:,:10]
    return {'positions':len(y),'correct':int((pred==y).sum()),'top1':float((pred==y).mean()),'top5':float((order[:,:5]==y[:,None]).any(-1).mean()),'top10':float((order==y[:,None]).any(-1).mean()),'unknown_targets':int((y==1).sum()),'unknown_predictions':int((pred==1).sum())}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--stories',type=int,default=512);ap.add_argument('--sampling',choices=['uniform-window','opening'],default='uniform-window');a=ap.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists(): raise SystemExit('Refusing to overwrite completed evaluation')
    torch.set_num_threads(1)
    shutil.copy2(__file__,out/'evaluator_snapshot.py')
    mem=ROOT/'submission/05_GPT_TinyStories/HDL/mem/p16'
    qlist=load(mem,512);q={k:np.array(v,dtype=np.int64) for k,v in qlist.items()}
    q['W_lm']=matrix(mem/'w_lm.mem',64,512,16)[0];q['b_lm']=read(mem/'b_lm.mem',bits=32)
    spec=importlib.util.spec_from_file_location('submitted_model',ROOT/'submission/05_GPT_TinyStories/Python/model.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    vocab_path=ROOT/'demo_transformer/mem/gpt/vocab.json'
    tok=training.TinyStoriesTokenizer();tok.load(str(vocab_path)); ids={v:k for k,v in tok.word2id.items()}
    data=ROOT/'system_verilog/data/tinystories';train_text=(data/'TinyStories-subset.txt').read_text();val_text=(data/'TinyStories-valid-heldout.txt').read_text()
    train_more=(data/'TinyStories-train-60MB.txt').read_text()
    words=lambda s: re.findall(r'\w+|[^\w\s]',s.lower())
    normal=lambda s:' '.join(words(s))
    corpus_stories=train_text.split('<|endoftext|>')+train_more.split('<|endoftext|>')
    excluded={hashlib.sha256(normal(s).encode()).hexdigest() for s in corpus_stories if s.strip()}
    train_norm=normal(train_text);more_norm=normal(train_more)
    candidates=[];seen=set();duplicates=0
    for i,s in enumerate(val_text.split('<|endoftext|>')):
        w=words(s);norm=' '.join(w);h=hashlib.sha256(norm.encode()).hexdigest()
        if len(w)<33 or not s.strip():continue
        if h in excluded or h in seen: duplicates+=1;continue
        seen.add(h);candidates.append((i,w,h))
    selected=[];prefix_exclusions=0;rng=np.random.default_rng(861)
    for idx in np.linspace(0,len(candidates)-1,min(a.stories*2,len(candidates)),dtype=int):
        i,w,h=candidates[idx];start=int(rng.integers(0,len(w)-32)) if a.sampling=='uniform-window' else 0;window=w[start:start+33];prefix=' '.join(window)
        if prefix in train_norm or prefix in more_norm:prefix_exclusions+=1;continue
        selected.append({'story_index':i,'story_sha256_normalized':h,'start_token':start,'story_length':len(w),'words':window,'tokens':[tok.word2id.get(t,1) for t in window]})
        if len(selected)==a.stories:break
    assert len(selected)==a.stories
    dump(out/'samples.json',selected)
    provenance={'source_files':{},'data_files':{},'selection':{'stories':len(selected),'tokens_per_story':32,'context':a.sampling+'; one 32-token input window per story; shifted targets; seed 861; reset for each window','selector':'evenly spaced candidate stories, first requested count after exclusions; uniformly sampled window start within each story','whole_story_duplicates_excluded':duplicates,'selected_prefix_matches_excluded':prefix_exclusions,'overlap_checks':'normalized full-story hashes and selected 33-token raw-word window against original 2MB training subset AND alternate 60MB training corpus'},'fp32_checkpoint_matches_submission':False}
    for folder in ['submission/common/HDL','submission/common/Python','submission/05_GPT_TinyStories/HDL','submission/05_GPT_TinyStories/Python']:
        for f in (ROOT/folder).rglob('*'):
            if f.is_file() and f.suffix in ['.sv','.svh','.py','.mem']:
                provenance['source_files'][str(f.relative_to(ROOT))]=sha(f)
    for f in [vocab_path,data/'TinyStories-subset.txt',data/'TinyStories-valid-heldout.txt',data/'TinyStories-train-60MB.txt',ROOT/'system_verilog/mem/gpt/tinystories_fp32.pt',ROOT/'system_verilog/mem/gpt/tinystories_int8.pt',Path(__file__)]:provenance['data_files'][str(f.relative_to(ROOT))]=sha(f)
    fp=training.TinyStoriesGPT();fp.load_state_dict(torch.load(ROOT/'system_verilog/mem/gpt/tinystories_fp32.pt',weights_only=True,map_location='cpu'));fp.eval()
    export=training.quantize_weights(fp);qpt=torch.load(ROOT/'system_verilog/mem/gpt/tinystories_int8.pt',weights_only=False,map_location='cpu')
    qold={};comparisons={}
    for k,v in q.items():
        qk=k+'_layers' if k in ('Wq','Wk','Wv','Wo','W1','b1','W2','b2','ln1_gamma','ln1_beta','ln2_gamma','ln2_beta') else k
        b=np.array(export[qk]);c=np.array(qpt[qk]);qold[k]=c
        comparisons[k]={'entries':v.size,'matching_fp32_export':int((v==b).sum()),'matching_old_int8_checkpoint':int((v==c).sum()),'old_fp32_export_matches_old_int8_checkpoint':bool(np.array_equal(b,c))}
    provenance['weight_comparison']=comparisons
    provenance['submitted_special_biases']=q['b_lm'][:4].tolist()
    dump(out/'provenance.json',provenance)
    # Independent scalar reference, direct submitted memories, multiple diverse inputs.
    cases=[x['tokens'][:32] for x in selected[:3]]+[list(np.random.default_rng(861).integers(0,512,32))]
    for n,t in enumerate(cases):
        scalar=np.array(layers(embed(t,qlist,ref),qlist,ref));fast=integer(t,q,return_x=True)
        assert np.array_equal(scalar,fast),(n,np.max(np.abs(scalar-fast)))
    print('Submitted scalar reference: 4/4 full hidden-state comparisons pass',flush=True)
    # Reproduce old number using retained checkpoints and first overlapping training windows.
    old_tokens=tok.encode(train_text)
    old_inputs=np.array([old_tokens[i*16:i*16+32] for i in range(128)])
    old_y=np.array([old_tokens[i*16+1:i*16+33] for i in range(128)])
    with torch.inference_mode():old_fp=fp(torch.tensor(old_inputs)).numpy()
    old_int=np.array([integer(x,qold) for x in old_inputs]);old_sub=np.array([integer(x,q) for x in old_inputs])
    historic={'dataset':'first 128 windows of original training text; stride 16','old_fp32':metrics(old_fp,old_y),'old_int8_checkpoint':metrics(old_int,old_y),'submitted_int8':metrics(old_sub,old_y),'old_disagreements':int((old_fp.argmax(-1)!=old_int.argmax(-1)).sum())}
    dump(out/'historical_reproduction.json',historic);print('Historical reproduction:',json.dumps(historic),flush=True)
    inputs=np.array([s['tokens'][:32] for s in selected]);targets=np.array([s['tokens'][1:] for s in selected])
    logits=[]
    t0=time.time()
    for i,x in enumerate(inputs):
        logits.append(integer(x,q))
        if (i+1)%64==0:print(f'Evaluated {i+1}/{len(inputs)} submitted stories in {time.time()-t0:.1f}s',flush=True)
    z=np.array(logits);pred=z.argmax(-1)
    np.savez_compressed(out/'submitted_outputs.npz',inputs=inputs,targets=targets,logits=z)
    np.savez_compressed(out/'historical_outputs.npz',inputs=old_inputs,targets=old_y,fp_logits=old_fp,old_int8_logits=old_int,submitted_logits=old_sub)
    known=targets!=1
    # Counterfactual restoring UNK bias is diagnostic only, never submitted accuracy.
    z_unmask=z.copy();z_unmask[:,:,1]-=q['b_lm'][1]
    unmasked={'note':'diagnostic only: set UNK output bias to zero; all other submitted weights unchanged','all':metrics(z_unmask,targets),'known':metrics(z_unmask,targets,known)}
    # Frequency and bigram baselines learned only from original training text.
    cnt=collections.Counter(old_tokens);unigram=cnt.most_common(1)[0][0]
    big=collections.defaultdict(collections.Counter)
    for x,y in zip(old_tokens,old_tokens[1:]):big[x][y]+=1
    bp=np.array([[big[int(x)].most_common(1)[0][0] if big[int(x)] else unigram for x in row] for row in inputs])
    baselines={'unigram_token':ids[unigram],'unigram_accuracy':float((targets==unigram).mean()),'bigram_accuracy':float((bp==targets).mean()),'bigram_known_accuracy':float((bp[known]==targets[known]).mean())}
    token_stats=[]
    for token,count in collections.Counter(targets.flatten().tolist()).most_common():
        mask=targets==token;token_stats.append({'token_id':token,'token':ids[token],'count':count,'correct':int((pred[mask]==token).sum())})
    # Keep all errors in deterministic order, not hand-picked claims of coherence.
    order=np.argsort(-z,axis=-1,kind='stable')
    errors=[]
    for i,j in np.argwhere(pred!=targets):
        errors.append({'story':int(i),'position':int(j),'prefix':' '.join(selected[i]['words'][:j+1]),'raw_target':selected[i]['words'][j+1],'target_token':ids[int(targets[i,j])],'prediction':ids[int(pred[i,j])],'top5':[ids[int(v)] for v in order[i,j,:5]]})
    dump(out/'errors.json',errors)
    m={'evaluation':'submitted ROMs, independent nonoverlapping held-out stories','stories':len(inputs),'all_positions':metrics(z,targets),'known_target_positions':metrics(z,targets,known),'unknown_target_positions':metrics(z,targets,~known),'by_context_length':{str(i+1):metrics(z[:,i],targets[:,i]) for i in range(32)},'baselines':baselines,'unknown_bias_counterfactual':unmasked,'per_target_token':token_stats,'numpy_vs_submitted_scalar_reference':'4/4 cases, all 32x64 final hidden values equal','fp32_comparison':'not reported: nearby FP32 checkpoint fails all 18 submitted memory-array comparisons'}
    dump(out/'metrics.json',m)
    print('SUBMITTED HELDOUT:',json.dumps({k:m[k] for k in ['all_positions','known_target_positions','unknown_target_positions','baselines','unknown_bias_counterfactual']}),flush=True)
    # Exact input/logit vectors for direct RTL verification; all samples retained.
    (out/'rtl_inputs.hex').write_text(''.join(f'{v:04x}\n' for v in inputs.flatten()))
    (out/'rtl_logits.hex').write_text(''.join(f'{int(v)&0xffffffff:08x}\n' for v in z.flatten()))
    (out/'rtl_targets.hex').write_text(''.join(f'{v:04x}\n' for v in targets.flatten()))
if __name__=='__main__':main()
