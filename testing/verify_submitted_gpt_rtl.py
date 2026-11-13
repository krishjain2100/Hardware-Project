#!/usr/bin/env python3
"""Reproduce teacher-forced full-top GPT checks using unchanged submitted RTL.

Requires an evaluation directory produced by evaluate_submitted_gpt.py.
Creates an isolated RTL/memory snapshot and compares every vocabulary logit.
"""
import argparse, concurrent.futures, hashlib, json, shutil, subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--evaluation',type=Path,required=True);ap.add_argument('--samples',type=int,default=8);ap.add_argument('--jobs',type=int,default=1);a=ap.parse_args()
 evaluation=a.evaluation.resolve();out=evaluation/'rtl_verification'
 if out.exists():raise SystemExit('Refusing to overwrite previous RTL verification')
 out.mkdir();snap=out/'snapshot';snap.mkdir()
 for src,dst in [('submission/common/HDL/rtl','rtl'),('submission/common/HDL/include','include'),('submission/05_GPT_TinyStories/HDL/mem/p16','mem')]:shutil.copytree(ROOT/src,snap/dst)
 shutil.copy2(ROOT/'submission/05_GPT_TinyStories/HDL/rtl/gpt_decoder_top.sv',snap/'rtl/gpt_decoder_top.sv')
 arrays=np.load(evaluation/'submitted_outputs.npz');n=min(a.samples,len(arrays['inputs']))
 if n<1 or a.jobs<1:raise SystemExit('positive samples/jobs required')
 for name,fmt in [('inputs','04x'),('targets','04x'),('logits','08x')]:
  (out/f'{name}.hex').write_text(''.join(format(int(v)&0xffffffff,fmt)+'\n' for v in arrays[name][:n].flatten()))
 template=ROOT/'testing/tb_submitted_gpt_accuracy.sv'
 text=template.read_text().replace('__N__',str(n)).replace('__MEM__',str(snap/'mem'))
 for key,name in [('__IN__','inputs'),('__LOGITS__','logits'),('__TARGET__','targets')]:text=text.replace(key,str(out/f'{name}.hex'))
 (out/'testbench.sv').write_text(text)
 sources=sorted((snap/'rtl').glob('*.sv'))
 cmd=['iverilog','-g2012','-s','tb_submission_accuracy','-I',str(snap/'include'),'-o',str(out/'accuracy.vvp'),str(out/'testbench.sv')]+list(map(str,sources))
 manifest={'compile_command':cmd,'samples':n,'source_hashes':{str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in snap.rglob('*') if f.is_file()},'evaluation_outputs_sha256':hashlib.sha256((evaluation/'submitted_outputs.npz').read_bytes()).hexdigest()}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 with (out/'compile.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
 def run(i):
  command=['vvp',str(out/'accuracy.vvp'),f'+OFFSET={i}','+LIMIT=1',f'+LOG={out/f"predictions_{i}.csv"}']
  with (out/f'simulation_{i}.log').open('w') as log:r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
  success=r.returncode==0 and 'PASS total_logit_checks=16384 positions=32' in (out/f'simulation_{i}.log').read_text()
  print(f'Sample {i}: {"PASS" if success else "FAIL"}',flush=True)
  return {'sample':i,'pass':success,'exit_code':r.returncode,'command':command}
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:results=list(pool.map(run,range(n)))
 (out/'results.json').write_text(json.dumps({'samples':results,'all_pass':all(r['pass'] for r in results),'logit_checks':n*32*512,'positions':n*32},indent=2)+'\n')
 if not all(r['pass'] for r in results):raise SystemExit(1)
if __name__=='__main__':main()
