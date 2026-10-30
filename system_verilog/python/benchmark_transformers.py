#!/usr/bin/env python3
"""Benchmark canonical P=16 standalone BERT/GPT; preserve trained inputs."""
import argparse, hashlib, json, pathlib, subprocess, sys, time
ROOT=pathlib.Path(__file__).resolve().parents[2]; sv=ROOT/'system_verilog'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('mode', choices=['simulate','synth'])
p.add_argument('--models',nargs='+',choices=['bert','gpt'],default=['bert','gpt'])
p.add_argument('--out',type=pathlib.Path,required=True)
p.add_argument('--part',default='xcu250-figd2104-2L-e')
p.add_argument('--clock-ns',type=float,default=10.)
p.add_argument('--timeout',type=int,default=3600)
a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
def run(cmd,log,cwd):
 with log.open('w') as f: subprocess.run(cmd,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=a.timeout)
def observer(top,core):
 return f'''module benchmark_observer;
longint tc[16], cc[6], hc[9]; integer i;
initial begin
 for(i=0;i<16;i=i+1) tc[i]=0;
 for(i=0;i<6;i=i+1) cc[i]=0;
 for(i=0;i<9;i=i+1) hc[i]=0;
end
always @(posedge {top}.clk) begin
 if (!{top}.reset && !{top}.ap_done) begin
  tc[{top}.dut.state]=tc[{top}.dut.state]+1;
  if ({core}.state != 0) cc[{core}.state]=cc[{core}.state]+1;
  if ({core}.state == 1) hc[{core}.u_mhsa.gen_heads[0].u_head.state]=hc[{core}.u_mhsa.gen_heads[0].u_head.state]+1;
 end
end
final begin
 for(i=0;i<16;i=i+1) $display("PROFILE top %0d %0d",i,tc[i]);
 for(i=0;i<6;i=i+1) $display("PROFILE core %0d %0d",i,cc[i]);
 for(i=0;i<9;i=i+1) $display("PROFILE head0 %0d %0d",i,hc[i]);
end
endmodule
'''
for model in a.models:
 top=f'{model}_{"encoder" if model=="bert" else "decoder"}_top';d=out/model;d.mkdir(parents=True,exist_ok=True)
 if (d/f'{a.mode}_manifest.json').exists(): sys.exit(f'Refusing overwrite: {d} {a.mode}')
 mem=sv/'mem'/model
 tables=['token_embed','pos_embed','top_embed_ln_gamma','top_embed_ln_beta','top_wq','top_wk','top_wv','top_wo','top_ln1_gamma','top_ln1_beta','top_w1','top_b1','top_w2','top_b2','top_ln2_gamma','top_ln2_beta']
 tables+=['w_cls','b_cls','input_tokens','expected_cls_vec','expected_logits'] if model=='bert' else ['w_lm','b_lm','prompt_tokens','expected_tokens']
 for n in tables:
  f=mem/(n+'.mem')
  if not f.is_file() or not f.stat().st_size: sys.exit(f'Missing/empty memory: {f}')
 inputs=sorted((sv/'rtl').glob('*.sv'))+sorted((sv/'include').glob('*.svh'))+[mem/(n+'.mem') for n in tables]+[sv/'tb'/f'tb_{top}.sv',pathlib.Path(__file__),sv/'vivado'/'benchmark_module_synth.tcl',sv/'vivado'/'benchmark_transformers.tcl']
 manifest={'revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'working_tree':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),'model':model,'top':top,'p':16,'part':a.part,'clock_ns':a.clock_ns,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'sha256':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}}
 if a.mode=='synth':
  prior=d/'simulate_manifest.json'
  if not prior.exists() or json.loads(prior.read_text())['sha256']!=manifest['sha256'] or not (d/'simulate.ok').exists(): sys.exit('Run successful matching simulation in the same output directory first')
 (d/f'{a.mode}_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 if a.mode=='simulate':
  obs=d/'observer.sv';obs.write_text(observer(f'tb_{top}',f'tb_{top}.dut.u_{"encoder" if model=="bert" else "decoder"}'))
  run(['iverilog','-g2012','-I','include','-s',f'tb_{top}','-s','benchmark_observer','-o',str(d/'sim.vvp'),str(obs),f'tb/tb_{top}.sv',*[str(f) for f in sorted((sv/'rtl').glob('*.sv'))]],d/'compile.log',sv)
  run(['vvp',str(d/'sim.vvp')],d/'simulation.log',sv)
  log=(d/'simulation.log').read_text();marker='PASS: FULL BERT' if model=='bert' else '[SUCCESS] TEST PASSED'
  if marker not in log or any(s in log for s in ['ERROR:','FATAL:','[MISMATCH]','Unable to open']): sys.exit(f'Invalid simulation: {d}/simulation.log')
 else:
  run(['vivado','-mode','batch','-log',str(d/'vivado.log'),'-journal',str(d/'vivado.jou'),'-source',str(sv/'vivado'/'benchmark_transformers.tcl'),'-tclargs',a.part,top,'16',str(a.clock_ns),str(d)],d/'console.log',ROOT)
  log=(d/'vivado.log').read_text()
  if 'BENCHMARK_COMPLETE' not in log or 'ERROR:' in log or 'CRITICAL WARNING:' in log: sys.exit(f'Synthesis needs review: {d}/vivado.log')
 (d/f'{a.mode}.ok').write_text('PASS\n');print(f'{model} {a.mode}: PASS ({d})',flush=True)
