"""Condition-set lift analysis: reproduce the recorded paper results without simulation."""
from pathlib import Path
import argparse, csv, gzip, json, zipfile, collections, math
import numpy as np
try:
 from orjson import loads
except ImportError:
 loads=json.loads
ROOT=Path(__file__).resolve().parents[1]

def scan(p):
 """Read a run directory or a complete single-run ZIP (not a split part)."""
 z=zipfile.ZipFile(p) if p.is_file() else None
 try:
  if z:
   names=set(z.namelist()); prefixes=[n[:-len('metadata.json')] for n in names if n.endswith('metadata.json') and n[:-len('metadata.json')]+'checkpoint.json' in names]
   if len(prefixes)!=1: raise ValueError('ZIP must contain exactly one complete recording; merge split parts first.')
   def op(n): return z.open(prefixes[0]+n)
  else:
   def op(n): return (p/n).open('rb')
  def read(n):
   with op(n) as f:return f.read()
  def load(n):return loads(read(n))
  def rows(n):
   with op(n) as f, gzip.GzipFile(fileobj=f) as gz:
    for line in gz:yield loads(line)
  meta=load('metadata.json'); cp=load('checkpoint.json'); status=load('status.json'); N=cp['last_committed_t']+1; S=int(N*.7); H=N-S
  if N!=216000 or meta['requested_steps']!=N or status['status']!='complete' or abs(meta['dt']-1/30)>=1e-10 or cp['chunks']!=720: raise ValueError('Requires a complete 216000-step paper recording at 30 Hz')
  ids={r['id']:r for r in map(loads,read('identities.jsonl').splitlines())}; M=max(ids)+1
  labs=collections.defaultdict(list)
  for i,r in ids.items():labs[tuple(r['label'])].append(i)
  T=np.full((H,M),-1,np.int32); Y=np.zeros((H,M),bool); A=np.zeros_like(Y); P=np.zeros_like(Y)
  seen=0; states={}; snaps={}; checkpoints=[300,900,1800,3600,9000]+[N*i//10 for i in range(1,8)]
  def coremap():
   o=collections.defaultdict(dict)
   for k,ss in states.items():
    for core,ts in ss:
     if core:o[k].setdefault(tuple(core),set()).update(ts)
   return {k:{core:len(ts) for core,ts in cs.items() if len(ts)>=2} for k,cs in o.items()}
  for j in range(cp['chunks']):
   if j*300<S:
    for r in rows(f'chunks/{j:06d}_patterns.jsonl.gz'):
     t=r['t']; p=r['target']; d=r['activation']
     for c in checkpoints:
      if c<=t and c not in snaps:snaps[c]=coremap()
     ss=states.get(p,[]); n=d['length']; ss=ss[:n]+[None]*max(0,n-len(ss))
     for a in d['changes']:
      i=a['i']
      if 'core' in a:ss[i]=[a['core'],list(a['times'])]
      else:ss[i][1].extend(a['append'])
     assert all(x is not None for x in ss); states[p]=ss
   else:
    for r in rows(f'chunks/{j:06d}_frames.jsonl.gz'):
     t=r['t']; i=t-S
     if i!=seen: raise ValueError(f'Nonconsecutive frame: {t}')
     seen+=1
     for k,a in r['activation_buffer']: T[i,k]=max(T[i,k],a-S)
     for k,on,_ in r['events']:
      if on:Y[i,k]=True
     for k,on,*_ in r['trackers']:
      if on:A[i,k]=True
     for label in [('agent','state',str(i)) for i in range(len(r['vector']))]+[tuple(f['label']) for f in r['fields'] if f['descriptor'] is not None]:P[i,labs[label]]=True
   if j%100==99: print(j+1,flush=True)
  if seen!=H: raise ValueError(f'Incomplete test history: {seen}/{H}')
  for c in checkpoints:
   if c not in snaps:snaps[c]=coremap()
  print('checkpoints',[(c,sum(map(len,s.values()))) for c,s in snaps.items()], 'events',Y.sum(),flush=True)
  return snaps,T,Y,A,P
 finally:
  if z:z.close()

def evaluate(snaps,T,Y,A,P):
 H,M=Y.shape; ts=np.arange(H); horizons=[1,3,15,30,60,150,300]; valid=(ts>=300)&(ts<H-300); eligible=P&~A&~Y&valid[:,None]; present=T>=0
 # strict future: next activation after t, not at t
 wait=np.full((H,M),H+1,np.int32)
 for p in range(M):
  ev=np.flatnonzero(Y[:,p]); ix=np.searchsorted(ev,ts,side='right'); ok=ix<len(ev); wait[ok,p]=ev[ix[ok]]-ts[ok]
 future={h:wait<=h for h in horizons}; base={h:np.divide((f&eligible).sum(0),eligible.sum(0),out=np.zeros(M,float),where=eligible.sum(0)>0) for h,f in future.items()}
 rs=[]; summary=[]
 for cp,m in sorted(snaps.items()):
  print(f'Evaluating {cp/30:g} s checkpoint',flush=True)
  for p,cs in sorted(m.items()):
   if not cs: continue
   union=np.zeros(H,bool)
   for core,support in sorted(cs.items()):
    q=present[:,list(core)].all(1);union|=q
    for mode,mask in [('core_onset',q&~np.r_[False,q[:-1]]),('core_matched',q)]:
     mask=mask&eligible[:,p]; n=int(mask.sum());
     if n==0:continue
     for h in horizons:
      hits=int((mask&future[h][:,p]).sum()); b=float(base[h][p]);rs.append(dict(checkpoint_s=cp/30,mode=mode,target=p,core=' '.join(map(str,core)),support=support,horizon_s=h/30,n=n,hits=hits,baseline=b,baseline_n=int(eligible[:,p].sum()),expected=n*b,rate=hits/n,lift=hits/n/b if b else None))
   for mode,mask in [('target_onset',union&~np.r_[False,union[:-1]]),('target_matched',union)]:
    mask=mask&eligible[:,p];n=int(mask.sum())
    if not n:continue
    for h in horizons:
     hits=int((mask&future[h][:,p]).sum());b=float(base[h][p]);rs.append(dict(checkpoint_s=cp/30,mode=mode,target=p,core='ANY',support=sum(cs.values()),horizon_s=h/30,n=n,hits=hits,baseline=b,baseline_n=int(eligible[:,p].sum()),expected=n*b,rate=hits/n,lift=hits/n/b if b else None))
 for cp in sorted(snaps):
  for mode in ('core_onset','core_matched','target_onset','target_matched'):
   for h in horizons:
    rr=[r for r in rs if r['checkpoint_s']==cp/30 and r['mode']==mode and r['horizon_s']==h/30]; n=sum(r['n'] for r in rr); hits=sum(r['hits'] for r in rr); exp=sum(r['expected'] for r in rr); qual=[r for r in rr if r['n']>=30 and r['expected']>=10]; summary.append(dict(checkpoint_s=cp/30,mode=mode,horizon_s=h/30,n=n,hits=hits,expected=exp,rate=hits/n if n else None,baseline=exp/n if n else None,lift=hits/exp if exp else None,qualified=len(qual),above_one=sum(r['lift']>1 for r in qual),median_lift=float(np.median([r['lift'] for r in qual])) if qual else None))
 return rs,summary

def thresholds(rows):
 q=[r for r in rows if r['mode']=='core_onset' and r['horizon_s']==.5 and r['n']>=30 and r['expected']>=10]
 counts=[]
 for cp in sorted({r['checkpoint_s'] for r in rows}):
  x=[r for r in q if r['checkpoint_s']==cp]
  counts.append(dict(checkpoint_s=cp,qualified=len(x),above_one=sum(r['lift']>1 for r in x),at_least_1_2=sum(r['lift']>=1.2 for r in x),at_least_1_5=sum(r['lift']>=1.5 for r in x)))
 examples=sorted([r for r in q if r['checkpoint_s']==5040 and r['lift']>=1.5],key=lambda r:-r['lift'])
 return counts,examples

def write_csv(path,rows):
 with path.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def compare(out,ref):
 total=0
 for name in ('condition_lift_by_core_and_target.csv','condition_lift_summary.csv','condition_lift_threshold_counts.csv'):
  with (out/name).open(newline='',encoding='utf8') as f,(ref/name).open(newline='',encoding='utf8') as g:
   a=list(csv.DictReader(f));b=list(csv.DictReader(g))
  if len(a)!=len(b):raise ValueError(f'{name}: row count mismatch')
  for i,(r,s) in enumerate(zip(a,b),2):
   if r.keys()!=s.keys():raise ValueError(f'{name}: column mismatch')
   for k,v in r.items():
    w=s[k]
    if v!=w:
     try:equal=math.isclose(float(v),float(w),rel_tol=1e-12,abs_tol=1e-12)
     except ValueError:equal=False
     if not equal:raise ValueError(f'{name}:{i} {k}: {v!r} != {w!r}')
    total+=1
 print(f'Reference comparison passed: {total:,} CSV fields',flush=True)

def latest():
 for folder in sorted((ROOT/'results').glob('experiment_*'),reverse=True):
  for p in sorted(folder.glob('run_*')):
   try:
    if json.loads((p/'status.json').read_text())['status']=='complete' and json.loads((p/'checkpoint.json').read_text())['last_committed_t']==215999:return folder
   except (OSError,ValueError,KeyError):continue
 raise ValueError('No completed paper experiment in results/. Supply a recording path.')

def save_outputs(out,rs,summary):
 from plot_condition_lift import plot
 counts,examples=thresholds(rs)
 out.mkdir(parents=True,exist_ok=False)
 write_csv(out/'condition_lift_by_core_and_target.csv',rs)
 write_csv(out/'condition_lift_summary.csv',summary)
 write_csv(out/'condition_lift_threshold_counts.csv',counts)
 plot(examples,out)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('recording',nargs='?',type=Path,help='Experiment directory, run directory or complete single-run ZIP')
 p.add_argument('--output',type=Path,help='New output directory for a single run')
 p.add_argument('--compare-reference',action='store_true',help='Compare CSV results to the original paper run')
 a=p.parse_args(); folder=(a.recording or latest()).resolve()
 if folder.is_file() or (folder/'checkpoint.json').is_file():runs=[folder]
 else:runs=sorted(x for x in folder.glob('run_*') if (x/'checkpoint.json').is_file())
 if not runs:raise ValueError(f'No recordings found in {folder}')
 if a.output and len(runs)!=1:raise ValueError('--output requires a single run')
 for run in runs:
  if a.output:out=a.output.resolve()
  elif run.is_file():out=run.parent/(run.stem+'_condition_lift')
  else:out=run.parent/'paper_analysis'/run.name/'condition_lift'
  if out.exists():raise FileExistsError(f'{out} already exists. Choose a new --output directory.')
  save_outputs(out,*evaluate(*scan(run)))
  if a.compare_reference:compare(out,ROOT/'reference_results'/'run_01'/'condition_lift')
  print('Finished:',out,flush=True)

if __name__=='__main__':main()
