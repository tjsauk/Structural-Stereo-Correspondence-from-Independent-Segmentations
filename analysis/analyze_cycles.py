"""Reproduce the cyclic composition analysis of the committed 216000-step run.
Requires the repository's analyze.py, numpy and networkx. No simulation is run.
"""
import argparse, sys, pathlib, numpy as np, json, collections, networkx as nx
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('run_dir'); ap.add_argument('--repo', default=str(pathlib.Path(__file__).resolve().parents[1])); ap.add_argument('--output',default='cycle_results'); args=ap.parse_args()
sys.path.insert(0,str(pathlib.Path(args.repo).resolve()))
from analyze import rows,apply,coremap,load
output_dir=pathlib.Path(args.output).resolve()
p=pathlib.Path(args.run_dir).resolve(); meta=load(p/'metadata.json'); cp=load(p/'checkpoint.json'); N=cp['last_committed_t']+1; S=int(N*.7); H=N-S
if N!=216000 or meta['requested_steps']!=N or abs(meta['dt']-1/30)>1e-10 or load(p/'status.json')['status']!='complete' or cp['chunks']!=720: raise ValueError("Reference protocol requires a complete 216000-step run at 30 Hz, with 720 chunks")
output_dir.mkdir(parents=True,exist_ok=False)
ids={r['id']:r for r in map(json.loads,(p/'identities.jsonl').read_text().splitlines())}; M=max(ids)+1
T=np.full((H,M),-1,np.int32); Y=np.zeros((H,M),bool); active=np.zeros_like(Y); P=np.zeros_like(Y); labs=collections.defaultdict(list)
for i,r in ids.items(): labs[tuple(r['label'])].append(i)
states={}; snaps={}; counts=collections.Counter(); rankings={}; checkpoints=[N*i//10 for i in range(1,8)]
for j in range(cp['chunks']):
 prefix=p/'chunks'/f'{j:06d}'
 if j*300<S:
  for r in rows(prefix.with_name(prefix.name+'_patterns.jsonl.gz')):
   t=r['t']; k=r['target']; on=bool(r['event_activation'])
   for c in checkpoints:
    if c<=t and c not in snaps: snaps[c]=coremap(states); rankings[c]=counts.copy()
   if on: counts[k]+=1
   for kind in ('activation','deactivation'): apply(states.setdefault((k,kind),{'selections':[],'failed':[],'sequence_count':0}),r[kind])
 else:
  for r in rows(prefix.with_name(prefix.name+'_frames.jsonl.gz')):
   t=r['t']; i=t-S
   if i<0: continue
   for k,a in r['activation_buffer']: T[i,k]=max(T[i,k],a-S)
   for k,on,_ in r['events']:
    if on: Y[i,k]=1
   for k,on,*_ in r['trackers']:
    if on: active[i,k]=1
   for label in [('agent','state',str(i)) for i in range(len(r['vector']))]+[tuple(f['label']) for f in r['fields'] if f['descriptor'] is not None]: P[i,labs[label]]=1
 if j%100==99: print(j+1,flush=True)
for c in checkpoints:
 if c not in snaps: snaps[c]=coremap(states); rankings[c]=counts.copy()
print([(c,sum(map(len,s.values()))) for c,s in snaps.items()],flush=True)
H,M=Y.shape; st={}; first=None
for j in range(72):
 for r in rows(p/'chunks'/f'{j:06d}_patterns.jsonl.gz'):
  k=r['target']; apply(st.setdefault((k,'activation'),{'selections':[],'failed':[],'sequence_count':0}),r['activation'])
  if first is None:
   m=coremap(st); g=nx.DiGraph((x,y) for y,cs in m.items() for c in cs for x in c if x!=y)
   if not nx.is_directed_acyclic_graph(g):first=(r['t'],nx.find_cycle(g));print('first cycle',first,flush=True)
 if j+1 in [1,3,6,12,30,72]:snaps[(j+1)*300]=coremap(st)
# select observed activation events and index
et,ep=np.where(Y); en=len(et); event_idx=np.full((H,M),-1,np.int32); event_idx[et,ep]=np.arange(en); per={p:np.flatnonzero(ep==p) for p in np.unique(ep)}
anchors=np.arange(300,H-300,300); print('anchors',len(anchors),'events',en,flush=True)
results=[]; cycle_example=None
for cp,m in sorted(snaps.items()):
 g=nx.DiGraph((x,y) for y,cs in m.items() for c in cs for x in c if x!=y); scc=[s for s in nx.strongly_connected_components(g) if len(s)>1]; cyc_nodes=set().union(*scc) if scc else set(); pairs={(min(x,y),max(x,y)) for x,y in g.edges if g.has_edge(y,x)}
 adj=[set() for _ in range(en)]; matched=np.zeros(en,bool)
 for target,cs in m.items():
  if target not in per:continue
  ei=per[target]; t=et[ei]
  for c in cs:
   v=T[t[:,None],np.array(c)[None,:]]; ok=((v>=0)&(v<t[:,None])).all(1); ix=ei[ok]; vt=v[ok]; matched[ix]=True
   if len(ix)==0:continue
   for col,src in enumerate(c):
    prev=vt[:,col]; valid=(et[ix]-prev<=15)&(prev>=0)&(src!=target); dest=ix[valid]; si=event_idx[prev[valid],src]; good=si>=0
    for u,w in zip(si[good],dest[good]):adj[u].add(int(w))
 # graph is frozen, edges fully supported by actual prior events; retrospectively find simple cycle identity path of 2-4 edges
 def dfs(start,cur,path):
  for v in sorted(adj[cur]):
   x=ep[v]
   if x==ep[start] and len(path)>=2:return path+[v]
   if len(path)<4 and x not in ep[path]:
    z=dfs(start,v,path+[v]);
    if z:return z
  return None
 # count global reciprocal observed pairs, plus fixed anchors with actual cycle
 realized_pairs=set(); pair_instances=0
 for u in range(en):
  if not adj[u]:continue
  for v in adj[u]:
   if (min(ep[u],ep[v]),max(ep[u],ep[v])) not in pairs:continue
   for w in adj[v]:
    if ep[w]==ep[u] and matched[u] and et[u]>=300 and et[w]<H-300:
     realized_pairs.add((min(int(ep[u]),int(ep[v])),max(int(ep[u]),int(ep[v]))));pair_instances+=1
 nstart=0; loops=0; fixed=0; fixed_match=0; lengths=collections.Counter(); examples=[]
 for t in anchors:
  # starts within next .5 s; starting target has a supported core strictly before its own activation
  starts=range(np.searchsorted(et,t+1),np.searchsorted(et,t+16)); found=None
  if any(matched[u] for u in starts):nstart+=1
  if len(starts):
   u=starts[0]
   if matched[u]:
    fixed_match+=1
    if ep[u] in cyc_nodes and dfs(u,u,[u]):fixed+=1
  for u in starts:
   if matched[u] and ep[u] in cyc_nodes:
    found=dfs(u,u,[u]);
    if found:break
  if found:
   loops+=1;lengths[len(found)-1]+=1
   if len(examples)<2:examples.append([(int(et[u]+S),int(ep[u])) for u in found])
   if cp==S and cycle_example is None:
    cycle_example=[]
    for i,u in enumerate(found):
     target=int(ep[u]); t=int(et[u]); candidates=[]
     for core,n in m[target].items():
      v=T[t,list(core)]
      if ((v>=0)&(v<t)).all() and (i==0 or (int(ep[found[i-1]]) in core and v[core.index(int(ep[found[i-1]]))]==et[found[i-1]])):
       candidates.append((core,n,v))
     core,n,v=sorted(candidates,key=lambda x:x[0])[0]
     cycle_example.append(dict(t=t+S,id=target,core=list(core),support=n,member_times=[int(x)+S for x in v],identity=ids[target]))
 out=dict(seconds=cp/30,cores=sum(map(len,m.values())),edges=g.number_of_edges(),cyclic_nodes=len(cyc_nodes),reciprocal_pairs=len(pairs),observed_pairs=len(realized_pairs),pair_instances=pair_instances,anchors=len(anchors),start_anchors=nstart,loop_anchors=loops,fixed_match=fixed_match,fixed_loops=fixed,lengths=dict(lengths),examples=examples)
 results.append(out);print(out,flush=True)
json.dump({'first_cycle':first,'results':results},open(output_dir/'cycles.json','w',encoding='utf8'),default=int,indent=2)

if cycle_example is not None:
 json.dump(cycle_example,open(output_dir/'cycle_example.json','w',encoding='utf8'),default=int,indent=2)

# Matched sensitivity comparison, using the same decoded events and frozen models.
from cycle_sensitivity import sensitivity
with open(output_dir/'cycle_sensitivity.json','w',encoding='utf8') as f:
 json.dump(sensitivity(Y,labs,snaps,limit=meta['event_buffer_limit']),f,indent=2)
