"""Matched source-shift sensitivity check for frozen cyclic representations.
No simulation or fitting; same reconstructed buffer for observed and shifted events.
"""
import collections
import numpy as np
SEEDS=range(8675309,8675314)
CHECKPOINTS=(300,21600,151200)
def buffer(Y, breaks, limit=50):
    n,m=Y.shape; T=np.full((n,m),-1,np.int32); b=[]; breaks=set(breaks)
    for t in range(n):
        if t in breaks: b=[]
        b=b[-limit:]; b.extend((int(i),t) for i in np.flatnonzero(Y[t]))
        for i,u in b: T[t,i]=u
    return T

def count_cycles(T,Y,models,anchors):
    n,m=Y.shape; et,ep=np.where(Y); en=len(et)
    event_idx=np.full((n,m),-1,np.int32); event_idx[et,ep]=np.arange(en)
    window=np.zeros(n,bool)
    for t in anchors: window[t+1:t+76]=True
    per={int(p):np.flatnonzero((ep==p)&window[et]) for p in np.unique(ep)}
    output={}
    for cp,model in models.items():
        adj=collections.defaultdict(set); matched=np.zeros(en,bool)
        for target,cs in model.items():
            ei=per.get(target)
            if ei is None or not len(ei): continue
            t=et[ei]
            for c in cs:
                v=T[t[:,None],np.array(c)[None,:]]
                ok=((v>=0)&(v<t[:,None])).all(1); ix=ei[ok]; vt=v[ok]; matched[ix]=True
                for col,src in enumerate(c):
                    if src==target: continue
                    prev=vt[:,col]; valid=(et[ix]-prev<=15)&(prev>=0)
                    dest=ix[valid]; si=event_idx[prev[valid],src]
                    for u,w in zip(si[si>=0],dest[si>=0]): adj[int(u)].add(int(w))
        def dfs(start,cur,path):
            for v in sorted(adj.get(cur,())):
                x=ep[v]
                if x==ep[start] and len(path)>=2: return True
                if len(path)<4 and x not in ep[path] and dfs(start,v,path+[v]): return True
            return False
        start_count=fixed=cycles=0
        for t in anchors:
            u=int(np.searchsorted(et,t+1))
            if u>=en or et[u]>t+15: continue
            start_count+=1
            if matched[u]:
                fixed+=1
                if dfs(u,u,[u]): cycles+=1
        output[cp]=dict(anchors=len(anchors),first_events=start_count,matched=fixed,cycles=cycles)
    return output

def sensitivity(Y,groups,snaps,limit=50):
    n,m=Y.shape; models={k:snaps[k] for k in CHECKPOINTS if k in snaps}; results=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed); ys=np.zeros_like(Y); breaks=[]; offsets={}
        for label,ids in sorted(groups.items()):
            off=int(rng.integers(1,n)); ys[:,ids]=np.roll(Y[:,ids],off,axis=0); breaks.append(off); offsets['/'.join(label)]=off
        anchors=[int(t) for t in range(300,n-300,300) if all(t+75<b-300 or t>b+300 for b in breaks)]
        real=count_cycles(buffer(Y,breaks,limit),Y,models,anchors)
        null=count_cycles(buffer(ys,breaks,limit),ys,models,anchors)
        results.append(dict(seed=seed,offsets=offsets,observed=real,shifted=null)); print('cycle sensitivity',seed,real,null,flush=True)
    return dict(method='Independent source circular shifts; same buffer reconstruction/reset times and anchor masks for both streams; fixed first activation; full-core strict-past links; 2–4 links; no refitting.',results=results)
