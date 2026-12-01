"""Deterministic paper analysis of committed v2 data (no simulation). Python 3.10+."""
import argparse, csv, gzip, hashlib, html, json, math, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KINDS=('activation','deactivation')
ROOT=Path(__file__).resolve().parent

def load(p): return json.loads(p.read_text(encoding='utf8'))
def rows(p):
    with gzip.open(p,'rt',encoding='utf8') as f:
        for line in f: yield json.loads(line)
def write(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else list(x)),encoding='utf8')
def table(p,rs):
    if not rs: p.write_text('',encoding='utf8'); return
    keys=list(dict.fromkeys(k for r in rs for k in r))
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,keys); w.writeheader(); w.writerows(rs)
def ratio(a,b): return float(a/b) if b else None
def need(ok,msg):
    if not ok: raise ValueError(msg)
def coremap(states,kind='activation',minimum=2):
    out=defaultdict(dict)
    for (p,k),s in states.items():
        if k!=kind: continue
        for c,ts in s['selections']:
            if c: out[p].setdefault(tuple(c),set()).update(ts)
    return {p:{c:len(ts) for c,ts in cs.items() if len(ts)>=minimum} for p,cs in out.items()}
def apply(st,d):
    ss=st['selections']; n=d['length']; ss=ss[:n]+[None]*max(0,n-len(ss))
    for a in d['changes']:
        i=a['i']
        if 'core' in a: ss[i]=[a['core'],list(a['times'])]
        else: ss[i][1].extend(a['append'])
    need(all(x is not None for x in ss),'Incomplete delta')
    st['selections']=ss; st['sequence_count']=d['sequences']
    if 'failed' in d: st['failed']=d['failed']
def stats(tp,fp,fn,tn):
    r=ratio(tp,tp+fn); f=ratio(fp,fp+tn); prec=ratio(tp,tp+fp); prev=ratio(tp+fn,tp+fp+fn+tn)
    return dict(tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),recall=r,fpr=f,precision=prec,prevalence=prev,balanced_accuracy=None if r is None or f is None else (r+1-f)/2,lift=None if not prev or prec is None else prec/prev)
def match(T,c): return (T[:,list(c)]>=0).all(axis=1)
def evaluate(T,Y,P,valid,models,labels,tag,checkpoint):
    # eligible negatives: target source present, no activation of this target; actual positives always eligible.
    per=[]; pred={}
    for p in models['targets']:
        eligible=valid & (P[:,p]|Y[:,p]); y=Y[:,p]; cs=models['cores'].get(p,{})
        q=np.zeros(len(T),bool)
        for c in cs: q |= match(T,c)
        pred[p]=q
        per.append(dict(mode=tag,checkpoint_steps=checkpoint,target=p,**stats(np.count_nonzero(eligible&q&y),np.count_nonzero(eligible&q&~y),np.count_nonzero(eligible&~q&y),np.count_nonzero(eligible&~q&~y))))
    total=stats(*(sum(r[k] for r in per) for k in ('tp','fp','fn','tn')))
    for k in ('recall','fpr','precision','balanced_accuracy','lift'):
        v=[r[k] for r in per if r[k] is not None]; total['macro_'+k]=float(np.mean(v)) if v else None
    total.update(mode=tag,checkpoint_steps=checkpoint,eligible_frames=int(valid.sum()),supported_cores=sum(len(c) for c in models['cores'].values()),mean_core_size=ratio(sum(len(c) for cs in models['cores'].values() for c in cs),sum(len(cs) for cs in models['cores'].values())))
    return total,per,pred

def shifted(T_events,labels,seed,guard,limit):
    # Shift each source's event AND presence stream independently within the held-out interval.
    Y,P=T_events; n,m=Y.shape; rng=np.random.default_rng(seed); ys=np.zeros_like(Y); ps=np.zeros_like(P); valid=np.ones(n,bool); shifts={}
    for label,ids in sorted(labels.items()):
        offset=int(rng.integers(1,n)) if n>1 else 0; shifts['/'.join(label)]=offset
        ys[:,ids]=np.roll(Y[:,ids],offset,axis=0); ps[:,ids]=np.roll(P[:,ids],offset,axis=0)
        valid[max(0,offset-guard):min(n,offset+guard)]=False
    valid[:guard]=False
    T=np.full((n,m),-1,np.int32); buf=[]
    for i in range(n):
        buf=buf[-limit:]; buf.extend((int(p),i) for p in np.flatnonzero(ys[i]))
        for p,t in buf: T[i,p]=t
    return T,ys,ps,valid,shifts

def run(path,out):
    out.mkdir(parents=True,exist_ok=False)
    meta=load(path/'metadata.json'); cp=load(path/'checkpoint.json'); status=load(path/'status.json'); N=cp['last_committed_t']+1; dt=meta['dt']
    need(status['status']=='complete' and N==meta['requested_steps'],'Only completed recordings are accepted; use a separate short completed smoke run.')
    need(meta['semantic_policy']=='v2_corrected_synchronous','Expected corrected v2 data')
    ids={r['id']:r for r in map(json.loads,(path/'identities.jsonl').read_text(encoding='utf8').splitlines())}; M=max(ids)+1
    groups=defaultdict(list)
    for p,r in ids.items(): groups[tuple(r['label'])].append(p)
    labels={p:tuple(r['label']) for p,r in ids.items()}
    signatures={p:tuple(y for x in (r['signature'] or []) for y in (x if isinstance(x,list) else [x])) for p,r in ids.items()}
    checkpoints=sorted(set(max(1,round(N*f/10)) for f in range(1,8))); split=checkpoints[-1]; H=N-split; guard=min(round(10/dt),max(0,H//10)); valid=np.arange(H)>=guard
    T=np.full((H,M),-1,np.int32); Y=np.zeros((H,M),bool); P=np.zeros_like(Y); pos=np.empty((N,2)); vectors=np.empty((N,len(meta['state_names']))); contact=np.zeros(N,bool)
    values=defaultdict(set); active_values=defaultdict(set); active_counts=Counter(); activation_times={}; durations=defaultdict(list); events=Counter(); expected=Counter(); seen=Counter(); contexts={}; unique={k:set() for k in KINDS}; training_exact=defaultdict(set); states={}; snapshots={}; diagnostics={}; t_expected=0; raw_fields=True; example_frames=[]; prev_values={}; signature_checks=signature_errors=0
    for j in range(cp['chunks']):
        prefix=path/'chunks'/f'{j:06d}'; ff=prefix.with_name(prefix.name+'_frames.jsonl.gz'); pf=prefix.with_name(prefix.name+'_patterns.jsonl.gz'); raw_fields &= prefix.with_name(prefix.name+'_fields.npz').exists()
        for r in rows(ff):
            t=r['t']; need(t==t_expected,'Noncontiguous frame history'); t_expected+=1
            pos[t]=r['position']; vectors[t]=r['vector']; v={('agent','state',str(i)):(float(x),) for i,x in enumerate(r['vector'])}; v.update({tuple(f['label']):tuple(f['descriptor']) for f in r['fields'] if f['descriptor'] is not None}); contact[t]=('SM','touch','hit') in v
            for label,x in v.items(): values[label].add(tuple(round(float(z),2) for z in x))
            for pid,on,used,_ in r['trackers']:
                need(pid in ids and used in ids,'Unknown tracker ID')
                label=labels[pid]
                if on and label in v:
                    active_counts[pid]+=1; active_values[pid].add(tuple(round(float(z),2) for z in v[label]))
                    if label in prev_values:
                        old=prev_values[label]; new=v[label]; pairs=tuple(zip(old,new)); expected_sig=tuple(a<b for a,b in pairs)+tuple(a>b for a,b in pairs)+tuple(a==b for a,b in pairs)+tuple(a!=b for a,b in pairs); signature_checks+=1; signature_errors+=signatures[pid]!=expected_sig
            prev_values=v
            for pid,on,_ in r['events']:
                need(pid in ids,'Unknown event ID'); events[bool(on)]+=1
                if r['semantic_eligible']: expected[(t,pid,bool(on))]+=1
                if on: activation_times[pid]=t
                elif pid in activation_times: durations[pid].append(t-activation_times.pop(pid))
            if t>=split:
                i=t-split
                for pid,at in r['activation_buffer']:
                    need(pid in ids and at<=t,'Invalid buffer entry'); T[i,pid]=max(T[i,pid],at-split)
                for label in v:
                    P[i,groups.get(label,[])]=True
                for pid,on,_ in r['events']:
                    if on: Y[i,pid]=True
            if split<=t<split+min(120,H): example_frames.append((t,v,[(p,on) for p,on,_,_ in r['trackers']]))
        for r in rows(pf):
            t,p=r['t'],r['target']; on=bool(r['event_activation']); kind=KINDS[not on]; seen[(t,p,on)]+=1
            for c in checkpoints:
                if c<=t and c not in snapshots: snapshots[c]=coremap(states)
            ctx=r['effective_context']
            if ctx is not None:
                members=tuple(sorted(ctx['members'])); need(set(members)=={i for i,_ in ctx['times']} and all(at<=t for _,at in ctx['times']),'Invalid context timestamps')
                contexts[(p,kind,t)]=frozenset(members); unique[kind].add((p,members))
                if on and t<split: training_exact[p].add(members)
            for k in KINDS: apply(states.setdefault((p,k),{'selections':[],'failed':[],'sequence_count':0}),r[k])
            diagnostics[p]=r['diagnostics']
        if j%100==99: print(f'  scanned {j+1}/{cp["chunks"]} chunks',flush=True)
    for c in checkpoints:
        if c not in snapshots: snapshots[c]=coremap(states)
    need(t_expected==N and expected==seen,'Frame count or semantic event/update mismatch')
    final={r['target']:r for r in rows(path/'final_patterns.jsonl.gz')}; need(set(final)=={p for p,k in states},'Final target mismatch')
    supports=violations=0; final_rows=[]
    for (p,k),s in sorted(states.items()):
        need(all(s[a]==final[p][k][a] for a in ('selections','failed','sequence_count')),'Final state delta mismatch')
        for i,(c,ts) in enumerate(s['selections']):
            supports+=len(ts); violations+=sum(not set(c)<=contexts.get((p,k,t),set()) for t in ts)
            final_rows.append(dict(target=p,transition=k,index=i,core=' '.join(map(str,c)),size=len(c),support=len(ts),distinct_support=len(set(ts))))
    need(violations==0,'Unsupported final core membership')
    integrity=dict(frames=N,semantic_events=sum(expected.values()),updates=sum(seen.values()),support_references=supports,support_violations=violations,final_delta_match=True,signature_checks=signature_checks,signature_mismatches=signature_errors,raw_fields_available=raw_fields,raw_fields_verified=False,final_diagnostics={k:sum(d.get(k,0) for d in diagnostics.values()) for k in sorted({k for d in diagnostics.values() for k in d})},source_hash_match={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in meta['source_sha256'].items() if (ROOT/f).exists()})
    write(out/'validation.json',integrity); write(out/'recording_metadata.json',meta); table(out/'final_cores.csv',final_rows)
    table(out/'growth.csv',list(csv.DictReader((path/'progress.csv').open(encoding='utf8'))))
    temporal=[dict(id=p,label='/'.join(labels[p]),signature=json.dumps(ids[p]['signature']),active_frames=active_counts[p],distinct_rounded_values=len(active_values[p]),complete_episodes=len(durations[p]),median_duration_s=float(np.median(durations[p])*dt) if durations[p] else None) for p in sorted(active_counts)]
    table(out/'temporal_identities.csv',temporal)
    table(out/'identity_dictionary.csv',[dict(id=p,label='/'.join(labels[p]),signature=json.dumps(ids[p]['signature']),rules=json.dumps(ids[p]['rules'])) for p in sorted(ids)])
    summary=dict(steps=N,sim_seconds=N*dt,seed=meta['seed'],heading_deg=meta['heading_deg'],distance_m=float(np.linalg.norm(np.diff(pos,axis=0),axis=1).sum()),events=sum(events.values()),activation_events=events[True],deactivation_events=events[False],registered_identities=len(ids),active_identities=len(active_counts),distinct_rounded_values=sum(map(len,values.values())),distinct_active_rounded_value_identity_pairs=sum(map(len,active_values.values())),distinct_active_source_value_pairs=len({(labels[p],v) for p,vs in active_values.items() for v in vs}),multi_value_identities=sum(len(x)>1 for x in active_values.values()),max_distinct_rounded_values_per_active_identity=max(map(len,active_values.values()),default=0),complete_episodes=sum(map(len,durations.values())),patterns=len(final),split_step=split,holdout_frames=H,guard_frames=guard)
    for k in KINDS:
        rr=[r for r in final_rows if r['transition']==k]; summary[k+'_sets']=len(rr); summary[k+'_unique_contexts']=len(unique[k]); summary[k+'_repeated_support_share']=ratio(sum(r['distinct_support']>=2 for r in rr),len(rr))
    # Context associations and strict preceding context separately. Target-source filtering is implicit in all stored activation cores; exact baseline explicitly filters it.
    targets=sorted(set(np.flatnonzero(Y.any(axis=0)))|{p for s in snapshots.values() for p in s}); strict=np.where(T<np.arange(H)[:,None],T,-1)
    ev=[]; per=[]; models={'targets':targets}; frozen=snapshots[split]; lastpred={}
    for c in checkpoints:
        models['cores']=snapshots[c]
        for tag,mat in [('same_snapshot',T),('strict_past',strict)]:
            a,b,pred=evaluate(mat,Y,P,valid,models,labels,tag,c); ev.append(a); per+=b
            if c==split and tag=='same_snapshot': lastpred=pred
    models['cores']=frozen
    # Exact context baseline: only matches the complete source-filtered context.
    exact_tp=exact_n=0
    for i,p in zip(*np.nonzero(Y&valid[:,None])):
        c=tuple(int(q) for q in np.flatnonzero(T[i]>=0) if labels[q]!=labels[p]); exact_tp+=c in training_exact[p]; exact_n+=1
    summary['exact_context_hits']=exact_tp; summary['exact_context_positives']=exact_n; summary['exact_context_recall']=ratio(exact_tp,exact_n)
    single={p:dict([min(cs.items(),key=lambda x:(-x[1],x[0]))]) for p,cs in frozen.items() if cs}
    a,b,_=evaluate(T,Y,P,valid,{'targets':targets,'cores':single},labels,'single_strongest_core',split); ev.append(a); per+=b
    null_shifts=[]
    for seed in range(8675309,8675314):
        nt,ny,npres,nvalid,shifts=shifted((Y,P),groups,seed,guard,meta['event_buffer_limit']); a,b,_=evaluate(nt,ny,npres,nvalid,models,labels,'shifted_test_'+str(seed),split); ev.append(a); per+=b; real_on_mask,_,_=evaluate(T,Y,P,nvalid,models,labels,'real_test_mask_'+str(seed),split); ev.append(real_on_mask); null_shifts.append({'seed':seed,'shifts':shifts})
    write(out/'null_shifts.json',null_shifts); table(out/'heldout_evaluation.csv',ev); table(out/'heldout_by_target.csv',per)
    # Block summaries: no IID-event confidence intervals.
    blocks=[]; block=max(1,round(60/dt))
    for start in range(guard,H,block):
        stop=min(H,start+block); a=slice(start,stop); counts=np.zeros(4,dtype=np.int64)
        for p,q in lastpred.items():
            y=Y[a,p]; eligible=P[a,p]|y; z=q[a]; counts += [np.count_nonzero(eligible&z&y),np.count_nonzero(eligible&z&~y),np.count_nonzero(eligible&~z&y),np.count_nonzero(eligible&~z&~y)]
        blocks.append(dict(start_step=split+start,end_step_exclusive=split+stop,**stats(*counts)))
    table(out/'heldout_blocks.csv',blocks)
    # Strict order observations, alternatives and unique held-out positive support.
    orders=[]; alt=[]; order_groups=[]; alt_groups=[]
    for p,cs in sorted(frozen.items()):
        cores=sorted(cs); hits=[match(T,c)&Y[:,p]&valid for c in cores]; nmatch=np.sum(hits,axis=0) if hits else np.zeros(H)
        unique_branches=0
        for c,h in zip(cores,hits):
            un=int((h&(nmatch==1)).sum()); unique_branches+=un>0; alt.append(dict(target=p,core=' '.join(map(str,c)),training_support=cs[c],positive_matches=int(h.sum()),exclusive_positive_matches=un))
            if len(c)<2: continue
            ix=np.flatnonzero(match(strict,c)&valid&(P[:,p]|Y[:,p])); times=strict[ix][:,list(c)]; perm=np.argsort(times,axis=1); sortedtimes=np.take_along_axis(times,perm,axis=1); ok=(np.diff(sortedtimes,axis=1)>0).all(axis=1); cnt=Counter(); positive=Counter()
            for i,order in zip(ix[ok],perm[ok]):
                key=tuple(c[q] for q in order); cnt[key]+=1; positive[key]+=int(Y[i,p])
            recurring=sum(v>=2 for v in positive.values()); order_groups.append(dict(target=p,core=' '.join(map(str,c)),size=len(c),positive_orders=sum(v>0 for v in positive.values()),repeated_positive_orders=recurring))
            for seq,n in sorted(cnt.items()): orders.append(dict(target=p,core=' '.join(map(str,c)),order=' '.join(map(str,seq)),positive=positive[seq],eligible_occurrences=n,positive_rate=ratio(positive[seq],n)))
        if len(cores)>=2: alt_groups.append(dict(target=p,cores=len(cores),unique_branches=unique_branches))
    table(out/'orders.csv',orders); table(out/'order_groups.csv',order_groups); table(out/'alternatives.csv',alt); table(out/'alternative_groups.csv',alt_groups)
    summary.update(order_cores_with_positive=sum(r['positive_orders']>0 for r in order_groups),order_cores_with_multiple_repeated=sum(r['repeated_positive_orders']>=2 for r in order_groups),order_cores_size4_multiple_repeated=sum(r['size']>=4 and r['repeated_positive_orders']>=2 for r in order_groups),alternative_targets=len(alt_groups),alternative_targets_two_unique=sum(r['unique_branches']>=2 for r in alt_groups))
    # Chaining: strict contexts, all conditions present, previously observed target is a member of successor core at that recorded time. Greedy deterministic observed path, not forward prediction.
    hz=max(1,round(.5/dt)); spacing=max(1,round(10/dt)); train_counts=Counter(p for (t,p,on),n in expected.items() if t<split and on); ranking=sorted(targets,key=lambda p:(-train_counts[p],p)); candidates={p:np.zeros(H,bool) for p in targets}; cm={}
    for p,cs in frozen.items():
        if p not in candidates: continue
        for c in cs:
            cm[p,c]=match(strict,c); candidates[p]|=cm[p,c]
    def futures(i):
        ij,pj=np.nonzero(Y[i+1:min(i+hz+1,H)]); return [(i+1+int(j),int(p)) for j,p in zip(ij,pj)]
    chainrows=[]; chainsteps=[]
    for i in range(guard,H-5*hz,spacing):
        proposed={p for p in targets if candidates[p][i]}; fut=futures(i); realized={p for _,p in fut}&proposed; base=set(ranking[:len(proposed)]); pathseq=[]; last=i; prior=None; used=set()
        for depth in range(5):
            choice=None
            for t,p in futures(last):
                if p in used: continue
                if prior is None:
                    if p in proposed:
                        c=next(c for c in sorted(frozen[p]) if cm[p,c][i]); choice=(t,p,c,i); break
                else:
                    for c in sorted(frozen.get(p,{})):
                        if prior in c and cm[p,c][t] and strict[t,prior]==last:
                            choice=(t,p,c,t); break
                    if choice: break
            if not choice: break
            t,p,c,eval_t=choice; used.add(p); pathseq.append(p); chainsteps.append(dict(start_step=split+i,depth=depth+1,event_step=split+t,target=p,core=' '.join(map(str,c)),context_step=split+eval_t)); last=t; prior=p
        chainrows.append(dict(start_step=split+i,proposed=len(proposed),realized=len(realized),baseline_realized=len({p for _,p in fut}&base),chain_length=len(pathseq),chain=' '.join(map(str,pathseq))))
    table(out/'chains.csv',chainrows); table(out/'chain_steps.csv',chainsteps); summary.update(chain_starts=len(chainrows),chain_length_5=sum(r['chain_length']==5 for r in chainrows),chain_candidate_precision=ratio(sum(r['realized'] for r in chainrows),sum(r['proposed'] for r in chainrows)),chain_prevalence_precision=ratio(sum(r['baseline_realized'] for r in chainrows),sum(r['proposed'] for r in chainrows)))
    # Exploratory independent contact outcome; select strongest eligible association using TRAINING contexts only, not test outcome. Report crude held-out association, no causal claim.
    train_candidates=[(n,p,c) for p,cs in frozen.items() for c,n in cs.items() if labels[p]!=('SM','touch','hit') and all(labels[q]!=('SM','touch','hit') for q in c)]
    if train_candidates and H>hz:
        _,p,c=min(train_candidates,key=lambda x:(-x[0],x[1],x[2])); q=match(strict,c); future=np.zeros(H,bool)
        for h in range(1,hz+1): future[:-h]|=contact[split+h:]
        eligible=valid&(np.arange(H)<H-hz); outcome=[]
        for b in (True,False):
            mask=eligible&(q==b); outcome.append(dict(target=p,core=' '.join(map(str,c)),matched=b,frames=int(mask.sum()),future_contact_frames=int((mask&future).sum()),rate=ratio((mask&future).sum(),mask.sum())))
        table(out/'exploratory_contact.csv',outcome)
    write(out/'summary.json',summary); table(out/'summary.csv',[summary]);
    table(out/'temporal_sample.csv',[dict(step=t,source='/'.join(label),values=json.dumps(v),active_id=next((p for p,on in tr if on and labels[p]==label),None)) for t,vals,tr in example_frames for label,v in sorted(vals.items())]); plots(path,out,meta,summary,temporal,ev,example_frames,order_groups,orders,alt,chainrows,chainsteps,pos,final_rows)
    report(out,summary,integrity,ev)
    print('  analysis complete:',out,flush=True)
    return summary

def plots(path,out,meta,s,temporal,ev,frames,order_groups,orders,alt,chainrows,chainsteps,pos,final_rows):
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'figure.dpi':130})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/(name+'.pdf'),bbox_inches='tight'); fig.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight'); plt.close(fig)
    progress=list(csv.DictReader((path/'progress.csv').open(encoding='utf8'))); t=np.array([float(r['sim_seconds'])/60 for r in progress]); fig,ax=plt.subplots(2,1,figsize=(3.45,3.8),sharex=True)
    for key,label in [('identities','Registered identities'),('patterns','Patterns'),('activation_sets','Activation sets')]: ax[0].plot(t,[int(r[key]) for r in progress],label=label)
    ax[0].legend(frameon=False); ax[0].set_ylabel('Count'); ax[1].plot(t,[int(r['deactivation_sets']) for r in progress],label='Deactivation sets'); ax[1].set_ylabel('Deactivation sets'); ax[1].set_xlabel('Simulation time (min)'); save(fig,'structural_growth')
    fig,ax=plt.subplots(figsize=(3.45,2.4)); rr=[r for r in ev if r['mode']=='same_snapshot']; x=[r['checkpoint_steps']*meta['dt']/60 for r in rr];
    for k,label in [('recall','Coverage'),('fpr','False-positive rate'),('precision','Precision')]: ax.plot(x,[100*r[k] if r[k] is not None else np.nan for r in rr],'.-',label=label)
    ax.set_ylim(0,103); ax.set_xlabel('Experience before freezing (min)'); ax.set_ylabel('Held-out rate (%)'); ax.legend(frameon=False); save(fig,'condition_refinement')
    fig,ax=plt.subplots(figsize=(3.45,3.4));
    for a,b in meta['walls']: ax.plot([a[0],b[0]],[a[1],b[1]],color='black',lw=.8)
    ax.plot(pos[:,0],pos[:,1],lw=.25,alpha=.5); ax.scatter(*pos[0],s=12,label='Start'); ax.set_aspect('equal'); ax.invert_yaxis(); ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.legend(frameon=False); save(fig,'trajectory')
    # Plot actual descriptor data and source-specific active identity intervals, not a synthetic waveform.
    fig,axs=plt.subplots(4,1,figsize=(3.45,4.0),sharex=True,gridspec_kw={'height_ratios':[2,1,2,1]}); times=np.array([t for t,_,_ in frames])*meta['dt']; times-=times[0] if len(times) else 0
    idlabel={r['id']:r['label'] for r in temporal}; names=[('SM','visual','0'),('SM','visual','open')]
    for j,label in enumerate(names):
        v=np.array([vals.get(label,(np.nan,)*4) for _,vals,_ in frames]); a=axs[j*2]; b=axs[j*2+1];
        for k,l in enumerate(['X mean','Y mean','Amplitude','Count']):
            if k==3: continue
            a.plot(times,v[:,k],label=l,lw=.9)
        a.set_ylabel('Wall' if j==0 else 'Open space'); a.legend(frameon=False,ncol=3,loc='upper right',fontsize=6)
        active=[next((p for p,on in tr if on and idlabel.get(p)=='/'.join(label)),0) for _,_,tr in frames]; palette=plt.get_cmap('tab20');
        if len(active):
            start=0
            for i in range(1,len(active)+1):
                if i==len(active) or active[i]!=active[start]:
                    p=active[start]; end=times[i] if i<len(times) else times[-1]+meta['dt']; b.axvspan(times[start],end,color=palette(p%20) if p else '#eeeeee',lw=0); 
                    if i-start>=5 and p: b.text((times[start]+end)/2,.5,str(p),ha='center',va='center',fontsize=6)
                    start=i
        b.set_yticks([]); b.set_ylabel('ID'); b.set_ylim(0,1)
    axs[-1].set_xlabel('Time from sample start (s)'); save(fig,'temporal_organization')
    # Select illustrative cases by deterministic, disclosed rules; do not cherry-pick by prediction quality.
    candidates=[r for r in order_groups if r['size']>=4 and r['repeated_positive_orders']>=2]; candidates.sort(key=lambda r:(-r['repeated_positive_orders'],r['target'],r['core'])); sample_order=[]
    if candidates:
        o=candidates[0]; sample_order=sorted([r for r in orders if r['target']==o['target'] and r['core']==o['core'] and r['positive']>=2],key=lambda r:(-r['positive'],r['order']))[:2]
    grouped=defaultdict(list)
    for r in alt:
        if r['exclusive_positive_matches']>0: grouped[r['target']].append(r)
    aa=[(p,rr) for p,rr in grouped.items() if len(rr)>=2]; aa.sort(key=lambda x:(-sum(r['exclusive_positive_matches'] for r in x[1]),x[0])); sample_alt=sorted(aa[0][1],key=lambda r:(-r['exclusive_positive_matches'],r['core']))[:2] if aa else []
    best=min(chainrows,key=lambda r:(-r['chain_length'],r['start_step'])) if chainrows else None; sample_chain=[r for r in chainsteps if best and r['start_step']==best['start_step']]
    write(out/'figure_examples.json',{'selection':'Illustrative retrospective examples: most repeated strict orders (size >=4), largest total exclusive positive counts among targets with >=2 branches, earliest longest greedy observed chain; ties resolved lexicographically.','orders':sample_order,'alternatives':sample_alt,'chain':sample_chain})
    fig,axs=plt.subplots(3,1,figsize=(3.45,3.6));
    for a in axs: a.axis('off')
    for a,title,rs in [(axs[0],'(a) Strict temporal order',sample_order),(axs[1],'(b) Alternative condition sets',sample_alt)]:
        a.text(0,1,title,transform=a.transAxes,weight='bold',va='top')
        if not rs: a.text(0,.4,'No qualifying example',transform=a.transAxes)
        for j,r in enumerate(rs):
            c=r.get('order',r['core']); text=c+'  →  '+str(r['target']); y=.67-j*.34
            a.text(.02,y,text,transform=a.transAxes,fontsize=8,bbox=dict(boxstyle='round,pad=.25',fc='#e8f0f3',ec='none')); desc=(f"{r['positive']}/{r['eligible_occurrences']} eligible contexts" if 'positive' in r else f"{r['positive_matches']} matches; {r['exclusive_positive_matches']} exclusive")
            a.text(.02,y-.17,desc,transform=a.transAxes,fontsize=7)
    a=axs[2]; a.text(0,1,'(c) Observed composition',transform=a.transAxes,weight='bold',va='top')
    if sample_chain:
        xs=np.linspace(.09,.91,len(sample_chain)); first=sample_chain[0]['event_step']
        for j,(x,r) in enumerate(zip(xs,sample_chain)):
            a.text(x,.59,str(r['target']),ha='center',va='center',transform=a.transAxes,bbox=dict(boxstyle='circle,pad=.3',fc='#e8f0f3',ec='#557488')); a.text(x,.30,f"{(r['event_step']-first)*meta['dt']*1000:.0f}",ha='center',transform=a.transAxes,fontsize=7)
            if j: a.annotate('',xy=(x-.065,.59),xytext=(xs[j-1]+.065,.59),xycoords=a.transAxes,arrowprops=dict(arrowstyle='->',lw=.8))
        a.text(.5,.10,'Relative event time (ms)',ha='center',transform=a.transAxes,fontsize=7)
    else: a.text(0,.4,'No qualifying chain',transform=a.transAxes)
    save(fig,'structural_properties')

def report(out,summary,integrity,ev):
    def tbl(rows):
        if not rows:return '<p>No eligible data.</p>'
        keys=list(rows[0]); return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{r[k]:.6g}' if isinstance(r[k],float) else str(r[k]))+'</td>' for k in keys)+'</tr>' for r in rows)+'</tbody></table></div>'
    links=' '.join(f'<a href="{html.escape(p.name)}">{html.escape(p.name)}</a>' for p in sorted(out.iterdir()) if p.suffix in ('.csv','.json','.pdf'))
    text='''<!doctype html><meta charset="utf-8"><title>Structural agent | analysis</title><style>body{font:15px system-ui;max-width:1080px;margin:32px auto;padding:0 16px;color:#17212b}h1,h2{color:#193849}table{border-collapse:collapse;font-size:12px}th,td{padding:5px 8px;border-bottom:1px solid #ddd;text-align:right}th{background:#edf1f3}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}img{width:min(100%,550px)}a{display:inline-block;margin:4px}p{line-height:1.55}</style><h1>Structural agent — recorded-run analysis</h1><p>One chronological simulation history; held-out associations are not causal or proof of generalization to new environments. Strict-past matching is reported separately from same-snapshot matching. Shifted controls test frozen cores against shifted held-out events, not re-learned null models. Chains are retrospective, greedy observed paths; depth five is an analysis bound, not a memory cap.</p>'''
    text+='<h2>Summary</h2>'+tbl([{'metric':k,'value':v} for k,v in summary.items()])+'<h2>Integrity</h2>'+tbl([{'check':k,'value':v} for k,v in integrity.items()])+'<h2>Held-out evaluation</h2>'+tbl(ev)
    for name in ['trajectory','temporal_organization','structural_growth','condition_refinement','structural_properties']:text+=f'<h2>{name.replace("_"," ").title()}</h2><img src="{name}.png">'
    text+='<h2>Machine-readable outputs</h2>'+links; (out/'report.html').write_text(text,encoding='utf8')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('folder',nargs='?',type=Path,help='Experiment directory or individual run. Default: latest completed experiment under results/'); p.add_argument('--output',type=Path); a=p.parse_args()
    root=a.folder
    if root is None:
        roots=sorted((ROOT/'results').glob('experiment_*'),reverse=True); roots=[r for r in roots if r.is_dir() and (r/'batch_status.json').is_file()]; need(bool(roots),'No experiments found. Run run_experiment.bat first, or pass a folder.'); root=roots[0]
    root=root.resolve(); runs=[root] if (root/'checkpoint.json').is_file() else sorted(r for r in root.glob('run_*') if (r/'checkpoint.json').is_file()); need(bool(runs),'No runs found')
    dest=(a.output or root/'paper_analysis').resolve(); dest.mkdir(parents=True,exist_ok=False)
    summaries=[]
    for r in runs:
        print('Analyzing',r,flush=True); summaries.append({'run':r.name,**run(r,dest/r.name)})
    table(dest/'summary.csv',summaries); write(dest/'summary.json',summaries); print('Results:',dest,flush=True)
if __name__=='__main__': main()
