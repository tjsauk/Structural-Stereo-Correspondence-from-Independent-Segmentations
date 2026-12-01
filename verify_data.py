"""Verify committed data, recompute descriptors, and reconstruct all pattern states."""
import argparse, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from experiment import read_gz, atom_json

def verify_run(path):
    checkpoint=json.loads((path/'checkpoint.json').read_text()); count=checkpoint['chunks']
    ids={r['id']:r for r in map(json.loads,(path/'identities.jsonl').read_text().splitlines())}
    states={}; contexts={}; events=0; semantic=0; updates=0; frames=0; expected_t=0; errors=[]; subset_violations=0; eligible_targets=Counter(); seen_targets=Counter()
    for i in range(count):
        prefix=path/'chunks'/f'{i:06d}';
        rows=list(read_gz(prefix.with_name(prefix.name+'_frames.jsonl.gz')))
        with np.load(prefix.with_name(prefix.name+'_fields.npz'),allow_pickle=False) as data:
            vals=data['values']; offsets=data['offsets']
            assert offsets[0]==0 and offsets[-1]==len(vals) and np.all(np.diff(offsets)>=0)
            for r in rows:
                assert r['t']==expected_t, (r['t'],expected_t); expected_t+=1; frames+=1; events+=len(r['events'])
                assert all(x[0] in ids for x in r['events']); assert all(x[0] in ids for x in r['activation_buffer']); assert all(x[0] in ids and x[2] in ids for x in r['trackers'])
                if r['semantic_eligible']:
                    semantic+=len(r['events'])
                    for event in r['events']: eligible_targets[(r['t'],event[0],event[1])]+=1
                for f in r['fields']:
                    j=f['index']; z=vals[offsets[j]:offsets[j+1]].reshape(f['shape']); X,Y=np.meshgrid(f['x'],f['y']); m=z>=.1
                    desc=None if not m.any() else [X[m].mean(),Y[m].mean(),z[m].mean(),m.sum()]
                    assert (desc is None)==(f['descriptor'] is None)
                    if desc is not None: assert np.allclose(desc,f['descriptor'],rtol=0,atol=1e-12), (r['t'],f['label'])
                if 'controller_map' in r:
                    cm=r['controller_map']; j=cm['signed_values_index']; k=cm['unknown_mask_index']; assert offsets[j+1]-offsets[j]==np.prod(cm['shape']); assert np.isin(vals[offsets[k]:offsets[k+1]],[0,1]).all()
        for r in read_gz(prefix.with_name(prefix.name+'_patterns.jsonl.gz')):
            updates+=1; pid=r['target']; t=r['t']; seen_targets[(t,pid,r['event_activation'])]+=1
            ctx=r['effective_context']; name='activation' if r['event_activation'] else 'deactivation'
            if ctx is not None:
                assert set(ctx['members'])=={k for k,_ in ctx['times']}, ('context timestamp mismatch',pid,t)
                assert all(v<=t for _,v in ctx['times']), ('future timestamp',pid,t)
                contexts[(pid,name,t)]=set(ctx['members'])
            for name in ('activation','deactivation'):
                k=(pid,name); st=states.setdefault(k,{'selections':[],'failed':[],'sequence_count':0})
                d=r[name]; sels=st['selections']; n=d['length']; sels=sels[:n]+[None]*max(0,n-len(sels))
                for change in d['changes']:
                    j=change['i']
                    if 'core' in change: sels[j]=[change['core'],change['times']]
                    else: sels[j][1].extend(change['append'])
                assert all(s is not None for s in sels); st['selections']=sels; st['sequence_count']=d['sequences']
                if 'failed' in d: st['failed']=d['failed']
    assert expected_t==checkpoint['last_committed_t']+1
    assert eligible_targets==seen_targets, 'Semantic event/update mismatch'
    if (path/'final_patterns.jsonl.gz').exists():
        for r in read_gz(path/'final_patterns.jsonl.gz'):
            for name in ('activation','deactivation'):
                s=states[(r['target'],name)]; expected=r[name]
                for k in ('selections','failed','sequence_count'): assert s[k]==expected[k], ('delta mismatch',r['target'],name,k)
                for core,ts in s['selections']:
                    for t in ts:
                        if not set(core).issubset(contexts.get((r['target'],name,t),set())): subset_violations+=1
    return {'run':path.name,'frames':frames,'events':events,'semantic_events':semantic,'pattern_updates':updates,'identity_count':len(ids),'pattern_count':len(states)//2,'support_subset_violations':subset_violations,'verified':True,'final_state_available':(path/'final_patterns.jsonl.gz').exists()}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('folder',type=Path); a=p.parse_args(); paths=[a.folder] if (a.folder/'checkpoint.json').exists() else sorted(a.folder.glob('run_*')); results=[]
    for r in paths:
        if not (r/'checkpoint.json').exists(): print(f'{r}: no committed data'); continue
        try: d=verify_run(r); print(json.dumps(d)); results.append(d)
        except Exception as e: print(f'{r}: FAILED {e}',file=sys.stderr); raise
    if not results: raise SystemExit('No committed data found')
    atom_json(a.folder/'verification.json',results)
if __name__=='__main__': main()
