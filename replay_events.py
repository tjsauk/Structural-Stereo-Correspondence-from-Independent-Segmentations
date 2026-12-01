"""Offline replay of recorded v2 relations, or a source-wise circular-shift null.
No controller or simulated agent is required; all inputs come from recorded data.
"""
import argparse, json, os, random, sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from experiment import Recorder, read_gz, json_gz, atom_json, freeze
import Long_term_memory_functionsv9 as ltm


def replay(source, out, mode, seed):
    if out.exists(): raise FileExistsError(out)
    meta=json.loads((source/'metadata.json').read_text());
    if meta.get('semantic_policy')!='v2_corrected_synchronous' and mode=='original': raise ValueError('Exact replay requires a v2 recording; use v1 for exact v1 replay.')
    checkpoint=json.loads((source/'checkpoint.json').read_text()); chunks=checkpoint['chunks']; n=checkpoint['last_committed_t']+1
    ids={r['id']:r for r in map(json.loads,(source/'identities.jsonl').read_text().splitlines())}
    def decode(i):
        r=ids[i]; rules=r['rules']; return tuple(r['label']),None if rules is None else {k:freeze(v) for k,v in rules.items()}
    decoded={i:decode(i) for i in ids}
    files=[source/'chunks'/f'{j:06d}_frames.jsonl.gz' for j in range(chunks)]
    rng=random.Random(seed); random.seed(meta['seed'] if mode=='original' else seed)
    shifts={}; shifted=defaultdict(list)
    if mode=='shift':
        for r in ids.values():
            label=tuple(r['label'])
            if label not in shifts: shifts[label]=rng.randrange(1,n) if n>1 else 0
        for f in files:
            for row in read_gz(f):
                for order,e in enumerate(row['events']):
                    label=decoded[e[0]][0]; t=(row['t']+shifts[label])%n
                    shifted[t].append((label,order,e))
    ep=SimpleNamespace(synchronous=True); ep.semantic_memory=ltm.SemanticMemory(ep); rec=Recorder(out); ep.recorder=rec
    # Preseed the same IDs to permit direct matching with original run. IDs of unseen-in-null instances remain in the dictionary.
    for i,r in sorted(ids.items()):
        assert rec.idkey((tuple(r['label']),freeze(r['signature'])),r['rules'])==i
    atom_json(out/'replay_metadata.json',{'source':str(source.resolve()),'mode':mode,'seed':seed,'steps':n,'source_shifts':[[list(k),v] for k,v in shifts.items()],'note':'same corrected v2 rule code; shift mode preserves within-source event timing modulo wrap; cross-source relationships disrupted; same-snapshot order sorted by source and original within-source order'})
    buf=[]; updates=0
    for j,f in enumerate(files):
        for row in read_gz(f):
            t=row['t']
            if mode=='original':
                ev=row['events']; ready=row['semantic_eligible']; event_buffer=[[decoded[i][0],decoded[i][1],time] for i,time in row['activation_buffer']]
            else:
                ev=[x[2] for x in sorted(shifted.pop(t,[]),key=lambda x:(x[0],x[1]))]; ready=len(buf)>=50; buf=buf[-50:]
                for i,active,stim in ev:
                    if active: buf.append([decoded[i][0],decoded[i][1],t])
                event_buffer=buf.copy()
            if ready:
                events=[[decoded[i][0],stim,active,decoded[i][1]] for i,active,stim in ev]
                ep.semantic_memory.process(events,t,event_buffer)
                updates+=len(events)
        json_gz(rec.chunks/f'{j:06d}_patterns.jsonl.gz',rec.updates); rec.updates=[]; rec.identity_file.flush()
        print(f'{mode}: chunk {j+1}/{chunks}, updates={updates}',flush=True)
    rec.finish(SimpleNamespace(LTM=ep)); atom_json(out/'status.json',{'status':'complete','updates':updates})
    if mode=='original' and (source/'final_patterns.jsonl.gz').exists():
        expected={r['target']:r for r in read_gz(source/'final_patterns.jsonl.gz')}
        actual={r['target']:r for r in read_gz(out/'final_patterns.jsonl.gz')}
        if actual!=expected: raise AssertionError('Replay final states differ from recorded final states')
        print('Exact replay final state match.',flush=True)

if __name__=='__main__':
    if os.environ.get('PYTHONHASHSEED')!='0':
        # Hash iteration can affect order in legacy code. Use same setting as experiment.
        import subprocess
        sys.exit(subprocess.run([sys.executable,*sys.argv],env=dict(os.environ,PYTHONHASHSEED='0')).returncode)
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run_folder',type=Path); p.add_argument('output_folder',type=Path); p.add_argument('--mode',choices=['original','shift'],default='original'); p.add_argument('--seed',type=int,default=8675309); a=p.parse_args(); replay(a.run_folder,a.output_folder,a.mode,a.seed)
