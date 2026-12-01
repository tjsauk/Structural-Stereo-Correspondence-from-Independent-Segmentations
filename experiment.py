"""Reproducible, lossless recording of the supplied structural agent."""
import argparse, csv, gzip, hashlib, json, os, platform, random, subprocess, sys, time, traceback
from pathlib import Path
from collections import Counter
from datetime import datetime
import numpy as np
import simulation as sim
import Long_term_memory_functionsv9 as ltm

ROOT = Path(__file__).resolve().parent
DT = 1/30
RULE_NAMES = ['v0<v1','v0>v1','v0=v1','v0!=v1']
STATE_NAMES = ['sleep','hunger','boredom','physical_fatigue','mental_fatigue','physical_security','mental_security','movement_cos','movement_sin','movement_m_per_step','view_cos','view_sin']

def json_default(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,(set,frozenset)): return sorted(x,key=repr)
    if isinstance(x,Path): return str(x)
    raise TypeError(type(x))

def dumps(x): return json.dumps(x,default=json_default,ensure_ascii=True,separators=(',',':'),allow_nan=False)
def atom_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(dumps(obj)+'\n',encoding='utf8'); tmp.replace(path)
def json_gz(path, rows):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with gzip.open(tmp,'wt',encoding='utf8',compresslevel=3,newline='\n') as f:
        for row in rows: f.write(dumps(row)+'\n')
    tmp.replace(path)
def read_gz(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        for line in f: yield json.loads(line)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def freeze(x):
    if isinstance(x,(list,tuple)): return tuple(freeze(v) for v in x)
    if isinstance(x,np.generic): return x.item()
    return x

def make_agent(seed, heading=180, position=(6,5.5)):
    random.seed(seed); np.random.seed(seed)
    env=sim.Environment(str(ROOT/'koti pohjakuva.dxf'),spacing=.5)
    a=sim.Element(1,'box','controlled',heading,position,env,.2)
    env.add_element(a); env.add_element(sim.Element(2,'box','static',0,(6,5),env,.1))
    a.LTM.synchronous=True
    return env,a

def patterns(ep):
    return [p for d1 in ep.semantic_memory.patterns.values() for d2 in d1.values() for d3 in d2.values() for p in d3.values()]

class Recorder:
    def __init__(self, path, chunk=300):
        self.path=path; self.chunk=chunk; path.mkdir(parents=True,exist_ok=True)
        self.chunks=path/'chunks'; self.chunks.mkdir(exist_ok=True)
        self.identity_file=(path/'identities.jsonl').open('w',encoding='utf8',newline='\n')
        self.ids={}; self.cache={}; self.frames=[]; self.updates=[]; self.fields=[]; self.field_offsets=[0]; self.block=0; self.last_committed=-1
        self.total_events=0; self.total_semantic=0; self.total_distance=0.; self.last_position=None; self.event_types=Counter(); self.source_events=Counter()
        self.last_frame=None; self.metrics=[]; self.start=time.monotonic()
        self.csv=(path/'progress.csv').open('w',encoding='utf8',newline=''); self.writer=None
    def idkey(self,key,rules=None):
        key=freeze(key)
        if key not in self.ids:
            k=len(self.ids)+1; self.ids[key]=k
            # Store exact rule format; tuple-of-tuples for vectors, scalar bool tuple otherwise.
            sig=key[1]
            if rules is None:
                rules=None if sig is None else dict(zip(RULE_NAMES,sig))
            self.identity_file.write(dumps({'id':k,'label':key[0],'signature':sig,'rules':rules})+'\n')
        return self.ids[key]
    def identity(self,label,rules):
        if rules is None: sig=None
        elif any(isinstance(v,list) for v in rules.values()): sig=tuple(v for group in rules.values() for v in group)
        else: sig=tuple(rules.values())
        return self.idkey((label,sig),rules)
    def buffer(self,b): return [[self.identity(label,rules),int(t)] for label,rules,t in b]
    def snapshot(self,ep,snapshot,vector,events,eligible):
        t=int(vector[-1]); a=ep.agent
        field_meta=[]; descriptors={tuple(label):key for key,points,label in ep.point_memory.get(t,[])}
        for obs in snapshot:
            label=tuple(obs.labels[:3]); X,Y=obs.getnonflat('position'); Z=np.asarray(obs.getnonflat('value'),dtype=np.float64)
            X=np.asarray(X); Y=np.asarray(Y)
            # Original regular grids are stored losslessly: grid axes and row-major full amplitude array.
            if X.shape != Z.shape or Y.shape != Z.shape or not np.array_equal(X,np.broadcast_to(X[0,:],X.shape)) or not np.array_equal(Y,np.broadcast_to(Y[:,0,None],Y.shape)):
                raise ValueError('Non-regular field grid')
            fi=len(self.fields); flat=Z.ravel().copy(); self.fields.append(flat); self.field_offsets.append(self.field_offsets[-1]+len(flat))
            field_meta.append({'label':label,'index':fi,'x':X[0,:],'y':Y[:,0],'shape':Z.shape,'role':obs.getnonflat('role'),'stimulus':obs.getnonflat('stimulus'),'descriptor':descriptors.get(label)})
        trackers=[]
        for label,(inst,active,used) in ep.old_instances.items():
            trackers.append([self.identity(label,inst.get_rules()),bool(active),self.identity(label,used),inst.stimulus])
        ev=[[self.identity(label,rules),bool(active),stimulus] for label,stimulus,active,rules in events]
        for (label,stimulus,active,rules) in events:
            self.event_types[bool(active)]+=1; self.source_events['/'.join(label)]+=1
        self.total_events+=len(ev); self.total_semantic+=len(ev) if eligible else 0
        pos=a.coordinates.copy()
        if self.last_position is not None: self.total_distance+=float(np.linalg.norm(pos-self.last_position))
        self.last_position=pos
        row={'t':t,'position':pos,'heading':a.heading,'applied_controls':a.controls[:],'vector':vector[:-1], 'needs_unrounded':a.needs[:], 'fields':field_meta,'trackers':trackers,'events':ev,'activation_buffer':self.buffer(ep.event_buffer),'semantic_eligible':eligible,'rays':a.last_rays}
        self.frames.append(row); self.last_frame=row
    def pattern(self,p,t,evaluation):
        pid=self.identity(p.labels,p.rules)
        row={'t':int(t),'target':pid,'event_activation':bool(evaluation)}
        sequences=p.activation_sequences if evaluation else p.deactivation_sequences
        effective=sequences.get(t)
        row['effective_context']=None if effective is None else {'members':sorted(self.idkey(k) for k in effective[0]),'times':sorted([self.idkey(k),int(v)] for k,v in effective[1].items())}
        # Delta stream: core ordering preserved; times append or reset. Reconstructs every state exactly.
        for name in ('activation','deactivation'):
            sel=getattr(p,name+'_selection'); failed=getattr(p,'failed_'+name+'_selection'); seq=getattr(p,name+'_sequences')
            old=self.cache.get((pid,name),([],None)); prev,prevfailed=old
            new=[]; changes=[]
            for i,(core,ts) in enumerate(sel):
                c=sorted(self.idkey(k) for k in core); n=len(ts)
                prior=prev[i] if i<len(prev) else None
                if prior is not None and prior[0]==c and prior[1] is ts and n>=prior[2]:
                    if n!=prior[2]: changes.append({'i':i,'append':ts[prior[2]:]})
                else: changes.append({'i':i,'core':c,'times':list(ts)})
                new.append((c,ts,n))
            fail=[sorted(self.idkey(k) for k in c) for c in failed]
            state={'length':len(sel),'sequences':len(seq),'changes':changes}
            if fail!=prevfailed: state['failed']=fail
            self.cache[(pid,name)]=(new,fail)
            row[name]=state
        row['diagnostics']={k:getattr(p,k,0) for k in ('tie_noop_count','empty_timing_count','deactivation_skipped_count','deactivation_onset_missing_count','tie_resolved_count','tie_merge_count','tie_assign_count','tie_new_count')}
        self.updates.append(row)
    def after_step(self,a):
        if self.last_frame is not None:
            self.last_frame['next_controls']=a.controls[:]
            self.last_frame['next_request']=getattr(a,'last_request',None)
            self.last_frame['needs_after']=a.needs[:]
            X,Y,Z,mask=a.STM.last_controller_input
            indices=[]
            for values in (Z,mask):
                indices.append(len(self.fields)); flat=np.asarray(values,dtype=np.float64).ravel().copy(); self.fields.append(flat); self.field_offsets.append(self.field_offsets[-1]+len(flat))
            self.last_frame['controller_map']={'x_relative':X[0,:],'y_relative':Y[:,0],'shape':Z.shape,'signed_values_index':indices[0],'unknown_mask_index':indices[1]}
        # Only the previous 30 spatial samples are read by implemented contact recall.
        t=a.STM.encoder-1
        a.LTM.point_memory.pop(t-30,None)
        # Full history is on disk. Live algorithm does not call unused goal_in_resolved().
        a.LTM.instance_buffer.pop(t-1,None)
        if len(self.frames)>=self.chunk: self.commit(a)
    def commit(self,a):
        if not self.frames: return
        prefix=self.chunks/f'{self.block:06d}'
        framefile=prefix.with_name(prefix.name+'_frames.jsonl.gz'); updatefile=prefix.with_name(prefix.name+'_patterns.jsonl.gz'); fieldfile=prefix.with_name(prefix.name+'_fields.npz')
        self.identity_file.flush()
        json_gz(framefile,self.frames); json_gz(updatefile,self.updates)
        tmp=fieldfile.with_suffix('.tmp');
        with tmp.open('wb') as f: np.savez_compressed(f,values=np.concatenate(self.fields) if self.fields else np.array([],dtype=np.float64),offsets=np.asarray(self.field_offsets,dtype=np.int64))
        tmp.replace(fieldfile)
        t=self.frames[-1]['t']; ps=patterns(a.LTM)
        row={'steps':t+1,'sim_seconds':(t+1)*DT,'elapsed_wall_seconds':round(time.monotonic()-self.start,3),'identities':len(self.ids),'patterns':len(ps),'activation_sets':sum(len(p.activation_selection) for p in ps),'deactivation_sets':sum(len(p.deactivation_selection) for p in ps),'condition_memberships':sum(len(c) for p in ps for kind in ('activation','deactivation') for c,_ in getattr(p,kind+'_selection')),'supports':sum(len(ts) for p in ps for kind in ('activation','deactivation') for _,ts in getattr(p,kind+'_selection')),'events':self.total_events,'semantic_events':self.total_semantic,'distance_m':self.total_distance,'tie_noops':sum(getattr(p,'tie_noop_count',0) for p in ps),'empty_timing_contexts':sum(getattr(p,'empty_timing_count',0) for p in ps),'skipped_deactivations':sum(getattr(p,'deactivation_skipped_count',0) for p in ps),'deactivation_missing_onset':sum(getattr(p,'deactivation_onset_missing_count',0) for p in ps),'ties_resolved':sum(getattr(p,'tie_resolved_count',0) for p in ps),'ties_merged':sum(getattr(p,'tie_merge_count',0) for p in ps),'ties_assigned':sum(getattr(p,'tie_assign_count',0) for p in ps),'ties_new':sum(getattr(p,'tie_new_count',0) for p in ps)}
        if self.writer is None: self.writer=csv.DictWriter(self.csv,fieldnames=list(row)); self.writer.writeheader()
        self.writer.writerow(row); self.csv.flush()
        self.last_committed=t
        atom_json(self.path/'checkpoint.json',{'last_committed_t':t,'chunks':self.block+1,'metrics':row})
        self.block+=1; self.frames=[]; self.updates=[]; self.fields=[]; self.field_offsets=[0]
        print(f"  {t+1:6d} steps | {row['sim_seconds']:7.1f} simulated s | {len(ps)} patterns | {row['activation_sets']+row['deactivation_sets']} sets | {row['elapsed_wall_seconds']:.1f} wall s",flush=True)
    def finish(self,a):
        self.commit(a)
        def final_rows():
            for p in patterns(a.LTM):
                r={'target':self.identity(p.labels,p.rules)}
                for name in ('activation','deactivation'):
                    seq=getattr(p,name+'_sequences'); sels=getattr(p,name+'_selection'); fail=getattr(p,'failed_'+name+'_selection')
                    violations=0; invalid_times=0; assigned=set()
                    for c,ts in sels:
                        for t in ts:
                            assigned.add(t)
                            if t not in seq: invalid_times+=1
                            elif not c.issubset(seq[t][0]): violations+=1
                    r[name]={'selections':[[sorted(self.idkey(k) for k in c),ts] for c,ts in sels],'failed':[sorted(self.idkey(k) for k in c) for c in fail],'sequence_count':len(seq),'assigned_unique_times':len(assigned),'unassigned_sequence_count':len(set(seq)-assigned),'support_subset_violations':violations,'invalid_support_times':invalid_times}
                yield r
        json_gz(self.path/'final_patterns.jsonl.gz',final_rows())
        atom_json(self.path/'event_counts.json',{'activation':self.event_types[True],'deactivation':self.event_types[False],'by_source':self.source_events})
        self.identity_file.close(); self.csv.close()

def run_one(path,steps,seed,heading,chunk,stop_file):
    path.mkdir(parents=True,exist_ok=True)
    env,a=make_agent(seed,heading)
    meta={'schema_version':2,'seed':seed,'heading_deg':heading,'initial_position':a.coordinates,'requested_steps':steps,'dt':DT,'static_object':{'position':[6,5],'side_m':.1},'agent_side_m':.2,'floor_size_m':env.size,'walls':env.borders,'state_names':STATE_NAMES,'rule_names':RULE_NAMES,'semantic_policy':'v2_corrected_synchronous','event_buffer_limit':50,'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'dependencies':{m:__import__('importlib.metadata',fromlist=['version']).version(m) for m in ('numpy','scipy','matplotlib','ezdxf')},'pythonhashseed':os.environ.get('PYTHONHASHSEED'),'source_sha256':{f:sha(ROOT/f) for f in ('experiment.py','simulation.py','memory_functions.py','Long_term_memory_functionsv9.py','koti pohjakuva.dxf')}}
    atom_json(path/'metadata.json',meta)
    rec=Recorder(path,chunk); a.LTM.recorder=rec; status='complete'; error=None; done=0
    try:
        for i in range(steps):
            if stop_file.exists(): status='stopped'; break
            env.update(); rec.after_step(a); done=i+1
    except KeyboardInterrupt: status='interrupted_mid_step'
    except Exception:
        status='failed'; error=traceback.format_exc(); print(error,file=sys.stderr,flush=True)
    finally:
        if status in ('failed','interrupted_mid_step'):
            # Do not publish a partially executed step. Already committed blocks are still valid.
            atom_json(path/'status.json',{'status':status,'steps_completed':done,'last_committed_t':rec.last_committed,'error':error})
            rec.identity_file.close(); rec.csv.close()
        else:
            # Ctrl+C inside step can leave partial state. Prefer STOP.txt; only finalize at step boundary.
            if len(rec.frames) and rec.frames[-1]['t']>=done:
                status='interrupted_mid_step'; rec.identity_file.close(); rec.csv.close()
            else: rec.finish(a)
            atom_json(path/'status.json',{'status':status,'steps_completed':done,'last_committed_t':rec.last_committed,'error':error})
    return 0 if status in ('complete','stopped') else 1

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--runs',type=int,default=1); ap.add_argument('--seconds',type=float,default=7200); ap.add_argument('--chunk',type=int,default=300); ap.add_argument('--output',type=Path); ap.add_argument('--one',action='store_true'); ap.add_argument('--seed',type=int,default=20261127); ap.add_argument('--heading',type=float,default=180); ap.add_argument('--stop-file',type=Path); args=ap.parse_args()
    if args.runs<1 or args.seconds<=0 or args.chunk<1: ap.error('positive runs, seconds, and chunk required')
    steps=max(1,round(args.seconds*30))
    if args.one:
        if args.output is None or args.stop_file is None: ap.error('--one requires --output and --stop-file')
        return run_one(args.output,steps,args.seed,args.heading,args.chunk,args.stop_file)
    out=(args.output or ROOT/'results'/datetime.now().strftime('experiment_%Y%m%d_%H%M%S')).resolve(); out.mkdir(parents=True,exist_ok=False)
    stop=out/'STOP.txt'; plan=[{'run':i+1,'seed':args.seed+i,'heading':(180+i*137.507764)%360} for i in range(args.runs)]
    atom_json(out/'experiment_plan.json',{'runs':plan,'steps_per_run':steps,'dt':DT,'chunk':args.chunk,'design':'single continuous corrected run by default; optional independent repeats; no knowledge used in control','semantic_policy':'v2_corrected_synchronous','analysis_protocol':'ANALYSIS_PLAN.md','training_checkpoint_fractions':[.1,.2,.3,.4,.5,.6,.7],'holdout_fraction':.3,'control_design':'offline independent circular source-stream shifts, reconstruct activation windows and warmup; evaluate separately by target and transition'})
    print(f'Output: {out}\nTo stop cleanly create empty STOP.txt in this directory.\n',flush=True)
    results=[]
    for r in plan:
        if stop.exists(): break
        p=out/f"run_{r['run']:02d}"; print(f"Run {r['run']}/{len(plan)} seed={r['seed']} heading={r['heading']:.2f}",flush=True)
        env=dict(os.environ,PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        cmd=[sys.executable,str(Path(__file__).resolve()),'--one','--output',str(p),'--seconds',str(args.seconds),'--chunk',str(args.chunk),'--seed',str(r['seed']),'--heading',str(r['heading']),'--stop-file',str(stop)]
        try: rc=subprocess.run(cmd,env=env).returncode
        except KeyboardInterrupt: stop.touch(); rc=130
        results.append({'run':r['run'],'returncode':rc,'status':json.loads((p/'status.json').read_text()) if (p/'status.json').exists() else {'status':'unknown'}}); atom_json(out/'batch_status.json',results)
        if rc==130: break
    print(f'Finished. Return the entire directory: {out}',flush=True)
    return int(any(r['returncode']!=0 for r in results))
if __name__=='__main__': sys.exit(main())
