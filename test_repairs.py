"""Synthetic regression tests for repaired branches; not scientific data."""
from types import SimpleNamespace
from Long_term_memory_functionsv9 import Pattern

def key(s): return (('test','source',s),(True,))
a,b,c,d,e=map(key,'ABCDE')
p=Pattern.__new__(Pattern); p.labels=e[0]; p.rules={'test':True}
assert p._deactivation_context(({a,b,e},{a:1,b:4,e:2}))==({b},{b:4})
assert p._deactivation_context(({a,e},{a:1,e:2})) is None
assert p._deactivation_context(({a,b},{a:1,b:4}))==({a,b},{a:1,b:4})
assert p.deactivation_onset_missing_count==1 and p.deactivation_skipped_count==1
# Two fully matched alternatives with a shared core, both equally recent.
def run(s1,s2,new):
    p=Pattern.__new__(Pattern); p.labels=e[0]; p.rules={'test':True}
    seq={1:(set(s1),dict.fromkeys(s1,1)),2:(set(s2),dict.fromkeys(s2,2))}
    sel=[[set(s1),[1]],[set(s2),[2]]]
    p.update_selections(1,sel,seq,3,(set(new),dict.fromkeys(new,3)),[],[],[])
    assert p.tie_resolved_count==1 and any(3 in ts for _,ts in sel)
    assert all(core <= seq[t][0] for core,ts in sel for t in ts)
    return p,sel
p,sel=run({a,b},{b,c},{a,b,c}); assert sel==[[{b},[1,2,3]]] and p.tie_merge_count==1
p,sel=run({a,b},{c,d},{a,b,c,d}); assert len(sel)==2 and p.tie_assign_count==1
print('PASS: deactivation timestamps, empty/missing onset, tied merge, distinct alternatives, support integrity.')
