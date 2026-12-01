"""Compare a generated run summary and held-out table to the included reference. No hardcoded research numbers."""
import argparse,csv,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def run_dir(p):
    if (p/'summary.json').is_file() and (p/'heldout_evaluation.csv').is_file(): return p
    if (p/'run_01'/'heldout_evaluation.csv').is_file(): return p/'run_01'
    if (p/'paper_analysis'/'run_01'/'heldout_evaluation.csv').is_file(): return p/'paper_analysis'/'run_01'
    raise SystemExit('Specify an analyzed run, paper_analysis, or experiment directory.')
def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('folder',type=Path); a=ap.parse_args(); actual=run_dir(a.folder); reference=ROOT/'reference_results'/'run_01'; output=actual/'reference_comparison.csv'; result=[]
    def compare(group,name,x,y):
        if isinstance(x,(float,int)) and isinstance(y,(float,int)):
            delta=y-x; same=math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-9) if isinstance(x,float) or isinstance(y,float) else x==y
        else: delta=''; same=x==y
        result.append(dict(group=group,metric=name,reference=x,actual=y,delta=delta,match=same))
    x=json.loads((reference/'summary.json').read_text()); y=json.loads((actual/'summary.json').read_text())
    for key in sorted(set(x)|set(y)): compare('summary',key,x.get(key),y.get(key))
    def entries(path):
        with path.open(newline='') as f: return {(r['mode'],r['checkpoint_steps']):r for r in csv.DictReader(f)}
    x=entries(reference/'heldout_evaluation.csv'); y=entries(actual/'heldout_evaluation.csv')
    def val(r,k):
        try: return float(r[k]) if r[k] else None
        except (KeyError,ValueError): return r.get(k)
    for key in sorted(set(x)|set(y)):
        a=x.get(key,{}); b=y.get(key,{})
        for k in sorted((set(a)|set(b))-{'mode','checkpoint_steps'}): compare('/'.join(key),k,val(a,k),val(b,k))
    # Compare every numeric/structural field of the cycle analysis, including
    # checkpoint counts, example IDs/timestamps and paired shift offsets.
    def walk(group, key, a, b):
        if isinstance(a,dict) and isinstance(b,dict):
            for k in sorted(set(a)|set(b)): walk(group,f'{key}/{k}',a.get(k),b.get(k))
        elif isinstance(a,list) and isinstance(b,list):
            compare(group,key+'/length',len(a),len(b))
            for i,(x,y) in enumerate(zip(a,b)): walk(group,f'{key}/{i}',x,y)
        else: compare(group,key,a,b)
    for name in ('cycles.json','cycle_sensitivity.json','cycle_example.json'):
        rp=reference/'cycles'/name; apath=actual/'cycles'/name
        if rp.is_file() and apath.is_file():
            walk('cycles',name,json.loads(rp.read_text(encoding='utf8')),json.loads(apath.read_text(encoding='utf8')))
        elif rp.is_file(): compare('cycles',name+'/present',True,False)
    with output.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
    print(f'{sum(r["match"] for r in result)}/{len(result)} numeric or exact comparisons match. Report: {output}')
    print('Discrepancies are reported, not silently corrected; platform and input differences can change trajectories.')
if __name__=='__main__': main()
