"""Run the complete manuscript analysis (base metrics, cycles and sensitivity)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import csv
import html

ROOT = Path(__file__).resolve().parent


def call(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                   cwd=ROOT, check=True)


def completed_runs(folder):
    folder = folder.resolve()
    runs = [folder] if (folder / 'checkpoint.json').is_file() else sorted(folder.glob('run_*'))
    runs = [p for p in runs if (p / 'checkpoint.json').is_file()]
    if not runs:
        raise ValueError(f'No recordings found in {folder}')
    for p in runs:
        meta = json.loads((p / 'metadata.json').read_text(encoding='utf8'))
        cp = json.loads((p / 'checkpoint.json').read_text(encoding='utf8'))
        status = json.loads((p / 'status.json').read_text(encoding='utf8'))
        if (status['status'] != 'complete' or meta['requested_steps'] != 216000
                or cp['last_committed_t'] != 215999 or cp['chunks'] != 720
                or abs(meta['dt'] - 1/30) > 1e-10):
            raise ValueError(f'{p} is not a complete paper-protocol run (216000 steps at 30 Hz). '
                             'For completed short runs use analyze.py instead.')
    return runs


def latest():
    for folder in sorted((ROOT / 'results').glob('experiment_*'), reverse=True):
        try:
            completed_runs(folder)
        except (ValueError, KeyError, OSError):
            continue
        return folder
    raise ValueError('No completed paper experiment found. Run run_experiment.bat or provide a recording path.')


def export_cycle_tables(dest):
    data = json.loads((dest / 'cycles.json').read_text(encoding='utf8'))
    fields = ['seconds','cores','edges','cyclic_nodes','reciprocal_pairs','observed_pairs',
              'pair_instances','anchors','start_anchors','loop_anchors','fixed_match','fixed_loops']
    with (dest / 'cyclic_development.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=fields+['any_start_pct','first_start_pct','conditional_first_start_pct'])
        w.writeheader()
        for r in data['results']:
            w.writerow({**{k:r[k] for k in fields}, 'any_start_pct':100*r['loop_anchors']/r['anchors'],
                        'first_start_pct':100*r['fixed_loops']/r['anchors'],
                        'conditional_first_start_pct':100*r['fixed_loops']/r['fixed_match'] if r['fixed_match'] else ''})
    s = json.loads((dest / 'cycle_sensitivity.json').read_text(encoding='utf8'))['results']
    with (dest / 'cycle_sensitivity.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.writer(f); w.writerow(['checkpoint_steps','seconds','stream','mean_percent','min_percent','max_percent','comparisons'])
        for cp in sorted(s[0]['observed'], key=int):
            for kind in ('observed','shifted'):
                vals = [100*r[kind][cp]['cycles']/r[kind][cp]['anchors'] for r in s]
                w.writerow([cp,int(cp)/30,kind,sum(vals)/len(vals),min(vals),max(vals),len(vals)])


def run(folder, dest, cycles_only=False):
    runs = completed_runs(folder)
    if cycles_only:
        # Allow adding cycles to an existing base analysis, but never overwrite cycles.
        dest.mkdir(parents=True, exist_ok=True)
    else:
        if dest.exists():
            raise FileExistsError(f'{dest} already exists. Choose --output or use --cycles-only.')
        call('analyze.py', folder, '--output', dest)
    for r in runs:
        out = dest / r.name / 'cycles'
        call('analysis/analyze_cycles.py', r, '--output', out)
        call('analysis/plot_cycles.py', out/'cycles.json', out/'cyclic_development.pdf')
        call('analysis/plot_examples.py', '--example', out/'cycle_example.json', '--output', out)
        export_cycle_tables(out)
        # Separate index so the base report can remain byte-for-byte unchanged.
        links = ''.join(f'<li><a href="{html.escape(p.name)}">{html.escape(p.name)}</a></li>'
                        for p in sorted(out.iterdir()) if p.is_file())
        (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Cyclic analysis</h1>'
            '<p>Retrospective structural coverage, not prediction accuracy.</p><ul>'+links+'</ul>', encoding='utf8')
    links=[]
    for r in runs:
        for name,label in [('report.html','Base analysis'),('cycles/index.html','Cyclic analysis and sensitivity')]:
            if (dest/r.name/name).is_file():
                links.append(f'<li><a href="{html.escape(r.name+"/"+name)}">{html.escape(r.name+": "+label)}</a></li>')
    (dest/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Paper analysis</h1><ul>'+''.join(links)+'</ul>',encoding='utf8')
    print('Complete paper analysis:', dest, flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',nargs='?',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--cycles-only',action='store_true',help='Add new cyclic outputs to existing base analysis without repeating it.')
    a=p.parse_args(); folder=(a.folder or latest()).resolve()
    run(folder,(a.output or folder/'paper_analysis').resolve(),a.cycles_only)

if __name__ == '__main__':
    main()
