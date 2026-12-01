"""Package the committed event/measurement/structure history without large raw field arrays."""
import argparse,json,zipfile
from pathlib import Path

def export(folder):
    folder=folder.resolve(); runs=sorted(folder.glob('run_*'))
    if not runs: raise ValueError('Select the timestamped experiment folder, not results itself.')
    out=folder.parent/(folder.name+'_ANALYSIS.zip'); tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for f in folder.glob('*.json'): z.write(f,f.relative_to(folder.parent))
        for run in runs:
            if not (run/'checkpoint.json').exists(): continue
            cp=json.loads((run/'checkpoint.json').read_text())
            for f in run.iterdir():
                if f.is_file(): z.write(f,f.relative_to(folder.parent),compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
            for i in range(cp['chunks']):
                for name in ('frames','patterns'):
                    f=run/'chunks'/f'{i:06d}_{name}.jsonl.gz'
                    z.write(f,f.relative_to(folder.parent),compress_type=zipfile.ZIP_STORED)
        z.writestr(folder.name+'/EXPORT_NOTE.txt','Raw *_fields.npz files are excluded. All original descriptors, state vectors, tracker and event timestamps, buffers, relation deltas, geometry metadata, controls and support histories are included. Keep the full original experiment on disk for field-level verification. This export cannot run verify_data.py field checks.\n')
    tmp.replace(out); print(f'Created {out} ({out.stat().st_size/1024**2:.1f} MiB)'); return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('folder',nargs='?',type=Path); a=p.parse_args()
    root=Path(__file__).resolve().parent/'results'
    candidates=sorted(root.glob('experiment_*'),reverse=True)
    folder=a.folder or next((x for x in candidates if x.is_dir()),None)
    if folder is None: p.error('No result directory found')
    export(folder)
