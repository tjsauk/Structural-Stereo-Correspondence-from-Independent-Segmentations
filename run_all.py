"""Run the fixed paper experiment then analyze that exact output directory."""
from datetime import datetime
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
folder=root/'results'/datetime.now().strftime('experiment_%Y%m%d_%H%M%S')
subprocess.run([sys.executable,str(root/'experiment.py'),'--output',str(folder)],check=True)
subprocess.run([sys.executable,str(root/'analyze_paper.py'),str(folder)],check=True)
