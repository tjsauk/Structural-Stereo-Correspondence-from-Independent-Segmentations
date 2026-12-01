"""Draw manuscript explanatory architecture and reference cycle from recorded IDs/times.
The reference example is selected retrospectively (first successful any-start at 84 min).
The supporting cores are read from the reference example output of the cycle analysis.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.offsetbox import TextArea,HPacker,AnnotationBbox
import json, argparse
base=Path(__file__).resolve().parents[1]; ap=argparse.ArgumentParser(); ap.add_argument('--example',type=Path,default=base/'reference_results/run_01/cycles/cycle_example.json'); ap.add_argument('--output',type=Path,default=base/'figures'); args=ap.parse_args(); out=args.output; out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(3.45,2.4));ax.set(xlim=(0,10),ylim=(0,7));ax.axis('off')
def box(x,y,w,h,t,fc='#f5f5f5'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.07,rounding_size=0.1',fc=fc,ec='#454545',lw=.8));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8)
def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,lw=.85,color='#444444',shrinkA=2,shrinkB=2))
box(.6,5.75,8.8,.85,'Simulated environment and agent state')
box(.6,4.35,8.8,.85,'Internal / external observations; snapshot')
box(.6,2.7,4.05,.95,'Spatial map and\nfield controller','#e9f2f4');box(5.35,2.7,4.05,.95,'Temporal instance\nrepresentation','#f6f1e7')
box(.6,1.05,4.05,.95,'Action interface\nand execution','#e9f2f4');box(5.35,1.05,4.05,.95,'Relational construction\nand recorded patterns','#f6f1e7')
arrow((5,5.75),(5,5.2));arrow((2.65,4.35),(2.65,3.65));arrow((7.35,4.35),(7.35,3.65));arrow((2.65,2.7),(2.65,2));arrow((7.35,2.7),(7.35,2));ax.plot([.6,.18,.18,.6],[1.525,1.525,6.175,6.175],color='#444444',lw=.85);arrow((.18,6.175),(.6,6.175));ax.text(2.6,.55,'Behavioral loop',ha='center',fontsize=8);ax.text(7.4,.55,'Observation history',ha='center',fontsize=8)
fig.tight_layout(pad=.15);fig.savefig(out/'architecture.pdf');plt.close(fig)
if not args.example.is_file():
 print('No qualifying cycle example; architecture figure only.')
 raise SystemExit(0)
example=json.loads(args.example.read_text()); seq=[(e['t'],e['id']) for e in example]; cores=[e['core'] for e in example[1:]]
fig,ax=plt.subplots(figsize=(3.45,2.75));ax.set(xlim=(0,10),ylim=(0,9));ax.axis('off'); 
# A linear time-ordered diagram rather than depicting the two occurrences as the same event.
for j,(t,k) in enumerate(seq):
 y=8.2-1.8*j; ax.add_patch(FancyBboxPatch((.8,y-.37),1.6,.74,boxstyle='round,pad=.03',fc='#c7e4ea' if j in (0,len(seq)-1) else '#f0f0f0',ec='#176779' if j in (0,len(seq)-1) else '#666666',lw=1));ax.text(1.6,y,str(k),ha='center',va='center',fontweight='bold',fontsize=10);ax.text(.63,y,f'{(t-seq[0][0])*1000/30:.0f}',ha='right',va='center',fontsize=8)
 if j:
  prev=seq[j-1][1]; core=cores[j-1]; pieces=[TextArea('{',textprops={'size':9})];
  for i,c in enumerate(core):
   if i:pieces.append(TextArea(', ',textprops={'size':9}))
   pieces.append(TextArea(str(c),textprops={'size':9,'weight':'bold' if c==prev else 'normal'}))
  pieces.append(TextArea('}',textprops={'size':9}));pack=HPacker(children=pieces,align='center',pad=0,sep=0);ab=AnnotationBbox(pack,(6.15,y),frameon=True,bboxprops={'boxstyle':'round,pad=.3','fc':'white','ec':'#777777','lw':.7});ax.add_artist(ab);arrow((4.25,y),(2.4,y));arrow((1.6,y+1.43),(1.6,y+.37))
ax.text(.63,8.85,'ms',ha='right',va='center',fontsize=8);ax.text(6.15,8.85,'Supporting condition-set',ha='center',va='center',fontsize=8);ax.text(6.15,8.2,'Initial identity',ha='center',va='center',fontsize=8,color='#176779')
fig.tight_layout(pad=.1);fig.savefig(out/'cycle_example.pdf');plt.close(fig)
