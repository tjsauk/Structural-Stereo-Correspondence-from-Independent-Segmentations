"""Regenerate the paper figure from calculated condition-set lift values."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np

def plot(rows,out):
 installed={f.name for f in fontManager.ttflist}
 font=next((x for x in ('Times New Roman','Tinos','Liberation Serif','DejaVu Serif') if x in installed),'DejaVu Serif')
 mpl.rcParams.update({'font.family':font,'font.size':8,'pdf.fonttype':42,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6})
 fig,ax=plt.subplots(figsize=(3.45,max(3.55,len(rows)*.48+.65)))
 fig.subplots_adjust(left=.425,right=.96,top=.89,bottom=.15)
 y=np.arange(len(rows)); h=.28
 b=ax.barh(y-h/2,[100*r['baseline'] for r in rows],height=h,color='#737373',label='Baseline',edgecolor='none')
 c=ax.barh(y+h/2,[100*r['rate'] for r in rows],height=h,color='#14598a',label='Core becomes satisfied',edgecolor='none')
 labels=[]
 for row in rows:
  ids=row['core'].split(); ss=', '.join(ids)
  if len(ids)>6: ss=', '.join(ids[:5])+',\n'+', '.join(ids[5:])
  labels.append(f"{int(row['target'])}: "+'{'+ss+'}')
 ax.set_yticks(y,labels); ax.tick_params(axis='y',length=0,pad=3,labelsize=8); ax.invert_yaxis()
 if not rows: ax.text(.5,.5,'No qualifying condition-sets',transform=ax.transAxes,ha='center',va='center')
 for bars in (b,c):
  for rect in bars:
   x=rect.get_width(); ax.text(x+1.05,rect.get_y()+rect.get_height()/2,f'{x:.1f}',va='center',ha='left',fontsize=8)
 ax.set_xlim(0,max(77,max((100*r['rate']+12 for r in rows),default=77)));ax.set_xticks([0,20,40,60]);ax.set_xlabel('Target activation within 0.5 s (%)',fontsize=8,labelpad=5)
 ax.set_axisbelow(True);ax.grid(axis='x',color='#d6d6d6',linewidth=.5)
 ax.spines[['top','right','left']].set_visible(False)
 fig.legend(handles=[b,c],loc='upper center',bbox_to_anchor=(.5,.987),ncol=2,frameon=False,fontsize=8,handlelength=1.3,columnspacing=1.1)
 fig.savefig(out/'condition_lift_examples.pdf');fig.savefig(out/'condition_lift_examples.png',dpi=300)
 plt.close(fig)
