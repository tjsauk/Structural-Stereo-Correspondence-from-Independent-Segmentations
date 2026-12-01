import argparse,json,pathlib,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
p=argparse.ArgumentParser();p.add_argument('json');p.add_argument('output');a=p.parse_args(); r=json.load(open(a.json))['results']; x=np.array([v['seconds']/60 for v in r]); den=np.array([v['anchors'] for v in r]); plt.rcParams.update({'font.size':9,'axes.labelsize':9,'legend.fontsize':8,'pdf.fonttype':42})
fig,ax=plt.subplots(2,1,figsize=(3.45,3.8),sharex=True)
ax[0].plot(x,[v['reciprocal_pairs'] for v in r],'-o',ms=3,label='Structural pairs',color='#303030');ax[0].plot(x,[v['observed_pairs'] for v in r],'--s',ms=3,label='Observed pairs',color='#00758b');ax[0].set_ylabel('Reciprocal pairs');ax[0].legend(loc='lower right',frameon=False)
ax[1].plot(x,100*np.array([v['loop_anchors'] for v in r])/den,'-o',ms=3,label='Any initial event',color='#00758b');ax[1].plot(x,100*np.array([v['fixed_loops'] for v in r])/den,'--s',ms=3,label='First initial event',color='#303030');ax[1].set_ylabel('Starts with a cycle (%)');ax[1].set_ylim(0,105);ax[1].legend(loc='lower right',frameon=False);ax[1].set_xscale('log');ax[1].set_xticks([1/6,1,5,12,24,84]);ax[1].set_xticklabels(['10 s','1','5','12','24','84']);ax[1].xaxis.set_minor_formatter(mticker.NullFormatter());ax[1].set_xlabel('Experience before freezing (min)')
for b in ax:b.grid(axis='y',alpha=.25);b.spines[['top','right']].set_visible(False)
fig.tight_layout(pad=.5);fig.savefig(a.output);plt.close(fig)
