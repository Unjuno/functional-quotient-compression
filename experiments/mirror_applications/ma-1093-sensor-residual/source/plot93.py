import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader(Path('RESULTS_CORE.csv').read_text().splitlines()))
fig,axes=plt.subplots(2,2,figsize=(11,7.6),sharex=True)
for ax,c in zip(axes.flat,['real','1','0.5','0']):
 a=[r for r in rows if r['condition']==c]
 baseline=float(a[0]['miou'])
 ax.axhspan(-.005,.005,color='#d2e5e3',alpha=.7)
 ax.axhline(0,color='#546574',lw=.8,ls='--')
 for k,color,mark in [('tie','#728399','s'),('gain','#bb6324','v'),('free','#7a51a6','^'),('view','#00796f','o')]:
  r=[v for v in a if v['method']==k]
  ax.plot([float(v['extra'])/1e6 for v in r],[float(v['miou'])-baseline for v in r],color=color,label=k,marker=mark,ms=5,lw=2)
 ax.set_title(('Real sensor pair' if c=='real' else 'Synthetic  ·  cosine '+c)+f'     |     exact {baseline:.3f}',loc='left',fontsize=11)
 ax.spines[['top','right']].set_visible(False)
 ax.grid(axis='y',alpha=.2)
 ax.tick_params(labelsize=9)
fig.subplots_adjust(top=.82,bottom=.15,left=.10,right=.97,hspace=.37,wspace=.25)
fig.text(.06,.943,'DOFA    /    Private spectral rows and held-scene quality',fontsize=17,weight='bold',color='#142d40')
fig.text(.06,.902,'Target mIoU relative to the exact compiled pair. Shading marks ±0.005. Each panel has its own y scale.',fontsize=10)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
fig.text(.5,.074,'Serialized MB excluding the common trunk',ha='center')
fig.text(.016,.48,'Δ mIoU',rotation=90)
fig.savefig('CURVES.png',dpi=145)
