from pathlib import Path
import json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_path=Path(r'C:\Windows\Fonts\times.ttf')
if font_path.exists(): font_manager.fontManager.addfont(str(font_path))
Path('deliverables').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.labelsize':10,'xtick.labelsize':10,'ytick.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
out=Path('deliverables');records={}
for p in Path('test_evaluation_cpu_v1/runs/wisdm').rglob('test_metrics.json'):
 r=json.loads(p.read_text());records[r['variant'],r['seed']]=r
assert len(records)==24
fig,ax=plt.subplots(figsize=(3.3,2.3),layout='constrained')
for i,v in enumerate(['baseline3','full3','full6']):
 scores=[100*records[v,s]['accuracy'] for s in [42,43,44]]
 ax.bar(i,np.mean(scores),yerr=np.std(scores,ddof=1),capsize=3,width=.6,color=['#FFFFFF','#D9D9D9','#B9CDE5'][i],edgecolor='black',hatch=['///','...',''][i]);ax.scatter(np.array([-.1,0,.1])+i,scores,s=14,color='black',zorder=4)
ax.set(xticks=range(3),xticklabels=['Baseline','Proposed\naccel.','Proposed\naccel. + gyro'],ylabel='Test accuracy (%)',ylim=(0,100))
for ext in ['png','svg','pdf']:fig.savefig(out/('HAR_test_comparison_column.'+ext),dpi=600,facecolor='white')
plt.close(fig)
fig,ax=plt.subplots(figsize=(3.3,2.45),layout='constrained')
vs=['no_cnn','single_scale','no_outer_skip','no_se','mean_pool','full3'];labels=['No CNN','Single scale','No outer skip','No SE','Mean pooling','Full 3-ch']
for i,v in enumerate(vs):
 scores=[100*records[v,s]['accuracy'] for s in [42,43,44]];ax.errorbar(np.mean(scores),i,xerr=np.std(scores,ddof=1),fmt='o',color='black',capsize=3,markersize=4)
ax.set(yticks=range(6),yticklabels=labels,xlim=(68,83),xlabel='Test accuracy (%)');ax.invert_yaxis();ax.grid(axis='x',color='#D9D9D9',lw=.5)
for ext in ['png','svg','pdf']:fig.savefig(out/('HAR_test_ablation_column.'+ext),dpi=600,facecolor='white')
plt.close(fig)
print('Generated test figures directly from 24 held-out WISDM prediction metrics; unchanged 10-point figure labels.')
