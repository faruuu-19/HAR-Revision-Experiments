from pathlib import Path
import json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_path=Path(r'C:\Windows\Fonts\times.ttf')
if font_path.exists(): font_manager.fontManager.addfont(str(font_path))
Path('deliverables').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.labelsize':10,'axes.titlesize':10,'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
OUT=Path('deliverables');runs={}
for p in Path('received_results/original_scope_v2_e100_b128').rglob('config.json'):
 c=json.loads(p.read_text());runs[c['dataset'],c['variant'],c['seed']]=json.loads((p.parent/'history.json').read_text())
def save(f,name):
 for ext in ['png','pdf','svg']:f.savefig(OUT/(name+'.'+ext),dpi=600,facecolor='white')
 plt.close(f)
f,a=plt.subplots(figsize=(3.3,2.3),layout='constrained')
for i,v in enumerate(['baseline3','full3','full6']):
 vals=[100*max(r['val_accuracy'] for r in runs['wisdm',v,s]) for s in [42,43,44]]
 a.bar(i,np.mean(vals),yerr=np.std(vals,ddof=1),capsize=3,width=.6,color=['#FFFFFF','#D9D9D9','#B9CDE5'][i],edgecolor='black',hatch=['///','...',''][i]);a.scatter(np.array([-.1,0,.1])+i,vals,s=14,color='black',zorder=4)
a.set(xticks=range(3),xticklabels=['Baseline','Proposed\naccel.','Proposed\naccel. + gyro'],ylabel='Validation accuracy (%)',ylim=(0,100));save(f,'HAR_comparison_column')
f,a=plt.subplots(figsize=(3.3,2.45),layout='constrained')
vs=['no_cnn','single_scale','no_outer_skip','no_se','mean_pool','full3'];labels=['No CNN','Single scale','No outer skip','No SE','Mean pooling','Full 3-ch']
for i,v in enumerate(vs):
 vals=[100*max(r['val_accuracy'] for r in runs['wisdm',v,s]) for s in [42,43,44]];a.errorbar(np.mean(vals),i,xerr=np.std(vals,ddof=1),fmt='o',color='black',capsize=3,markersize=4)
a.set(yticks=range(6),yticklabels=labels,xlim=(70,90),xlabel='Validation accuracy (%)');a.invert_yaxis();a.grid(axis='x',color='#D9D9D9',lw=.5);save(f,'HAR_ablation_column')
f,axs=plt.subplots(2,1,figsize=(3.3,3.8),layout='constrained')
for v,color,style,label in [('baseline3','#000000',':','Baseline'),('full3','#FF0000','--','Accel.'),('full6','#0000FF','-','Accel. + gyro')]:
 hs=[runs['wisdm',v,s] for s in [42,43,44]];ln=min(map(len,hs));arr=np.array([[r['val_accuracy']*100 for r in h[:ln]] for h in hs]);xs=np.arange(1,ln+1)
 axs[0].plot(xs,arr.mean(0),color=color,ls=style,lw=1,label=label);axs[0].fill_between(xs,arr.mean(0)-arr.std(0,ddof=1),arr.mean(0)+arr.std(0,ddof=1),color=color,alpha=.12)
axs[0].set(ylabel='Validation accuracy (%)',xlabel='Epoch',xlim=(1,100));axs[0].legend(frameon=False,loc='lower right',labelspacing=.15,handlelength=1.2)
for seed,ls in [(42,'-'),(43,'--'),(44,':')]:
 h=runs['wisdm','full6',seed];axs[1].plot([r['epoch'] for r in h],[r['val_loss'] for r in h],ls=ls,lw=1,color='black',label=str(seed))
axs[1].set(ylabel='Validation loss',xlabel='Epoch',xlim=(1,100));axs[1].legend(frameon=False,ncol=3,handlelength=1,columnspacing=.5)
save(f,'HAR_curves_column')
print('Three print-sized plot figures generated; all text 10 pt; data from completed three-seed histories.')
