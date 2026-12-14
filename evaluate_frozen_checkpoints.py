"""Frozen-checkpoint evaluation only. Never trains or modifies training results."""
from pathlib import Path
import sys,json,time,hashlib,csv,itertools,platform
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.torch_version import TorchVersion
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'revision_training'))
from train_revision import RevisionModel,HARData
SOURCE=ROOT/'received_results/original_scope_v2_e100_b128';OUT=ROOT/'test_evaluation_cpu_v1'
SEEDS=[42,43,44]
CONTRASTS=[('full6','baseline3'),('full3','baseline3'),('full6','full3'),('full3','no_cnn'),('full3','single_scale'),('full3','no_outer_skip'),('full3','no_se'),('full3','mean_pool')]
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,value):
 p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(p)
def evaluate(model,cache,part,classes):
 ds=HARData(cache,part,model.channels);truth=[];pred=[];loss=0
 with torch.inference_mode():
  for x,y in DataLoader(ds,batch_size=128,shuffle=False,num_workers=0):
   logits=model(x);loss+=torch.nn.functional.cross_entropy(logits,y,reduction='sum').item();truth.extend(y.tolist());pred.extend(logits.argmax(1).tolist())
 return np.array(truth),np.array(pred),loss/len(ds)
def main():
 OUT.mkdir(exist_ok=True);torch.set_num_threads(4);torch.backends.mha.set_fastpath_enabled(False)
 jobs=[]
 for p in SOURCE.rglob('config.json'):
  c=json.loads(p.read_text());assert c['script_sha256']=='2cfed32c7c9f2400849934acce1ae0213e28166ef11641bcdbc02505dedc3f0a';assert (p.parent/'train_complete.json').exists()
  jobs.append((p.parent,c))
 assert len(jobs)==27
 plan={'analysis':'Held-out WISDM, conditional on these three frozen trained models per configuration. No unseen-person generalization claim.','metric':'Difference in window-weighted accuracy averaged across three matched seeds.','contrasts_A_minus_B':[list(x) for x in CONTRASTS],'seed_ids':SEEDS,'cluster':'Participant; all windows and three seeds for a participant stay together.','permutation':'Two-sided paired participant-block model-label swaps; 99999 Monte Carlo draws, add-one p-value.','confidence_interval':'95% percentile paired participant-cluster bootstrap, 20000 resamples. Conditional on the three trained seeds; does not establish uncertainty over all possible training runs.','multiplicity':'Holm correction over the eight listed accuracy comparisons; alpha .05.','secondary':'Macro-F1, per-class metrics and confusion matrices are descriptive; no unplanned significance search.','development_limitation':'Protocol and comparisons were developed using validation results; held-out predictions were not available when this plan was recorded.','inference_environment':{'torch':str(torch.__version__),'device':'cpu','python':sys.version,'platform':platform.platform()},'training_environment':'Recorded separately in original configs; original CUDA/PyTorch2.14.1 training files are preserved unchanged.','checkpoint_hashes':{str(p.relative_to(SOURCE)):sha(p/'best.pt') for p,c in jobs}}
 planpath=OUT/'frozen_analysis_plan.json'
 if planpath.exists():assert json.loads(planpath.read_text())==plan,'Plan/config changed; preserve this evaluation.'
 else:save(planpath,plan)
 caches={'wisdm':ROOT/'prepared_validation/prepared/wisdm_550728d30eaa','uci':ROOT/'prepared_validation/prepared/uci_8b9ccb101000'}
 # First verify CPU inference against the saved validation-selected score, before test inference.
 parity=OUT/'validation_parity.json'
 if not parity.exists():
  folder,c=next((p,c) for p,c in jobs if c['dataset']=='wisdm' and c['variant']=='full6' and c['seed']==42)
  with torch.serialization.safe_globals([TorchVersion]):ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
  model=RevisionModel('full6',18);model.load_state_dict(ck['model'],strict=True);model.eval();truth,pred,loss=evaluate(model,caches['wisdm'],'val',18)
  expected=json.loads((folder/'train_complete.json').read_text())['best_val_accuracy'];observed=accuracy_score(truth,pred)
  assert abs(expected-observed)<=1/len(truth)+1e-12,f'Validation inference mismatch: expected {expected}, got {observed}'
  save(parity,{'expected_cuda_accuracy':expected,'observed_cpu_accuracy':observed,'maximum_allowed_difference':1/len(truth),'checkpoint_sha256':sha(folder/'best.pt'),'note':'Inference parity check, not tuning. No held-out results inspected before this check.'})
  print('Validation parity passed:',expected,observed,flush=True)
 order={'full3':0,'no_se':1,'no_outer_skip':2,'full6':3,'baseline3':4,'no_cnn':5,'single_scale':6,'mean_pool':7}
 jobs.sort(key=lambda v:(v[1]['dataset']=='uci',order[v[1]['variant']],v[1]['seed']))
 for number,(folder,c) in enumerate(jobs,1):
  ds,v,s=c['dataset'],c['variant'],c['seed'];dest=OUT/'runs'/ds/v/f'seed_{s}';dest.mkdir(parents=True,exist_ok=True)
  path=dest/'test_metrics.json';predpath=dest/'test_predictions.csv';digest=sha(folder/'best.pt')
  if path.exists():
   old=json.loads(path.read_text());assert old['best_checkpoint_sha256']==digest and old['prediction_sha256']==sha(predpath);print('Keeping',ds,v,s,flush=True);continue
  start=time.perf_counter();cache=caches[ds];meta=json.loads((cache/'manifest.json').read_text());classes=meta['classes']
  with torch.serialization.safe_globals([TorchVersion]):ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
  model=RevisionModel(v,len(classes));model.load_state_dict(ck['model'],strict=True);model.eval()
  truth,pred,loss=evaluate(model,cache,'test',len(classes));prov=np.load(cache/'test_provenance.npy')
  temp=predpath.with_suffix('.csv.tmp')
  with open(temp,'w',newline='') as f:
   writer=csv.writer(f);writer.writerow(['index','subject','true_code','predicted_code','raw_start_timestamp','raw_end_timestamp'])
   for i,(y,p) in enumerate(zip(truth,pred)):
    row=prov[i];subject=int(row[0]) if prov.ndim==2 else int(row);begin=int(row[1]) if prov.ndim==2 else '';end=int(row[2]) if prov.ndim==2 else ''
    writer.writerow([i,subject,classes[y],classes[p],begin,end])
  temp.replace(predpath)
  record={'dataset':ds,'variant':v,'seed':s,'accuracy':float(accuracy_score(truth,pred)),'macro_f1':float(f1_score(truth,pred,labels=list(range(len(classes))),average='macro',zero_division=0)),'loss':loss,'evaluated_examples':len(truth),'checkpoint_epoch':ck['epoch'],'best_checkpoint_sha256':digest,'prediction_sha256':sha(predpath),'source_config':c,'inference_torch':str(torch.__version__),'inference_device':'cpu','seconds':time.perf_counter()-start,'confusion_matrix':confusion_matrix(truth,pred,labels=list(range(len(classes)))).tolist(),'report':classification_report(truth,pred,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0)}
  save(path,record);print(f'[{number}/27] {ds}/{v}/{s}: test acc={record["accuracy"]:.6f}, F1={record["macro_f1"]:.6f}, {record["seconds"]:.1f}s',flush=True)
 print('All held-out predictions completed. Starting planned participant-cluster analysis.',flush=True)
 import analyze_heldout_clusters
 analyze_heldout_clusters.main()
if __name__=='__main__':main()
