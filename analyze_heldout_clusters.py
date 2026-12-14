"""Paired participant-block inference for the frozen held-out predictions."""
from pathlib import Path
import json,csv,itertools,statistics
import numpy as np
ROOT=Path(__file__).parent;OUT=ROOT/'test_evaluation_cpu_v1'
def holm(p):
 order=np.argsort(p);answer=np.empty(len(p));previous=0.
 for rank,i in enumerate(order):previous=max(previous,min(1.,(len(p)-rank)*p[i]));answer[i]=previous
 return answer

def paired_test(delta,counts,rng,permutations=99999,bootstraps=20000):
 delta=np.asarray(delta,dtype=float);counts=np.asarray(counts,dtype=float);denom=3*counts.sum();obs=delta.sum()/denom
 if len(delta)<=15:
  signs=np.array(list(itertools.product([-1,1],repeat=len(delta))));null=signs@delta/denom;p=float(np.mean(np.abs(null)>=abs(obs)-1e-14));draws=len(null);kind='exact'
 else:
  extreme=0
  for first in range(0,permutations,5000):
   b=min(5000,permutations-first);signs=rng.integers(0,2,size=(b,len(delta)),dtype=np.int8)*2-1;null=signs@delta/denom;extreme+=int(np.sum(np.abs(null)>=abs(obs)-1e-14))
  p=(extreme+1)/(permutations+1);draws=permutations;kind='Monte Carlo, add-one correction'
 boot=[]
 for first in range(0,bootstraps,2000):
  idx=rng.integers(0,len(delta),size=(min(2000,bootstraps-first),len(delta)));boot.extend((delta[idx].sum(1)/(3*counts[idx].sum(1))).tolist())
 return {'accuracy_difference_pp':float(obs*100),'ci95_percentile_pp':(100*np.quantile(boot,[.025,.975])).tolist(),'p_two_sided':p,'permutation_draws':draws,'permutation_kind':kind,'bootstrap_resamples':bootstraps}

def main():
 plan=json.loads((OUT/'frozen_analysis_plan.json').read_text());records=[];predictions={};reference=None
 for p in sorted((OUT/'runs').rglob('test_metrics.json')):
  r=json.loads(p.read_text());records.append(r)
  if r['dataset']!='wisdm':continue
  with open(p.parent/'test_predictions.csv',newline='') as f:rows=list(csv.DictReader(f))
  ids=[(x['index'],x['subject'],x['true_code'],x['raw_start_timestamp'],x['raw_end_timestamp']) for x in rows]
  if reference is None:reference=ids
  assert ids==reference,'Matched example identifiers differ'
  predictions[(r['variant'],r['seed'])]=np.array([x['true_code']==x['predicted_code'] for x in rows],dtype=np.int8)
 assert len(records)==27 and len(predictions)==24
 subjects=np.array([int(x[1]) for x in reference]);unique=np.unique(subjects);assert len(unique)==51
 counts=np.array([np.sum(subjects==u) for u in unique]);assert counts.sum()==7845
 results=[];rng=np.random.default_rng(20261214)
 for a,b in plan['contrasts_A_minus_B']:
  differences=sum((predictions[(a,s)].astype(int)-predictions[(b,s)].astype(int) for s in plan['seed_ids']))
  clustered=np.array([differences[subjects==u].sum() for u in unique])
  result=paired_test(clustered,counts,rng);result.update({'model_A':a,'model_B':b,'participants':len(unique),'paired_seeds':3,'test_windows_per_seed':len(subjects),'participant_correct_count_differences_summed_over_seeds':clustered.tolist()});results.append(result)
 adjusted=holm([r['p_two_sided'] for r in results])
 for r,p in zip(results,adjusted):r['p_holm_eight_comparisons']=float(p);r['reject_at_0_05_after_holm']=bool(p<.05)
 summaries=[]
 for d,v in sorted({(r['dataset'],r['variant']) for r in records}):
  group=[r for r in records if r['dataset']==d and r['variant']==v];assert len(group)==3
  summaries.append({'dataset':d,'variant':v,'runs':3,'test_accuracy_mean_percent':statistics.mean(r['accuracy']*100 for r in group),'test_accuracy_sample_std_pp':statistics.stdev(r['accuracy']*100 for r in group),'test_macro_f1_mean_percent':statistics.mean(r['macro_f1']*100 for r in group),'test_macro_f1_sample_std_pp':statistics.stdev(r['macro_f1']*100 for r in group)})
 report={'analysis_plan':plan,'comparisons':results,'test_summaries':summaries,'interpretation_limits':['Accuracy tests condition on the three frozen fitted models per configuration and the study protocol.','Participant blocks preserve within-participant overlap and pairing across all three seeds.','Confidence intervals describe participant-cluster sampling uncertainty conditional on these fitted models; three seeds do not establish unrestricted training-algorithm uncertainty.','A non-rejection does not establish equivalence, no effect, or practical irrelevance.','Unadjusted 95% bootstrap intervals are descriptive and are not simultaneous intervals. Holm-adjusted p-values control the eight planned accuracy comparisons.','This is known-participant within-recording WISDM evaluation, not unseen-person or new-session generalization.','UCI-HAR has separate test summaries; no significance inference was planned across its nine test participants.','The source protocol was revised after validation diagnostics; that development history must be disclosed.']}
 (OUT/'statistical_analysis.json').write_text(json.dumps(report,indent=2))
 with open(OUT/'test_summary.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
 with open(OUT/'paired_accuracy_tests.csv','w',newline='') as f:
  fields=['model_A','model_B','accuracy_difference_pp','ci95_percentile_pp','p_two_sided','p_holm_eight_comparisons','reject_at_0_05_after_holm'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in results)
 print(json.dumps({'test_summaries':summaries,'comparisons':[{k:r[k] for k in ['model_A','model_B','accuracy_difference_pp','ci95_percentile_pp','p_two_sided','p_holm_eight_comparisons']} for r in results]},indent=2),flush=True)
 (OUT/'COMPLETE.json').write_text(json.dumps({'completed_runs':27,'planned_accuracy_comparisons':8},indent=2))
if __name__=='__main__':main()
