from pathlib import Path
import json,csv,hashlib,statistics
import numpy as np
from sklearn.metrics import accuracy_score,f1_score
root=Path('test_evaluation_cpu_v1');report=json.loads((root/'statistical_analysis.json').read_text());source=Path('received_results/original_scope_v2_e100_b128');records=[];reference={}
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for path in sorted((root/'runs').rglob('test_metrics.json')):
 m=json.loads(path.read_text());predfile=path.parent/'test_predictions.csv';assert sha(predfile)==m['prediction_sha256']
 assert len(m['best_checkpoint_sha256'])==64  # Hash recorded; weights are not bundled.
 with open(predfile,newline='') as f:rows=list(csv.DictReader(f))
 truth=[r['true_code'] for r in rows];pred=[r['predicted_code'] for r in rows]
 assert len(rows)==m['evaluated_examples']==(7845 if m['dataset']=='wisdm' else 2947)
 assert abs(accuracy_score(truth,pred)-m['accuracy'])<1e-12
 assert abs(f1_score(truth,pred,average='macro',zero_division=0)-m['macro_f1'])<1e-12
 ids=[(r['index'],r['subject'],r['true_code'],r['raw_start_timestamp'],r['raw_end_timestamp']) for r in rows]
 if m['dataset'] in reference:assert reference[m['dataset']]==ids
 else:reference[m['dataset']]=ids
 records.append(m)
assert len(records)==27
for s in report['test_summaries']:
 rs=[r for r in records if r['dataset']==s['dataset'] and r['variant']==s['variant']];assert len(rs)==3
 assert abs(statistics.mean(r['accuracy']*100 for r in rs)-s['test_accuracy_mean_percent'])<1e-12
 assert abs(statistics.stdev(r['accuracy']*100 for r in rs)-s['test_accuracy_sample_std_pp'])<1e-12
for c in report['comparisons']:
 a=next(s for s in report['test_summaries'] if s['dataset']=='wisdm' and s['variant']==c['model_A']);b=next(s for s in report['test_summaries'] if s['dataset']=='wisdm' and s['variant']==c['model_B'])
 assert abs(a['test_accuracy_mean_percent']-b['test_accuracy_mean_percent']-c['accuracy_difference_pp'])<1e-12
ps=sorted(enumerate(report['comparisons']),key=lambda x:x[1]['p_two_sided']);previous=0
for rank,(i,c) in enumerate(ps):
 previous=max(previous,min(1,(8-rank)*c['p_two_sided']));assert abs(previous-c['p_holm_eight_comparisons'])<1e-12
checks={'heldout_evaluations_verified':len(records),'prediction_hashes_verified':True,'checkpoint_hashes_recorded_not_recomputed':True,'accuracy_and_macro_f1_recomputed':True,'three_seed_means_and_sample_std_verified':True,'identical_paired_test_examples_verified':True,'effect_sizes_and_holm_adjustment_recomputed':True,'test_windows_wisdm':7845,'test_windows_uci':2947,'seed_ids':[42,43,44]}
Path('verification').mkdir(exist_ok=True);Path('verification/published_result_verification.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
