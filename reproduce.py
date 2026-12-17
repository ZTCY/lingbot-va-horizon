from pathlib import Path
import statistics as st,csv
def read(name):
 with (Path("sample")/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
ep=read('tracer_episode_summary.csv')
dec=read('tracer_decision_points.csv')
assert len(ep)==20 and len(dec)==1046
for e in ep:
 a=[d for d in dec if e['trace_id']==d['trace_id'] and d['fidelity_mean_l2']]
 for f,g in [('fidelity_l2','fidelity_mean_l2'),('cosine_distance','fidelity_mean_cosine_distance')]:
  for key,fn in [('mean',st.mean),('median',st.median)]:
   assert abs(fn(float(y[g]) for y in a)-float(e[key+'_'+f]))<1e-6
def med(a,key):
 return st.median(float(x[key]) for x in a)
def score(a):
 return f"{med(a,'mean_fidelity_l2'):.3f}",f"{1-med(a,'mean_cosine_distance'):.4f}"
print('K   Calls/100    Gen/call  Wall/step  Wall/episode  Wall/success Solved    L2   Cosine similarity')
for k in '12468':
 a=[x for x in ep if x['K']==k]
 assert len(a)==4
 g,d,s,t=[sum(float(x[f]) for x in a) for f in ['generation_calls','model_generation_seconds','policy_steps','wall_seconds']]
 y=sum(x['success'].lower()=='true' for x in a)
 print(f'{k} {100*g/s:10.2f} {d/g:10.2f} {t/s:10.3f} {t/4:13,.1f} {t/y:13,.1f} {y:4}/4', *score(a))
