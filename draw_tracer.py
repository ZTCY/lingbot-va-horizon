from pathlib import Path
Path('build').mkdir(exist_ok=True)
import sys,csv,html,math
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'sample'
def records(f):
 with (base/(f+'.csv')).open(encoding='utf-8-sig') as stream:return [r for r in csv.DictReader(stream) if r['task_id']=='0' and r['K']=='4']
ep,=records('tracer_episode_summary')
ds=sorted(records('tracer_decision_points'),key=lambda r:int(r['decision_id']))
d=ds[1]
assert d['trace_id']==ep['trace_id'] and d['global_step_start']=='12' and d['global_step_end']=='28' and d['valid_frames']=='4'
ink='#193248';blue='#285c92';teal='#08766e';amber='#aa510d';muted='#485e70';white='#ffffff'
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="488" viewBox="0 0 1120 488"><rect width="1120" height="488" fill="white"/>']
a=out.append
def rect(x,y,w,h,fill,stroke='none',r=10,sw=1.7):
 a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def txt(x,y,s,size=18,color=ink,b=0,anchor='middle',mono=0):
 font='Consolas' if mono else 'Arial'
 a(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{700 if b else 400}" fill="{color}" text-anchor="{anchor}">{html.escape(str(s))}</text>')
def line(coords,c=ink,w=2,dash='',arrow=False):
 pts=' '.join('%s,%s'%p for p in coords)
 a(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="{dash or "none"}"/>')
 if arrow:
  x,y=coords[-1];u,v=coords[-2];t=math.atan2(y-v,x-u)
  p=[(x,y)]+[(x-10*math.cos(t+i),y-10*math.sin(t+i)) for i in [.47,-.47]]
  a('<polygon points="'+' '.join('%s,%s'%pt for pt in p)+f'" fill="{c}"/>')
def dot(x,y,r,c):a(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
# Inference path
rect(3,42,173,164,'#f3f6f9','#94a8b8')
txt(89,69,'LIBERO-10',21,ink,1)
txt(89,92,'Task 0',17,muted,1)
for i,t in enumerate(['Put the soup and','tomato sauce','in the basket.']):txt(89,120+i*20,t,17)
txt(89,190,'Initial views',17,blue,1)
rect(205,42,366,164,'#eaf3fc','#638cb6')
txt(388,69,'LingBot-VA',23,blue,1)
rect(220,81,336,33,white,'#abc4df',6)
txt(388,104,'KV cache  ·  observed context',18,blue,1)
for x,title,sub in [(220,'Video DiT','K latent frames'),(401,'Action DiT','4K actions')]:
 rect(x,132,155,63,white,'#abc4df',6)
 txt(x+77.5,155,title,19,ink,1);txt(x+77.5,181,sub,17,blue)
 line([(x+77,114),(x+77,131)],blue,1.8,arrow=True)
line([(375,163),(400,163)],blue,2,arrow=True)
line([(176,98),(205,98)],blue,2.4,arrow=True)
line([(571,163),(600,163)],blue,2.4,arrow=True)
rect(601,42,177,164,'#edf8f5','#49948b')
txt(689,69,'Execution',21,teal,1)
# Schematic arm and basket
line([(615,150),(762,150)],'#94bdb5',2)
for w,c in [(15,ink),(9,'#87b6cb')]:line([(629,140),(640,105),(678,91),(703,109)],c,w)
for x,y in [(629,140),(640,105),(678,91),(703,109)]:dot(x,y,8,ink);dot(x,y,4,white)
rect(613,140,32,9,ink,r=2)
line([(703,112),(703,118),(692,118),(692,129)],ink,3)
line([(703,118),(714,118),(714,129)],ink,3)
rect(696,121,14,21,'#e89541',amber,2)
rect(696,127,14,6,white,r=0)
line([(725,129),(730,147),(754,147),(759,129),(725,129)],teal,2.6)
for j in [734,741,748]:line([(j,134),(j,142)],teal,1.7)
txt(689,174,'Apply actions',17,teal,1);txt(689,195,'Collect views',17,teal)
line([(690,42),(690,17),(388,17),(388,42)],teal,2.2,arrow=True)
rect(412,3,248,28,white,r=3)
txt(536,23,'Encode views · refresh cache',17,teal,1)
# Passive observation points
rect(3,246,775,102,'#fff5e8','#cf833d')
for x in [297,478,689]:
 line([(x,206),(x,246)],amber,2.4,'5 5',True);dot(x,206,4,amber)
txt(89,287,'Tracer',25,amber,1);txt(89,313,'Read only',17,amber)
for x in [176,389,580]:line([(x,261),(x,333)],'#dcb58a',1.5)
for x,t,s in [(282,'Prediction','Predicted latents'),(484,'Action log','Actions and timing'),(679,'Cache update','Match latent pairs')]:
 txt(x,287,t,19,amber,1);txt(x,314,s,17)
line([(778,297),(810,297)],amber,2.5,arrow=True)
# Per-call and episode summaries
rect(811,3,306,481,'#f8fafc','#718ba1',11)
rect(812,4,304,68,ink,r=10);rect(812,50,304,22,ink,r=0)
txt(964,31,'Decision record',22,white,1)
txt(964,56,'Task 0   /   K = 4   /   Call 2',17,'#d7e8f4',1)
def group(y,title):
 txt(827,y,title,16,teal,1,'start');line([(827,y+8),(1100,y+8)],'#bed2db',1.2)
def field(y,k,v):
 txt(827,y,k,17.5,ink,0,'start');txt(1100,y,v,18,ink,1,'end',1)
group(98,'EXECUTION')
field(131,'Step counter',d['global_step_start']+' → '+d['global_step_end'])
field(157,'Executed / eligible',d['executed_actions']+' / '+d['eligible_actions'])
field(183,'Aligned frames',d['valid_frames']+' / '+d['generated_frames'])
group(216,'TIMING')
for j,(title,key,scale,unit) in enumerate([('Generation','server_generation_seconds',1,' s'),('Cache update','server_cache_seconds',1,' s'),('Tracer','tracer_total_seconds',1000,' ms')]):
 field(249+j*26,title,'%.3f'%(float(d[key])*scale)+unit)
group(334,'LATENT ERROR')
field(367,'Mean L2','%.3f'%float(d['fidelity_mean_l2']))
field(393,'Cosine similarity','%.4f'%(1-float(d['fidelity_mean_cosine_distance'])))
rect(823,410,282,63,'#e0f1ed',r=6)
txt(964,434,'Episode summary',17,teal,1)
txt(964,459,ep['generation_calls']+' calls · '+ep['policy_steps']+' steps · Success',17,teal,1)
# Call history
txt(4,378,'Action slots',19,ink,1,'start')
for j,(t,c) in enumerate([('Executed',teal),('Skipped',amber),('Unused','#8396a7')]):
 x=[196,353,498][j];rect(x,364,14,14,c,r=2);txt(x+21,377,t,17,muted,0,'start')
txt(777,378,'Executed / total',16,muted,1,'end')
for j,r in enumerate([ds[0],d,ds[-1]]):
 y=389+j*34
 if j==1:rect(2,y-1,777,30,'#fff1df',r=5)
 txt(10,y+20,['Call 1   ·   Initial','Call 2   ·   Sample','Call 23 ·   Final'][j],17,amber if j==1 else ink,1,'start')
 skip=int(r['skipped_actions']);n=int(r['executed_actions'])
 for i in range(16):
  x=196+28*i+8*(i//4);c=amber if i<skip else teal if i<skip+n else '#8396a7'
  rect(x,y+4,24,19,c,r=2)
  if c==amber:line([(x+7,y+19),(x+17,y+8)],white,2)
  if c=='#8396a7':line([(x+6,y+13),(x+18,y+13)],white,2)
 txt(768,y+20,str(n)+' / 16',18,ink,1,'end',1)
a('</svg>')
Path('build/tracer.svg').write_text(''.join(out),encoding='utf-8')
