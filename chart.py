from pathlib import Path
import csv
base=Path(__file__).resolve().parent
rows=list(csv.DictReader((base/"sample/tracer_episode_summary.csv").open(encoding="utf-8-sig")))
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="362" viewBox="0 0 1040 362" role="img" aria-labelledby="title desc">','<title id="title">LingBot-VA horizon sweep</title><desc id="desc">Mean wall time falls as horizon increases. Task 9 times out at six frames and task 0 at eight.</desc>','<rect width="1040" height="362" rx="16" fill="#102539"/>','<g font-family="Arial, Helvetica, sans-serif">']
def label(x,y,v,size=18,color="#f2f7fa",bold=0,anchor="start"):
 out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{v}</text>')
teal="#59dbca";amber="#ffbd76";muted="#b4cadb"
label(32,40,"LingBot-VA   /   LIBERO-10",22,teal,1)
label(1006,40,"20 episodes    •    5 horizons    •    4 tasks",17,muted,0,"end")
for x,t in [(32,"Frames"),(160,"Wall time per episode"),(559,"Solved")]:label(x,85,t,17,muted,1)
for j,t in enumerate([0,1,3,9]):label(690+88*j,85,f"Task {t}",17,muted,1,"middle")
for i,k in enumerate("12468"):
 y=119+i*44
 out.append(f'<path d="M32 {y-22} H1008" stroke="#2a4358"/>')
 a=sorted([r for r in rows if r["K"]==k],key=lambda r:int(r["task_id"]))
 assert [v['task_id'] for v in a]==list("0139")
 tm=sum(float(r["wall_seconds"]) for r in a)/4
 label(32,y+7,"K = "+k,19,bold=1)
 out.append(f'<rect x="160" y="{y-7}" width="{tm*.137:.2f}" height="14" rx="3" fill="#74adf5"/>')
 label(526,y+7,f"{tm:,.1f} s",18,anchor="end")
 label(590,y+7,f"{sum(v['success']=='True' for v in a)} / 4",18,bold=1,anchor="middle")
 for j,v in enumerate(a):
  x=690+88*j
  if v["success"]=="True":out.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{teal}"/>')
  else:out.append(f'<path d="M{x-6} {y-6} l12 12 m0 -12 l-12 12" stroke="{amber}" stroke-width="3.5" stroke-linecap="round"/>')
label(32,339,"One matched start per task. Times include failed attempts.",16,muted)
label(748,339,"●  Solved",16,teal,1)
label(849,339,"×  800-step limit",16,amber,1)
out.append('</g></svg>')
(base/'figures/sweep.svg').write_text('\n'.join(out),encoding='utf-8')
