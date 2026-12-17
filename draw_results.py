from pathlib import Path
Path('build').mkdir(exist_ok=True)
import csv, statistics
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import sys
source=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/"sample"
def read(name):
    with (source/(name+".csv")).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
episodes=read('tracer_episode_summary')
points=read('tracer_decision_points')
ks=[1,2,4,6,8]; tasks=[0,1,3,9]
E={(int(x['K']),int(x['task_id'])):x for x in episodes}
assert len(E)==len(episodes)==20 and len(points)==1046
for t in tasks:
    assert len({(E[k,t]['seed'],E[k,t]['initial_state_id']) for k in ks})==1
ink='#142e43';teal='#06776f';red='#b94c22';gray='#51697b';pale='#d6e1e6'
mpl.rcParams.update({'font.size':8.5,'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,'pdf.fonttype':42,'svg.fonttype':'none'})
def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig('build/'+name+'.'+ext,dpi=260,facecolor='white')
    plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(6.78,2.77),sharex=True,sharey=True)
fig.subplots_adjust(left=.083,right=.972,top=.80,bottom=.20,hspace=.38,wspace=.12)
for col,k in enumerate([6,8]):
    for row,t in enumerate([0,9]):
        ax=axes[row,col];e=E[k,t];ok=e['success']=='True';color=teal if ok else red
        b=sorted([d for d in points if d['trace_id']==e['trace_id']],key=lambda d:int(d['decision_id']))
        assert b[-1]['cache_requested']=='False' and not b[-1]['fidelity_mean_l2']
        x=[int(d['global_step_end']) for d in b[:-1]];y=[float(d['fidelity_mean_l2']) for d in b[:-1]]
        assert len(x)==int(e['fidelity_decisions']) and min(y)>24 and max(y)<60
        end=int(e['policy_steps'])
        ax.set(xlim=(0,800),ylim=(24,60),xticks=[0,200,400,600,800],yticks=[30,40,50,60])
        ax.grid(axis='y',color=pale,linewidth=.5);ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=7.5,pad=3)
        ax.plot(x,y,color=color,marker='o',ms=2.7,lw=1.15,clip_on=False)
        ax.axvline(end,color=gray,ls=(0,(2,2)),lw=.85,clip_on=False)
        ax.text(0,1.08,'Task '+str(t),transform=ax.transAxes,weight='bold')
        ax.text(1,1.08,('Success' if ok else 'Step limit')+f'  ·  {end} steps',color=color,transform=ax.transAxes,ha='right',fontsize=8)
        if row==0:ax.text(.5,1.43,f'K = {k}',transform=ax.transAxes,ha='center',fontsize=10,weight='bold')
fig.text(.012,.5,'Mean latent L2 distance',rotation=90,va='center')
fig.text(.52,.035,'Executed steps',ha='center')
save(fig,'figure3')
