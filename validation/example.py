"""Trace and selected topology for a held-out Iris fold."""
import json
from .plots import ROOT, OUT, save, plt, np
from matplotlib.patches import FancyBboxPatch
r=next(t for t in json.loads((ROOT/'raw/Iris_1.json').read_text()) if t['arm']=='guided8')
assert [n['kind'] or n['op'] for n in r['graph']['nodes']]==['ridge','standard','extra_tree','mean']
fig,(ax,b)=plt.subplots(2,1,figsize=(6.45,4.1),height_ratios=[1,1.3])
ax.set(xlim=(0,10),ylim=(0,3))
ax.axis('off')
def box(x,y,w,label):
    ax.add_patch(FancyBboxPatch((x,y-.38),w,.76,boxstyle='round,pad=.04',fc='.96',ec='.2'))
    ax.text(x+w/2,y,label,ha='center',va='center')
def edge(x,y,a,c):
    ax.annotate('',xy=(a,c),xytext=(x,y),arrowprops=dict(arrowstyle='->',color='.2'))
box(.1,1.5,1.3,'Entrada')
box(3.65,2.4,1.8,'Ridge')
box(2,.65,2.45,'Padronização')
box(5,.65,2.3,'ExtraTree')
box(8,1.5,1.8,'Média')
for p in [(1.4,1.65,3.65,2.4),(1.4,1.3,2,.65),(4.45,.65,5,.65),(7.3,.65,8,1.3),(5.45,2.4,8,1.7)]:
    edge(*p)
h=[j for j in r['trace'] if j['status']=='ok']
loss=np.array([j['objective'] for j in h])
idx=np.arange(1,len(h)+1)
b.scatter(idx,loss,color='.5',s=17,label='Candidato')
b.step(idx,np.minimum.accumulate(loss),where='post',color='k',label='Mínimo acumulado')
b.set_xticks(idx)
b.set_ylabel('Objetivo interno')
b.set_xlabel('Ordem de avaliação')
b.legend(frameon=False,fontsize=8,loc='upper right')
save(fig,'example')
