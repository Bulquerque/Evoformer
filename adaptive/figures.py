"""Generate section 7 from audited results."""
from .analyze import ROOT,TASKS,STATES
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

OUT=ROOT.parent/'manuscrito'
NAMES=['Original','Crédito','Filtro','Conjunta','Adaptativa','Grade']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,
                     'xtick.major.size':0,'ytick.major.size':0})


def fmt(x,n=2):
    return f'{x:.{n}f}'.replace('.',',')


def finish(fig,title):
    fig.tight_layout(pad=.6)
    fig.savefig(OUT/(title+'.png'),dpi=280)
    plt.close(fig)


def build():
    scores=pd.read_csv(ROOT/'scores.csv')
    decisions=pd.read_csv(ROOT/'decisions.csv')
    events=decisions[decisions.horizon==12]
    w=scores[scores.budget==12].pivot(index='task',columns='arm',values='rmse')
    w=w.loc[TASKS,STATES+['adaptativa','grade']]
    w.columns=NAMES
    w.index.name='Base'
    w.map(lambda x:fmt(x,4 if x<10 else 2)).to_csv(OUT/'adaptive.csv')
    comp=pd.read_csv(ROOT/'comparisons.csv')
    desc=comp.query("base=='original' and metric=='rmse' and budget!=6").pivot(
        index='budget',columns='arm',values='pct')
    f,(ax,zoom)=plt.subplots(1,2,figsize=(6.6,2.75),sharex=True)
    for key,label,style,color in [('credito','Crédito',':o','.38'),('filtro','Filtro','--s','.6'),
                                 ('conjunta','Conjunta','-.^','.24'),('adaptativa','Adaptativa','-D','k')]:
        ax.plot(desc.index,desc[key],style,label=label,color=color,lw=1.4,ms=4)
        if key!='conjunta':
            zoom.plot(desc.index,desc[key],style,color=color,lw=1.4,ms=4)
    for chart in [ax,zoom]:
        chart.axhline(0,lw=.7,c='.45')
        chart.set_xticks(desc.index)
        chart.set_xlabel('CPU disponível (s)')
        chart.yaxis.set_major_formatter(FuncFormatter(lambda v,_:fmt(v,2)))
        chart.grid(axis='y',alpha=.14)
    ax.set_ylabel('Variação do RMSE (%)')
    zoom.set_title('Ampliação sem a conjunta',fontsize=9)
    ax.set_title('Quatro alternativas',fontsize=9)
    f.legend(*ax.get_legend_handles_labels(),frameon=False,ncol=4,loc='upper center',fontsize=8)
    f.tight_layout(rect=[0,0,1,.88])
    f.savefig(OUT/'lines38.png',dpi=280)
    plt.close(f)

    counts=pd.crosstab(events.task,events.state).reindex(index=TASKS,columns=STATES,fill_value=0)
    counts.to_csv(ROOT/'states.csv')
    pct=100*counts.div(counts.sum(axis=1),axis=0)
    f,ax=plt.subplots(figsize=(6.6,3.05))
    left=np.zeros(len(pct))
    for k,col in enumerate(STATES):
        v=pct[col].values
        ax.barh(np.arange(6),v,left=left,height=.64,label=NAMES[k],color=str([.88,.63,.38,.10][k]))
        for i,(l,a) in enumerate(zip(left,v)):
            if a>=7:
                ax.text(l+a/2,i,fmt(a,0)+'%',ha='center',va='center',
                        color='white' if k>=2 else 'black',fontsize=8)
        left+=v
    ax.legend(frameon=False,ncol=4,loc='lower center',bbox_to_anchor=(.5,1),fontsize=8)
    ax.set_yticks(range(6),TASKS)
    ax.invert_yaxis()
    ax.set_xlim(0,100)
    ax.set_xlabel('Participação nas alterações avaliadas (%)')
    finish(f,'states38')
    by=scores.pivot(index=['task','budget'],columns='arm',values='rmse')
    change=100*(by.adaptativa/by.original-1).unstack().loc[TASKS,[6.,12.]]
    change.to_csv(ROOT/'timing.csv')
    f,ax=plt.subplots(figsize=(6.5,3.1))
    ax.axvline(0,ls=':',c='.45')
    for k,row in enumerate(change.values):
        ax.plot(row,[k,k],color='.7',lw=1)
    for j,h in enumerate([6,12]):
        ax.scatter(change[h],np.arange(6),color=['.55','k'][j],marker=['o','D'][j],
                   s=26,label=f'{h} s',zorder=4)
    ax.set_yticks(range(6),TASKS)
    ax.invert_yaxis()
    ax.set_xlabel('Variação do RMSE da adaptativa frente à original (%)')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:fmt(v,2)))
    ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1))
    finish(f,'sensitivity38')


if __name__=='__main__':
    build()
