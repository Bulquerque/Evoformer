"""Render print-ready data graphics directly from aggregate CSVs."""
from .analyze import ROOT, NEW, SIM, PAIRS, gm
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

OUT = ROOT.parents[1]/'manuscrito'
names = dict(zip('grid parallel augmented shared linear restart evolve guided guided32 bandit rf placebo guided8 extra xgb residual tree hist svr mean'.split(),
    'Grade de 16|Paralela|Aumentada|Compartilhada|Ridge|Reinício|Evolução|Calibrada 16|Calibrada 32|Bandit|Random Forest|Placebo|Calibrada 8|ExtraTrees|XGBoost|Residual direta|Árvore|HistGradientBoosting|SVR|Média'.split('|')))
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
def num(v,d=2):
    return f'{v:.{d}f}'.replace('.',',')
def save(fig,name):
    fig.tight_layout(pad=.6)
    fig.savefig(OUT/(name+'.png'),dpi=270)
    plt.close(fig)
def heat(data,labels,name,height):
    fig,ax=plt.subplots(figsize=(6.5,height))
    ax.imshow(np.clip(data,-10,10),cmap='Greys',vmin=-16,vmax=17,aspect='auto')
    for (i,j),v in np.ndenumerate(data.to_numpy()):
        ax.text(j,i,('+' if v>0 else '')+num(v,1),ha='center',va='center',color='white' if v>3 else 'black')
    ax.set_yticks(range(len(data)),data.index)
    ax.set_xticks(range(len(labels)),labels)
    ax.xaxis.tick_top()
    save(fig,name)

def build():
    s=pd.read_csv(ROOT/'main.csv').set_index(['task','arm'])
    w=s.rmse.unstack().loc[NEW]
    z=pd.DataFrame({key:gm(r.div(r.linear,axis=0)) for key in ['rmse','mae'] for r in [s[key].unstack()]})
    z['rank']=w.rank(axis=1).mean()
    z['ms']=s.cpu.unstack().median()*200
    z.sort_values('rmse').to_csv(ROOT/'ranking.csv')
    tab=[[names[k],num(r.rmse,4),num(r.mae,4),num(r['rank']),num(r.ms,1)] for k,r in z.sort_values('rmse').iterrows()]
    pd.DataFrame(tab,columns=['Método','RMSE','MAE','Posição','CPU (ms)']).to_csv(OUT/'ranking.csv',index=False)
    c=pd.read_csv(ROOT/'contrasts.csv')
    labels=['Compartilhada / paralela','Evolução / reinício','Calibrada / bandit','Calibrada / placebo']
    stats=[[label,f"{r.wins} de 9",num(r.p,3),num(r.holm,3)] for label,r in zip(labels,c.itertuples())]
    pd.DataFrame(stats,columns=['Contraste','Vitórias','p bruto','p ajustado']).to_csv(OUT/'tests.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.6,2.7))
    ax.axvline(0,c='.4',ls=':')
    for i,r in c.iterrows():
        ax.plot([r.lo,r.hi],[i,i],lw=2,color='.35')
        ax.scatter(r.effect,i,c='k',s=36,zorder=4)
        ax.text(3.2,i,num(r.effect)+'%',va='center')
    ax.set_yticks(range(4),labels)
    ax.set_xlim(-4,4.5)
    ax.set_xticks(range(-4,4))
    ax.set_ylim(3.5,-.5)
    ax.set_xlabel('Variação do RMSE (%)')
    save(fig,'forest')
    pairs=PAIRS+[('guided','grid')]
    heat(pd.DataFrame({a+b:100*(w[a]/w[b]-1) for a,b in pairs}),
        ['Compart.\n/ paralela','Evolução\n/ reinício','Calibrada\n/ bandit','Calibrada\n/ placebo','Calibrada\n/ grade'],'tasks',3.85)
    rob=pd.read_csv(ROOT/'robust.csv')
    v=rob.pivot(index='panel',columns=['arm','base'],values='effect')
    v.index=['A','B','C','Blocos']
    heat(v[pairs],['Compart.\n/ paralela','Evolução\n/ reinício','Calibrada\n/ bandit','Calibrada\n/ placebo','Calibrada\n/ grade'],'robust',2.25)
    a=pd.read_csv(ROOT/'scores.csv').pivot(index='task',columns='arm',values='rmse').loc[SIM]
    heat(pd.DataFrame({i+j:100*(a[i]/a[j]-1) for i,j in PAIRS+[('guided','extra')]}),
       ['Compart.\n/ paralela','Evolução\n/ reinício','Calibrada\n/ bandit','Calibrada\n/ placebo','Calibrada\n/ ExtraTrees'],'sim',3)
    fig,axes=plt.subplots(1,2,figsize=(6.55,3))
    arms=['guided8','guided','guided32']
    for ax,col,title in zip(axes,['rmse','ms'],['RMSE relativo à Ridge','CPU por ajuste externo (ms)']):
        ax.plot(range(3),z.loc[arms,col],'-ok')
        ax.set_xticks(range(3),['8','16','32'])
        ax.set_xlabel('Candidatos')
        ax.set_title(title,fontsize=10)
        ax.grid(axis='y',alpha=.2)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t,_:num(t,3 if col=='rmse' else 0)))
        ax.margins(.15,.25)
    save(fig,'budget')
    d=pd.read_csv(ROOT/'folds.csv')
    d=d[d.task.isin(NEW)]
    fig,axes=plt.subplots(1,2,figsize=(6.5,2.85))
    for arm,color,offset,label in [('guided','black',-.18,'Calibrada'),('placebo','.65',.18,'Placebo')]:
        b=d[d.arm==arm]
        counts=b.nodes.value_counts().reindex(range(1,9),fill_value=0)
        axes[0].bar(counts.index+offset,counts,.35,color=color,label=label)
        y=b.groupby('task').positive.sum().loc[NEW]
        axes[1].bar(np.arange(9)+offset,y,.35,color=color)
    axes[0].legend(frameon=False,fontsize=8)
    axes[0].set_xticks(range(1,9))
    axes[0].set_ylim(0,19)
    axes[0].set_xlabel('Nós no grafo selecionado')
    axes[0].set_ylabel('Número de ajustes')
    axes[1].set_xticks(range(9),NEW,rotation=60,ha='right',fontsize=8)
    axes[1].set_ylabel('Ativações em 20 diagnósticos')
    axes[1].set_ylim(0,21)
    save(fig,'nodes')

if __name__=='__main__':
    build()
