"""Analyze only completed synthetic external-test observations; no model retraining."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evoformer.graph import GraphSpec


def render_dot(spec):
    lines=['digraph Evoformer {','graph [rankdir=TB, bgcolor="white", pad=".3", nodesep=".35",ranksep=".55"];',
           'node [shape=box,style="filled,rounded",fontname="DejaVu Sans",fontsize=10];',
           'edge [color="#64748b",arrowsize=.7];','X [fillcolor="#e2e8f0",label="Features X"];']
    colors={'base':'#dbeafe','residual':'#fce7f3','stack':'#a7f3d0','mean':'#ccfbf1',
            'blend':'#ccfbf1','feature':'#fef3c7','attention':'#e9d5ff','boost':'#fde68a','bag':'#fecaca'}
    for n in spec.nodes:
        label=f'{n.op.upper()}\\n{n.kind}' if n.kind else n.op.upper()
        lines.append(f'"{n.id}" [label="{label}",fillcolor="{colors.get(n.op,"#e5e7eb")}"];')
        if not n.parents:lines.append(f'X -> "{n.id}";')
        else:
            for parent in n.parents:lines.append(f'"{parent}" -> "{n.id}";')
            if n.op in ('base','residual') and n.input_mode=='concat':
                lines.append(f'X -> "{n.id}" [style=dotted,color="#94a3b8"];')
    lines.append('}')
    return '\n'.join(lines)


def main(path):
    root=Path(path)
    df=pd.read_csv(root/'raw.csv')
    expected={'Ridge','ExtraTrees','MLP','XGBoost_tuned4','AGG_guided_cache',
              'AGG_guided_no_cache','AGG_random_cache','AGG_terrain_cache'}
    keys=df[['task','seed']].drop_duplicates()
    if df.duplicated(['task','seed','model']).any() or not all(set(g.model)==expected for _,g in df.groupby(['task','seed'])):
        raise ValueError('Incomplete or duplicated external result grid')
    if not np.isfinite(df[['rmse','seconds']]).all().all():raise ValueError('Nonfinite results')
    matrix=df.pivot(index=['task','seed'],columns='model',values='rmse').sort_index()
    time=df.pivot(index=['task','seed'],columns='model',values='seconds').sort_index()
    ratios=matrix.div(matrix['XGBoost_tuned4'],axis=0)
    overall={col:float(np.exp(np.log(ratios[col]).mean())) for col in ratios}
    by_task=ratios.groupby(level='task').apply(lambda group:np.exp(np.log(group).mean())).round(6)
    selected=['AGG_guided_cache','AGG_random_cache','AGG_terrain_cache','XGBoost_tuned4',
              'ExtraTrees','Ridge']
    cache_eq=np.allclose(matrix['AGG_guided_cache'],matrix['AGG_guided_no_cache'],rtol=1e-10,atol=1e-10)
    cache_saved=1-time['AGG_guided_cache']/time['AGG_guided_no_cache']
    winners=matrix.idxmin(axis=1).value_counts().to_dict()
    nonlin=['piecewise','interactions','smooth']
    nla=ratios[ratios.index.get_level_values('task').isin(nonlin)]
    results={
        'status':'completed external pilot',
        'n_scenarios':int(len(matrix)), 'n_results':int(len(df)),
        'model_names':sorted(df.model.unique().tolist()),
        'ratio_to_tuned_xgb':overall,
        'per_task_ratio_to_tuned_xgb':by_task.to_dict(orient='index'),
        'nonlinear_ratio_to_tuned_xgb':{c:float(np.exp(np.log(nla[c]).mean())) for c in nla},
        'median_seconds':time.median().to_dict(),
        'test_winners_by_model':winners,
        'cache_predictions_equal':bool(cache_eq),
        'cache_faster_pairs':int((cache_saved>0).sum()),
        'cache_median_paired_time_saving':float(cache_saved.median()),
        'cache_total_oof_hits':int(df[df.model=='AGG_guided_cache'].oof_hits.sum()),
        'caveats':['5 synthetic task families, 3 seeds each; results not statistical SOTA proof',
                   'Same candidate evaluation cap but not equal CPU budgets',
                   'Internal holdout reused adaptively; external labels never enter search',
                   'Complexity and time budgets are soft for in-process training',
                   'Guided search does not outperform random or Terrain in this pilot',
                   'OOD/extrapolation heavily influences aggregated relative RMSE'],
    }
    (root/'analysis.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf8')
    fig,ax=plt.subplots(figsize=(10,4.7))
    by_task[selected].plot.bar(ax=ax)
    ax.set_title('Evoformer v2 — RMSE relativo ao XGBoost ajustado por tarefa')
    ax.set_ylabel('RMSE relativo (menor é melhor)')
    ax.set_xlabel('Família sintética')
    ax.axhline(1,linestyle='--',linewidth=1)
    ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(root/'per_task_rmse.png',dpi=170);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,5))
    med=time.median().sort_values()
    ax.barh(med.index,med.values)
    ax.set_title('Tempo total mediano, incluindo busca e refit (CPU local)')
    ax.set_xlabel('Segundos por execução')
    fig.tight_layout();fig.savefig(root/'median_cost.png',dpi=170);plt.close(fig)

    examples=list((root/'traces').glob('*_AGG_random_cache.json'))
    chosen=None
    for example in examples:
        row=json.loads(example.read_text())
        spec=GraphSpec.from_dict(row['graph'])
        if len(spec.nodes)>=4:
            chosen=spec
            break
    if chosen is not None:
        (root/'example_evolved_graph.dot').write_text(render_dot(chosen),encoding='utf8')
        import subprocess
        subprocess.run(['dot','-Tpng',str(root/'example_evolved_graph.dot'),
                        '-o',str(root/'example_evolved_graph.png')],check=True)
    print('ANALYSIS')
    for model,v in sorted(overall.items(),key=lambda x:x[1]):
        print(f'{model:24} relative={v:.4f} median_seconds={time[model].median():.4f}')
    print('cache eq:',cache_eq,'wins:',winners)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--directory',default='results/v2/benchmark_final')
    args=parser.parse_args();main(args.directory)
