"""Rebuild all numerical tables and the sensitivity figure from the experiment logs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "results"
LABEL = dict(diabetes="Diabetes", friedman="Friedman 1", linear="Linear", null="Ruído",
             threshold="Limiar", engel="Engel", fair="Fair", randhie="RAND HIE")


def matrix(file, column):
    p = pd.read_csv(DATA/file, keep_default_na=False).pivot(
        index=["task", "seed"], columns=column, values="rmse")
    if not (np.isfinite(p.values).all() and (p > 0).all().all()
            and set(p.index.get_level_values(1)) == {11,29,47}
            and (p.groupby(level=0).size() == 3).all()):
        raise ValueError("Invalid paired data")
    return p


def relative(p, base):
    return np.exp(np.log(p.div(p[base], axis=0)).groupby(level=0).mean())


def gm(v):
    return np.exp(np.log(v).mean())


def rebuild():
    comp = relative(matrix("composition.csv","architecture"),"parallel")
    comp.loc["Média"] = gm(comp)
    comp.rename(index=LABEL).to_csv(ROOT/"composicao.csv")
    diagnostic, search, influence = [], [], []
    for name in ("control19","pilot","extension"):
        p = matrix(name+"/scores.csv","arm")
        records = [json.loads(line) for line in (DATA/name/"graphs.jsonl").read_text().splitlines()]
        guided = [r["search"] for r in records if r["arm"] == "calibrated"]
        probes = [e["strength"] for g in guided for e in g["history"]
                  if e["status"] == "diagnostic_calibration"]
        h = pd.DataFrame([(r["task"],r["seed"],r["arm"],r["search"]["graph_hash"])
                          for r in records], columns=["task","seed","arm","hash"]).pivot(
                              index=["task","seed"],columns="arm",values="hash")
        diagnostic.append([name,len(probes),sum(v>0 for v in probes),
                           (h.calibrated==h.bandit).sum(),len(h)])
        if name=="control19":
            continue
        block = "Piloto" if name=="pilot" else "Extensão"
        r = relative(p,"unguided")
        r["incremental"] = r.calibrated / r.bandit
        for task in r.index:
            influence.append([block,LABEL[task],gm(r.calibrated.drop(task)),gm(r.calibrated)])
        r.loc[block] = gm(r)
        search.append(r.rename(index=LABEL))
    pd.concat(search).to_csv(ROOT/"busca.csv")
    pd.DataFrame(diagnostic,columns=["panel","probes","positive","same","pairs"]).to_csv(
        ROOT/"diagnosticos.csv",index=False)
    df = pd.DataFrame(influence,columns=["panel","omitted","ratio","full"])
    df.to_csv(ROOT/"sensibilidade.csv",index=False)
    fig,ax = plt.subplots(figsize=(7.2,3.15))
    for i,row in df.iterrows():
        v = (row.ratio-1)*100
        ax.plot([0,v],[i,i],color=".45",lw=1)
        ax.scatter(v,i,marker="o" if i<5 else "s",s=24,color="black")
        ax.text(v+.19,i,f"{v:+.2f}%".replace(".",","),va="center",fontsize=9)
    ax.set_yticks(range(len(df)),df.omitted)
    ax.set_xlim(-2,10)
    ax.set_ylim(7.6,-.6)
    ax.axvline(0,color="black",lw=.8)
    ax.axhline(4.5,color=".6",lw=.7,linestyle=":")
    ax.set_xlabel("Variação do RMSE após excluir a tarefa indicada (%)")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=9)
    fig.tight_layout()
    fig.savefig(ROOT/"sensibilidade.png",dpi=240)
    plt.close(fig)


if __name__=="__main__":
    rebuild()
