# Evoformer · Heterogeneous regression graphs

Hugo Penna de Bediaga Hickman · Dezembro de 2026

[Reproduzir a versão 3.8](adaptive/README.md) · [Plano e análise secundária](adaptive/plan.md) · [Benchmark ampliado de 28/12/2026](benchmarks/2026-12-28/README.md)

## Repository map

| Folder | Contents |
| --- | --- |
| [`evoformer/`](evoformer/) | Python package: graph specifications, model fitting, topology search and adaptive controller |
| [`examples/`](examples/) | Usage examples |
| [`tests/`](tests/) | Automated correctness and regression tests |
| [`adaptive/`](adaptive/README.md) | Current 3.8 protocol, archived runs, analysis and figures |
| [`scale/`](scale/README.md) | 3.7 timing and marginal-credit experiments |
| [`validation/`](validation/README.md) | 3.6 benchmark validation |
| [`manuscrito/`](manuscrito/) | Derived figures and tables for the forthcoming manuscript |
| [`paper/`](paper/README.md), [`docs/`](docs/) | Historical paper and methodology |
| [`results/`](results/README.md), [`references/`](references/README.md) | Earlier evidence and literature/data provenance |

**Release status:** public software research snapshot, manuscript forthcoming; experiments are exploratory and no peer-reviewed publication is claimed. The existing MIT software license does not grant redistribution rights to third-party datasets. See [Reproducibility and release notes](docs/REPRODUCIBILITY.md).

## Viés indutivo e evolução da estrutura de grafos de regressão

A versão 3.8.0 introduz um controlador online que alterna crédito por custo e filtro de estabilidade antes de avaliar a próxima alteração. As quatro políticas fixas seguem disponíveis. O controle adaptativo é opcional.

Em seis bases com 31.190 a 327.346 linhas, o RMSE relativo à política original caiu 0,260% na leitura de 5 s e 0,181% em 8 s, mas subiu 0,057% no prazo principal de 12 s. Com um prazo independente de 6 s, subiu 0,021%. Não se observou ganho estável. O relógio limita a elegibilidade de modelos concluídos. Operações iniciadas dentro da janela podem terminar depois dela.

- [Treinamento, API e auditoria](adaptive/README.md) · [Fontes dos dados](adaptive/sources.md)
- [Resultados por tarefa](adaptive/scores.csv) · [Contrastes](adaptive/comparisons.csv) · [Decisões](adaptive/decisions.csv)
- [Estudo anterior de 1 e 3 segundos](scale/README.md) · [Contagem de candidatos](validation/README.md)

### Versão 3.7.0

A busca permite atribuir crédito por redução de erro quadrático por segundo de CPU e filtrar trocas de líder pelo erro padrão da melhora. As duas opções são independentes e permanecem experimentais. Nas quatro bases empíricas, a variação do RMSE da combinação aos três segundos foi +0,038% e, na repetição, −0,113%. A política anterior continua como referência.

- [Instruções da extensão temporal](scale/README.md) e [protocolo local](scale/plan.md)
- [Resultados de um e três segundos](scale/scores.csv) e [contrastes por painel](scale/contrasts.csv)
- [Histórico de alterações](scale/edits.csv) e [repetição](scale/repeat_scores.csv)

### Primeira etapa, versão 3.6.0

Em nove bases novas, o diagnóstico residual reduziu o RMSE em 0,31% frente ao bandit. A diferença muda de sinal ao repetir o particionamento. A seleção convencional obteve o menor erro agregado. Nenhum dos quatro contrastes principais foi conclusivo após o ajuste de Holm.

- [Resultados de vinte métodos e variantes](validation/results/ranking.csv)
- [Quatro contrastes](validation/results/contrasts.csv) e [sensibilidade](validation/results/robust.csv)
- [Erros absolutos por base e método](validation/results/main.csv)
- [Análise piloto](paper/README.md) e documentação histórica em `docs/`

Research software for constructing, fitting and evolving heterogeneous directed acyclic graphs (DAGs). This independent project studies tabular regression. Its name overlaps with a component of AlphaFold [Jumper et al., 2021](https://doi.org/10.1038/s41586-021-03819-2). The two projects have no affiliation.

[Extensão empírica](docs/EXTENSION.md) · [Estudo em português](docs/ESTUDO.md) · [Protocol](docs/PROTOCOLO.md) · [References](references/README.md)

## Local installation

From this directory, using Python 3.12 in a fresh virtual environment:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
python -m pip install --no-deps -e .
python -m pytest -q
python -m evoformer.audit_study
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. The recorded environment uses xgboost-cpu on Linux. If unavailable, use the standard xgboost distribution instead. For the core only, use `python -m pip install .`. Install from this source tree to avoid unrelated packages with similar names.

## Build a model

```python
from sklearn.datasets import make_friedman1
from sklearn.model_selection import train_test_split
from evoformer import GrowthConfig, morphogenetic_search, reproducible_morphogenesis_config

X, y = make_friedman1(n_samples=440, n_features=8, noise=1, random_state=11)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, random_state=11)
growth = GrowthConfig(max_evaluations=16, n_folds=2, random_state=11,
                      bases=("ridge", "tree", "extra_tree"))
cfg = reproducible_morphogenesis_config(growth=growth, permutations=63)
fit = morphogenetic_search(Xtr, ytr, config=cfg)
print(fit.selected_spec.to_dict())
print(((fit.model.predict(Xte) - yte)**2).mean()**.5)
```

## Reproduce the evidence

```sh
python -m evoformer.study runs/pilot
python -m evoformer.study runs/control19 --permutations 19
python -m evoformer.composition runs/composition.csv
python -m examples.article_figure
```

Use fresh output paths. The 19-permutation control emits a deliberate warning. The figure reads the bundled results. CPU time varies by machine. The audit recomputes ratios from stored rows and checks graph fingerprints. It does not retrain models. To compare a fresh run, use `from evoformer.audit_study import audit` and call `audit(Path("runs/pilot"))` with pathlib.Path.

![Two paired comparisons](docs/comparisons.png)

The active API is under evoformer/. GraphSpec describes the program, GraphModel handles fitting, morphogenetic_search changes its topology. See [architecture and migration](docs/ARQUITETURA.md). The primary workflow uses finite numeric matrices and scalar outcomes with exchangeable rows. The optional v3.4 gate compares whole predictors. The archive contains legacy extensions with distinct assumptions, including classifiers and time-series examples. Only the listed workflows are supported by this pilot.

Software license in LICENSE. Attribution and third-party data rights must be reviewed separately. This source snapshot has not been peer reviewed; published software is not evidence of scientific superiority.

## Release 3.5.0.dev2

Run `python -m evoformer.reproduce runs/replay` from the repository root to retrain the four panels and compare all 285 final scores and applicable graph fingerprints with the archived rows. Use a new directory each time. To reproduce the extra three datasets alone, run `python -m evoformer.extension runs/extension`. The three added datasets produced a calibrated/unguided ratio of 0.9904. Neither this result nor the original 1.0613 supports a universal advantage.

The pinned environment covers the paper. For additional optional backends install the PyTorch CPU build for your platform and requirements-full.txt. The only private-input test requires a local price file and skips by design when absent. No private prices are included. The wheel contains software only. To build it locally run `python -m pip wheel --no-deps -w dist .`.

The current article and historical report drafts are not included in this public software snapshot. Derived results and analysis scripts are included; the manuscript is forthcoming.


## Long-budget evaluation (28 December 2026)

The [paired external benchmark](benchmarks/2026-12-28/README.md) extends the evidence to nine tasks and 324 trajectories across two protocols. At 180 s eligibility the optional adaptive policy had +1.02% and +2.07% RMSE relative to the original in the primary and extended panels, respectively. The original policy remains the reference. The folder includes the revised article, frozen methodology, reproduction scripts, aggregate tables and manifests, without redistributing external datasets or raw private archive receipts.
