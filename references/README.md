# Referências e rastreabilidade

- historical.bib preserva as 13 entradas do manuscrito v0.3. additions.bib identifica o uso prévio do nome Evoformer em outra área. A citação de nomenclatura evita confusão de identidade.
- catalog.csv consolida 40 URLs distintas do inventário original. A coluna teste descreve ideias para avaliação. Não implica execução.
- extensions.csv desenvolve os itens B01 a B13 do mesmo inventário. novelty.csv registra limites de originalidade. experiments.json relaciona os trabalhos às intervenções históricas. Os registros mantêm a terminologia da época.
- Os manuscritos anteriores e o atual permanecem no acervo privado do autor.

## Leitura para a redação

| Pergunta | Fonte | Uso |
|---|---|---|
| O que já existia em busca de pipelines? | [TPOT](https://pmc.ncbi.nlm.nih.gov/articles/PMC12416094/) e [GAMA](https://arxiv.org/abs/2007.04911) | Situar contribuição e escolher concorrentes |
| Como interpretar o controle? | [Bergstra e Bengio](https://www.jmlr.org/papers/v13/bergstra12a.html) | Distinguir amostragem de evolução com pais selecionados |
| Qual o risco de reutilizar a validação? | [Cawley e Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) | Justificar teste externo intocado |
| Qual a unidade de comparação? | [Demšar](https://www.jmlr.org/papers/v7/demsar06a.html) | Adaptar o raciocínio entre bases ao caso de regressão |
| Como distinguir a denominação? | [Jumper et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8371605/) | Explicitar o escopo de regressão tabular |

As entradas históricas não foram todas conferidas em texto integral. Antes de submeter, verificar metadados, versão, páginas e aderência de cada citação usada. Não atribuir replicação de 40 algoritmos ao PaperLab.

## Data sources for the Portuguese report

- [Diabetes](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html), scikit-learn, raw features.
- [Engel](https://www.statsmodels.org/stable/datasets/generated/engel.html), income and food expenditure.
- [Fair](https://www.statsmodels.org/stable/datasets/generated/fair.html), time measure.
- [RAND HIE](https://www.statsmodels.org/stable/datasets/generated/randhie.html), outpatient visits.

The scripts read local package datasets. Original row-level datasets are excluded from this repository. Review dataset-specific terms before redistributing source observations.
