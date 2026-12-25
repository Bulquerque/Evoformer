# Controlador adaptativo do Evoformer 3.8

A política toma decisões online mediante regras explícitas. Antes de avaliar uma alteração, consulta as últimas doze alterações e o saldo do orçamento. As quatro primeiras alterações usam o modo original. As observações de teste ficam fora do controlador. O bandit mantém sua memória. O texto da seção 7 e o código em evoformer/controller.py documentam os limiares.

## Reprodução

Use Python 3.12 e um terminal POSIX na raiz do repositório. Para usar o ambiente já instalado, comece pelos limites de threads. Os dados são fornecidos localmente após instalar o pacote rdatasets.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
python -m pip install --no-deps -e .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
python -m adaptive.analyze
python -m adaptive.figures
```

O manuscrito completo permanece em preparação. Os passos acima reproduzem as tabelas e figuras do estudo. Para gerar novamente os gráficos anteriores, siga validation/README.md e scale/README.md antes de rodar os comandos desta seção.

## Novo treinamento

```sh
python -m adaptive.run runs/ensaio/raw 6
python -m adaptive.short runs/ensaio/short_raw 2
python -m adaptive.analyze runs/ensaio
```

Os comandos aceitam um diretório e o número de processos. Diminua o paralelismo em máquinas com pouca memória. Cada trajetória concluída gera um JSON por gravação atômica. Uma nova chamada retoma o que falta. Use diretórios novos se o código, as dependências ou a configuração mudarem. Para reconstruir as figuras com outros dados, trabalhe em cópia, substitua as duas pastas de registros e regenere as análises. Revise todos os valores narrativos. Os cortes dependem do hardware, do cache e da carga. Sementes idênticas não garantem tempos ou trajetórias iguais.

## Usar como biblioteca

```python
from sklearn.datasets import make_friedman1
from evoformer import GrowthConfig, adaptive_morphogenesis_config, morphogenetic_search

X, y = make_friedman1(n_samples=1200, random_state=380)
growth = GrowthConfig(max_evaluations=40, rounds=40, max_nodes=6,
                      max_estimated_fits=15, random_state=801,
                      bases=("ridge", "tree", "extra_tree"))
cfg = adaptive_morphogenesis_config(seconds=12., growth=growth)
out = morphogenetic_search(X, y, config=cfg)
print([h["decision"] for h in out.history if "decision" in h][-1])
```

A biblioteca faz reajuste final por padrão e a parada é cooperativa. Para a comparação sem reajuste, use o coletor de adaptive/run.py com dados de treino. Por exemplo, `stream = fit(X, y, 'adaptativa', 801)` após importar fit de adaptive.run. O modelo elegível é `stream.models[12.][1]`. A previsão externa fica fora do cronômetro. O último modelo calculado pode ter terminado fora do limite. Os registros conservam essas avaliações tardias para auditoria.

## Arquivos e interpretação

- raw e short_raw contêm resultados de cada trajetória. Os horizontes declarados são 12 e 6 segundos. Os cortes de 5 e 8 s são leituras da execução de 12 s. Não some tempos repetidos na mesma trajetória.
- folds.csv registra tamanho de treino e teste, erro quadrático e absoluto somados, índice do vencedor, tempo de disponibilidade, candidaturas elegíveis e consumo efetivo da trajetória.
- scores.csv combina os erros das três divisões de cada base antes de calcular as métricas. comparisons.csv usa média geométrica por base. low e high são extremos da exclusão de uma base por vez. Não são intervalos de confiança.
- decisions.csv contém as decisões de alterações elegíveis, sem os três modelos de partida. state é o modo escolhido, change sinaliza mudança frente à alteração anterior e accepted indica substituição do líder. states.csv e timing.csv alimentam as figuras. O tempo restante informado ao controlador é interno ao motor. O relógio de elegibilidade externo começa antes da construção da configuração.
- O treino principal usa seis trabalhadores e o complementar usa dois. Parte das execuções ocorreu em paralelo. A CPU contabilizada é a do processo, limitada a uma thread numérica. O ambiente pode afetar a repetição.
- As sementes das divisões aleatórias são 380 e as sementes de busca são 801 a 803. O número máximo de candidatos é 3.000. O limite de 15 ajustes estimados e de seis nós foi aplicado a todas as políticas evolutivas desta etapa. A grade inicia com Ridge padronizada e alterna 15, 31, 7 e 63 folhas no boosting, com 50 etapas inicialmente e mais 25 por ciclo. A grade é um controle externo com capacidade distinta.
- A regra e o plano local são anteriores à agregação. Não houve pré-registro público nem ajuste supervisionado do controlador em outras tarefas. Os limiares têm caráter exploratório.

## Análise de influência em Diamonds

Após os resultados, examinamos a primeira divisão da base. O RMSE da política original nessa divisão foi de aproximadamente 2.588 dólares e o da conjunta, 1.376 dólares. Os máximos dos campos y e z no teste excederam os do treino. Para conferir no ambiente do projeto, execute este bloco Python a partir da raiz.

```python
from adaptive.run import load
import pandas as pd
import numpy as np

X, y, cuts = load("Diamonds")
train, test = cuts[0]
print(X[train].max(axis=0), X[test].max(axis=0))
d = pd.read_csv("adaptive/folds.csv")
v = d.query("task == 'Diamonds' and budget == 12").copy()
v["rmse"] = np.sqrt(v.sse / v.test)
print(v.pivot(index="fold", columns="arm", values="rmse"))
```

A análise não modifica os dados nem a especificação principal. A influência dos valores extremos é uma hipótese para uma avaliação posterior.
