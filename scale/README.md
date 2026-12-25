# Experimento com orçamento de CPU

O manuscrito está em preparação; as tabelas e figuras derivadas estão em `manuscrito/`. A etapa com contagem de candidatos permanece em [validation](../validation/README.md). Use Python 3.12 e execute na raiz do repositório extraído.

## Ambiente e auditoria rápida

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
python -m pip install --no-deps -e .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
python -m scale.analyze
python -m scale.figures
```

A análise percorre os arquivos JSON e confere o último líder aceito disponível em cada corte, os tamanhos e a completude dos blocos, a fórmula de custo e a separação externa dos participantes de RAND. O DOCX usa Liberation Serif. O texto corrido e os números citados em parágrafos são editoriais. As figuras 8 a 10 e a Tabela 4 são geradas pelos CSVs. Os gráficos das seções anteriores são reconstruídos com os comandos de validation.

## Novo treinamento sem alterar o material de referência

```sh
python -m scale.run runs/nova/raw --workers 6
python -m scale.repeat runs/nova/repeat 2
python -c "from pathlib import Path; from scale.analyze import run; run(Path('runs/nova'))"
```

Use caminhos novos. Cada processo trabalha com uma thread numérica. Reduza o número de processos se necessário. As sementes são fixas. A trajetória depende do custo medido de cada operação, do cache, do hardware e da carga. O segundo ensaio mantém as partições e altera a ordem relativa e o número de processos concorrentes. É uma verificação de sensibilidade operacional. Não representa novas observações.

## Interface da versão 3.7

```python
from evoformer import GrowthConfig, marginal_morphogenesis_config, morphogenetic_search
from sklearn.datasets import make_friedman1

X, y = make_friedman1(n_samples=1000, random_state=3)
growth = GrowthConfig(max_evaluations=32, rounds=32, random_state=701,
                      bases=("ridge", "tree", "extra_tree"))
cfg = marginal_morphogenesis_config(growth=growth, credit=True, gate=True)
out = morphogenetic_search(X, y, config=cfg)
print(out.selected_spec)
print([h["edit"] for h in out.history if "edit" in h][:3])
```

O exemplo acima usa contagem e reajuste padrão. Para o protocolo temporal exato, use `scale.run.fit(X, y, "marginal", 701)` com os dados de treino. A função retorna o coletor e o consumo de CPU. O modelo de três segundos fica em `coletor.models[3.0][0]`. A opção de tempo interna do motor é cooperativa. O coletor externo faz o corte de elegibilidade, incluindo a preparação da configuração. O prazo não interrompe uma operação nativa. Nunca use o último modelo sem verificar sua disponibilidade no prazo. O retorno por callback deve ser tratado como somente leitura.

## Dados e registros

O arquivo run.py especifica exatamente as colunas e sementes. Fair vem de statsmodels.datasets. Os demais arquivos são distribuídos em Statsmodels 0.15.0 nas pastas datasets/randhie/src, treatment/tests/results e sandbox/regression/tests/results. Os nomes são randhie.csv, cataneo2.csv e racd10data_with_transformed.csv. A instalação precisa incluir esses arquivos. O ZIP contém resultados agregados e nenhum registro individual dessas bases. A variável zper é usada apenas no agrupamento externo em RAND.

A grade alterna Ridge (penalizações 1, 0,1, 10, 100), boosting por histogramas (15, 7, 31, 63 folhas) e ExtraTrees (3, 1, 8, 16 observações por folha). Os ciclos seguintes aumentam o número de iterações e árvores, conforme run.py. A janela de tempo pode terminar no meio de um ciclo. A ordem é fixa e favorece soluções disponíveis cedo.

Os CSVs por dobra em raw e repeat registram erros quadráticos e absolutos somados, número da avaliação vencedora, instante em que ficou pronta, total de modelos elegíveis e tempo de CPU ao final da trajetória. Os dois cortes compartilham a mesma trajetória. Não some os dois valores de spent. Cada JSON contém o histórico de candidatos completos, incluindo candidatos tardios. Os arquivos .rejections registram propostas polinomiais acima do limite de atributos. A primeira execução interrompida classificou essa proteção como falha. As rodadas de Friedman e Híbrida foram refeitas por inteiro após corrigir o registro. Houve 23 rejeições por esse motivo na rodada final, com tempo contabilizado. Todas as demais falhas interrompem a execução.

Em edits.csv, gain e se têm unidades de erro quadrático. A coluna discounted divide a diferença pela variância do alvo. A coluna rate ajusta pelo custo de avaliação, com piso de 5 ms. A coluna reward contém o crédito do operador. O custo inclui ajuste e previsão interna, não o custo histórico de produzir o pai. O orçamento global inclui o restante da busca. O campo gate compara o candidato ao líder. O campo accepted combina o filtro e o objetivo penalizado. O filtro também se aplica às sementes após o grafo inicial. Os relatórios de operações excluem as sementes.
