# Reproduzir o artigo

Execute na raiz da cópia extraída, com Python 3.12, em ambiente virtual novo. Os módulos de pesquisa ficam no repositório. A instalação do núcleo isolado não inclui os dados do artigo. Os pacotes de origem fornecem as bases, sem baixar registros avulsos. Os controles estatísticos usam sementes fixas.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
python -m pip install --no-deps -e .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
python -m validation.run runs/main --workers 2
python -m validation.stress runs/stress.csv 2
python -m validation.verify runs/main runs/stress.csv
```

Escolha caminhos vazios para os dois experimentos. O verificador compara os erros, estruturas finais, tamanhos das amostras, contagens diagnósticas e escolhas da grade com os registros distribuídos. As trajetórias individuais ficam disponíveis na rodada principal. O tempo de CPU varia e fica fora da igualdade numérica. Foram usados seis processos na rodada principal e cinco nas verificações adicionais, com uma thread por ajuste. A reprodução local usou seis processos em ambas. Tolerância relativa de 1e-7 para os erros. Diferenças de arquitetura ou versão podem afetar a seleção de candidatos próximos.

## Gerar as tabelas e figuras

Os comandos seguintes sobrescrevem os derivados dos dados de referência. Para gerar a partir de outra rodada, trabalhe numa cópia e substitua somente `validation/results/raw/` e `validation/results/stress.csv`.

```sh
python -m validation.analyze
python -m validation.plots
python -m validation.example
```

O último comando exige LibreOffice e Liberation Serif. O texto, os valores narrativos e a descrição das bases são editoriais. Revise-os ao mudar os dados. A Figura 1 verifica a topologia do exemplo antes de desenhá-lo.

## Conferir a análise

- `run.py` especifica atributos, geradores, parâmetros e cortes. A classe de Iris e Wine fica excluída. Não se distribuem as bases externas neste pacote.
- `results/raw/` contém 90 arquivos JSON com somas de erros, topologias, diagnósticos e trajetórias. `folds.csv` consolida 1.710 linhas. As colunas sse e sae somam erros quadráticos e absolutos. CPU em segundos.
- `results/stress.csv` contém 45 avaliações de grade na partição A e 1.350 avaliações nas divisões B, C e por blocos. A coluna best codifica Ridge (0 a 3), SVR (4 a 7), ExtraTrees (8 a 11) e boosting (12 a 15), em ordem crescente do parâmetro. O valor -1 identifica métodos fora da grade.
- `scores.csv` resume as 18 tarefas. `main.csv` acrescenta a grade nas nove novas, resultando em vinte colunas de métodos quando pivotado. `ranking.csv` contém razões de erro e tempo em milissegundos. `contrasts.csv` e `robust.csv` expressam variações em porcentagem.
- O placebo embaralha apenas o resíduo diagnóstico. A orientação local permanece desativada. O embaralhamento pode alterar o caminho aleatório posterior. As simulações compartilham sorteios e não entram nos testes formais.
- A pasta `paper/` preserva o piloto anterior de 285 registros. Eles não entram nas 3.105 avaliações atuais. O teste privado opcional não é necessário.

Para citar, use Hugo Penna de Bediaga Hickman, *Evoformer: viés indutivo e evolução da estrutura de grafos de regressão*, Rio de Janeiro, 2026, manuscrito de trabalho. A licença MIT rege o código do projeto. Consulte as condições das fontes antes de redistribuir dados de terceiros.
