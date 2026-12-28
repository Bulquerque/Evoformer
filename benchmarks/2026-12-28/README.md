# Long-budget external evaluation — 28 December 2026
The 3.8.0 core source is unchanged (53 Python files matched the repository). This research snapshot adds 243 trajectories in the primary comparison and 81 complementary trajectories with the longer wall-time guard, across nine tasks, not independent replications of nine new datasets. No adaptive-policy promotion: 180 s eligibility RMSE was +1.02% vs original in the main panel, +2.07% in the complement. Please read the two frozen protocols and report before quoting results.

- [Article (Portuguese)](Evoformer_3_8_Artigo_Ampliado_2812.pdf) and [benchmark report](Evoformer_Benchmark_324_Concluido.pdf)
- [Main protocol](overnight_2812/PROTOCOL.md), [complement](extended_2812/PROTOCOL.md), [main aggregate results](overnight_2812/final_243/summary.csv), [complement aggregate results](extended_2812/final_81/summary.csv)
- [Editable manuscript and figures](manuscrito_atualizado/)
- Original unmodified source receipts are retained in the two corresponding private replication ZIPs; their hashes are in Evoformer_2812_dependencias.sha256. This directory includes code and derived tables, not raw receipts or redistributed third-party datasets.

## Reproduce locally
Install the repository package and tested dependencies, plus rdatasets. From the repository root:
```sh
python -m pip install -e .
python -m pip install -r requirements-tested.txt rdatasets
cd benchmarks/2026-12-28
mkdir -p overnight_2812/raw extended_2812/raw
export PYTHONPATH=.:../..
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python overnight_2812/run.py
python overnight_2812/aggregate.py --output overnight_2812/reproduced
python extended_2812/run.py
python extended_2812/aggregate.py --output extended_2812/reproduced
```
Do not use summarized rows as independent samples; results depend on hardware timing. Review data source licensing before redistribution. No manuscript was submitted to a journal.
