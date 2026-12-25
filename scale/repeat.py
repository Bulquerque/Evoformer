"""Timing sensitivity check on empirical tasks with the same folds and seeds."""
from . import run
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys


def pair(job):
    run.ARMS=['original','marginal']
    return run.job(job)


if __name__=='__main__':
    path=Path(sys.argv[1])
    path.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for k in pool.map(pair,[(path,t,f) for t in run.REAL for f in range(5)]):
            print(k,flush=True)
