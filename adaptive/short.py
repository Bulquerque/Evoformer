"""Secondary comparison with a six-second horizon declared at startup."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from . import run


def short(job):
    run.LIMITS=(6.,)
    run.ARMS=['original','adaptativa']
    return run.work(job)


if __name__=='__main__':
    path=Path(sys.argv[1])
    path.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for item in pool.map(short,[(path,t,f) for f in range(3) for t in run.TASKS]):
            print(item,flush=True)
