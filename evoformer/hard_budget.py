"""Isolate an *entire* morphogenesis search, including final deployment refit.

Unlike the cooperative search time check, this watchdog terminates a process
that exceeds a hard elapsed wall-clock deadline. It also samples full-worker
RSS (including descendants) and accumulated CPU time; the latter two are
best-effort sampled bounds, not kernel-enforced memory/CPU quotas.

Workers send the pickled result through a temporary file, rather than sending
multi-megabyte models over a Pipe that might block after the deadline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import tempfile
import time
import traceback

from .isolation import ResourceLimits


class SearchBudgetExceeded(RuntimeError):
    def __init__(self, status: str, message: str):
        self.status=status
        super().__init__(f'{status}: {message}')


@dataclass(frozen=True)
class SearchResourceReport:
    wall_seconds: float
    sampled_peak_rss_mib: float
    sampled_cpu_seconds: float
    start_method: str
    status: str = 'ok'

    def to_dict(self):
        return asdict(self)


def _morphogenesis_worker(result_filename, error_filename, X, y, cfg, initial):
    # Top-level function for `spawn` and guarded main entrypoints.
    try:
        from threadpoolctl import threadpool_limits
        from .morphogenesis import morphogenetic_search
        with threadpool_limits(limits=1):
            result=morphogenetic_search(X,y,config=cfg,initial=initial)
        tmp=result_filename+'.part'
        with open(tmp,'wb') as fh:
            pickle.dump(result,fh,protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp,result_filename)
    except BaseException as exc:
        try:
            Path(error_filename).write_text(f'{type(exc).__name__}: {exc}\n'+traceback.format_exc(limit=6),encoding='utf8')
        except OSError:pass


def morphogenetic_search_isolated(X, y, *, config=None, initial=None,
                                  limits: ResourceLimits | None=None,
                                  max_cpu_seconds: float | None=None):
    """Run v2.4 search with a process-level deadline and monitored resources.

    Returns (MorphogenesisOutcome, SearchResourceReport). This API is not
    suitable for interactive notebook `spawn` without an importable main module;
    run a Python file under `if __name__ == '__main__':`.
    """
    import numpy as np
    import psutil
    from .morphogenesis import MorphogenesisConfig
    from .graph import GraphSpec

    cfg=config if config is not None else MorphogenesisConfig()
    if not isinstance(cfg,MorphogenesisConfig):
        raise TypeError('config must be MorphogenesisConfig')
    if initial is not None and not isinstance(initial,GraphSpec):
        raise TypeError('initial must be GraphSpec')
    limits=limits or ResourceLimits(seconds=60,rss_mib=1024)
    if max_cpu_seconds is not None and (not isinstance(max_cpu_seconds,(int,float)) or
                                        not np.isfinite(max_cpu_seconds) or max_cpu_seconds<=0):
        raise ValueError('max_cpu_seconds must be a positive finite number')
    x=np.asarray(X,dtype=float); yy=np.asarray(y,dtype=float)
    if x.ndim!=2 or yy.ndim!=1 or len(yy)!=len(x) or len(yy)<80:
        raise ValueError('Expected 2D X and at least 80 aligned labels')
    if not np.isfinite(x).all() or not np.isfinite(yy).all():
        raise ValueError('Nonfinite data')

    with tempfile.TemporaryDirectory(prefix='evoformer_isolated_') as tmp:
        path=str(Path(tmp)/'result.pkl')
        err=str(Path(tmp)/'error.txt')
        ctx=mp.get_context(limits.start_method)
        proc=ctx.Process(target=_morphogenesis_worker,args=(path,err,x,yy,cfg,initial))
        wall_start=time.perf_counter()
        proc.start()
        monitor=psutil.Process(proc.pid)
        peak=0
        observed_cpu=0.
        status='ok'
        try:
            while proc.is_alive():
                elapsed=time.perf_counter()-wall_start
                if elapsed>=limits.seconds:
                    status='timeout';break
                try:
                    children=[monitor]+monitor.children(recursive=True)
                    rss=0;cpu=0.
                    for p in children:
                        try:
                            rss+=p.memory_info().rss
                            t=p.cpu_times();cpu+=t.user+t.system
                        except psutil.Error:
                            continue
                    peak=max(peak,rss)
                    observed_cpu=max(observed_cpu,cpu)
                    if rss>limits.rss_mib*1024*1024:
                        status='memory_limit';break
                    if max_cpu_seconds is not None and observed_cpu>=max_cpu_seconds:
                        status='cpu_limit';break
                except psutil.Error:pass
                proc.join(timeout=limits.poll_seconds)
            if status!='ok':
                raise SearchBudgetExceeded(status,f'Isolated search exceeded {status} bound')
            proc.join(timeout=.2)
            if proc.exitcode!=0 or not Path(path).exists():
                detail=(Path(err).read_text(encoding='utf8') if Path(err).exists()
                        else f'Process exit code {proc.exitcode}; result file missing')
                raise RuntimeError('Isolated search failed: '+detail[:1000])
            with open(path,'rb') as f:
                outcome=pickle.load(f)
            report=SearchResourceReport(time.perf_counter()-wall_start,
                         peak/2**20,observed_cpu,limits.start_method)
            return outcome,report
        finally:
            if proc.is_alive():
                try:
                    for c in monitor.children(recursive=True):
                        try:c.kill()
                        except psutil.Error:pass
                except psutil.Error:pass
                proc.kill()
            proc.join(timeout=2)
