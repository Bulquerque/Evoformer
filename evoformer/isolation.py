"""Process-isolated candidate evaluation, with monitored RSS and wall-clock limits.

Hard timeout is enforced by terminating the worker, not by relying on a
cooperative estimator. Resident set size is sampled (not exact peak memory),
and includes native allocations visible to the OS. A new worker is used per fit.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import multiprocessing as mp
import time
import traceback
from typing import Any


@dataclass(frozen=True)
class ResourceLimits:
    seconds: float = 30.
    rss_mib: float = 512.
    poll_seconds: float = 0.015
    start_method: str = "spawn"  # fork is Linux/Unix-only, potentially unsafe after multithreading

    def __post_init__(self):
        if self.seconds <= 0 or self.rss_mib <= 0 or not 0.005 <= self.poll_seconds <= 0.5:
            raise ValueError('Expected positive timeout, RSS cap and polling interval')
        if self.start_method not in ('spawn', 'fork') or self.start_method not in mp.get_all_start_methods():
            raise ValueError('Unsupported multiprocessing start method')


@dataclass
class IsolatedResult:
    status: str
    metrics: dict[str, float]
    elapsed_seconds: float
    peak_rss_mib: float
    error: str | None = None

    def to_dict(self):
        return asdict(self)


def _worker(conn, spec, Xtr, yt, Xv, yv, task, seed, n_folds, groups):
    try:
        import numpy as np
        from threadpoolctl import threadpool_limits
        from .graph import GraphSpec, GraphModel
        from .runtime import RuntimeNode
        from .classification import EvoformerClassifier
        from .differentiable import JointGraphRegressor
        from sklearn.metrics import log_loss, balanced_accuracy_score
        from .specs import Base, Wrap
        from .policies import TrainableGraph
        if task not in ('regression','classification','joint'):
            raise ValueError('Unsupported task')
        with threadpool_limits(limits=1):
            start = time.perf_counter()
            if isinstance(spec, TrainableGraph):
                if task != 'regression':
                    raise ValueError('TrainableGraph is currently regression-only')
                model = (JointGraphRegressor(spec.graph,epochs=spec.epochs,lr=spec.lr,random_state=seed).fit(Xtr,yt)
                         if spec.training == 'joint' else
                         GraphModel(spec.graph,random_state=seed,n_folds=n_folds).fit(Xtr,yt,groups=groups))
            elif task == 'classification':
                if not isinstance(spec, (Base,Wrap)):
                    raise ValueError('Classification requires Base or Wrap')
                model = EvoformerClassifier(spec, random_state=seed, n_folds=n_folds).fit(Xtr, yt)
            elif task == 'joint':
                if not isinstance(spec, GraphSpec):
                    raise ValueError('Joint optimization requires GraphSpec')
                model = JointGraphRegressor(spec, random_state=seed, epochs=50).fit(Xtr, yt)
            elif isinstance(spec, GraphSpec):
                model = GraphModel(spec, random_state=seed, n_folds=n_folds).fit(Xtr, yt, groups=groups)
            else:
                model = RuntimeNode(spec, seed).fit(Xtr, yt)
            fit_seconds = time.perf_counter()-start
            start = time.perf_counter()
            if task == 'classification':
                labels = model.predict(Xv)
                probas = model.predict_proba(Xv)
                metrics = {'balanced_accuracy': float(balanced_accuracy_score(yv,labels)),
                           'log_loss': float(log_loss(yv,probas,labels=model.classes_))}
            else:
                preds = np.asarray(model.predict(Xv),float)
                metrics = {'rmse': float(np.sqrt(np.mean((preds-yv)**2))),
                           'mae': float(np.mean(np.abs(preds-yv)))}
            metrics.update({'fit_seconds':fit_seconds,'predict_seconds':time.perf_counter()-start})
            if not all(np.isfinite(v) for v in metrics.values()):
                raise ValueError('Nonfinite metric')
            conn.send(('ok',metrics,None))
    except BaseException as exc:
        conn.send(('failed',{},f'{type(exc).__name__}: {exc}'))
    finally:
        conn.close()


def evaluate_isolated(spec, X_train, y_train, X_valid, y_valid, *, task='regression',
                      seed=42, n_folds=3, groups=None, limits:ResourceLimits|None=None):
    """Isolate a candidate fit and return metrics without exposing fitted state.

    Inputs must be prepared by a caller using leak-free train/validation indices.
    Timeout includes spawn/import/pickling startup. Memory is a sampled RSS cap
    for the worker process, not a proof of absolute peak usage.
    """
    import numpy as np
    try:
        import psutil
    except ImportError as e:
        raise ImportError('Resource isolation requires: pip install evoformer[resources]') from e
    limits = limits or ResourceLimits()
    Xtr, yt, Xv, yv = (np.asarray(X_train,float),np.asarray(y_train),
                       np.asarray(X_valid,float),np.asarray(y_valid))
    if Xtr.ndim != 2 or Xv.ndim != 2 or Xtr.shape[1] != Xv.shape[1] or len(Xtr) != len(yt) or len(Xv) != len(yv):
        raise ValueError('Incompatible datasets')
    if not np.isfinite(Xtr).all() or not np.isfinite(Xv).all():
        raise ValueError('Nonfinite feature matrix')
    groups = None if groups is None else np.asarray(groups)
    if groups is not None and groups.shape != (len(yt),):
        raise ValueError('Groups must align with training data')
    ctx = mp.get_context(limits.start_method)
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_worker,args=(child,spec,Xtr,yt,Xv,yv,task,int(seed),int(n_folds),groups))
    start = time.perf_counter()
    proc.start()
    child.close()
    peak = 0.
    outcome = None
    cap = limits.rss_mib*1024**2
    try:
        p = psutil.Process(proc.pid)
        while True:
            if parent.poll(0):
                status, metrics, error = parent.recv()
                outcome = IsolatedResult(status,metrics,time.perf_counter()-start,peak/2**20,error)
                break
            if time.perf_counter()-start >= limits.seconds:
                outcome = IsolatedResult('timeout',{},time.perf_counter()-start,peak/2**20,'Candidate time limit exceeded')
                break
            try:
                rss = p.memory_info().rss
                for child_proc in p.children(recursive=True):
                    try:
                        rss += child_proc.memory_info().rss
                    except psutil.Error:
                        pass
                peak = max(peak,float(rss))
                if rss > cap:
                    outcome = IsolatedResult('memory_limit',{},time.perf_counter()-start,peak/2**20,'RSS cap exceeded')
                    break
            except psutil.Error:
                if not proc.is_alive():
                    break
            proc.join(timeout=limits.poll_seconds)
            if not proc.is_alive() and not parent.poll(0):
                break
        if outcome is None:
            outcome = IsolatedResult('crashed',{},time.perf_counter()-start,peak/2**20,
                                     f'Worker terminated, exit code {proc.exitcode}')
    finally:
        if proc.is_alive():
            for child_proc in p.children(recursive=True):
                try:
                    child_proc.kill()
                except psutil.Error:
                    pass
            proc.kill()
        proc.join(timeout=2)
        parent.close()
    return outcome


__all__ = ['ResourceLimits','IsolatedResult','evaluate_isolated']


def _fit_worker(conn, spec, X, y, seed, n_folds):
    """Send the fitted graph over the pipe; the parent receives before join."""
    try:
        import numpy as np
        from threadpoolctl import threadpool_limits
        from .graph import GraphModel
        with threadpool_limits(limits=1):
            model=GraphModel(spec,random_state=seed,n_folds=n_folds).fit(X,y)
        conn.send(('ok',model,None))
    except BaseException as exc:
        conn.send(('failed',None,f'{type(exc).__name__}: {exc}'))
    finally:
        conn.close()


def fit_graph_isolated(spec, X, y, *, seed=42, n_folds=2, limits:ResourceLimits|None=None):
    """Bound full graph refit by subprocess time and sampled RSS and return model.

    This avoids assuming that a successful smaller search fit guarantees a
    successful full-data refit. Resource bounds are best-effort RSS samples;
    no GPU memory metering is provided.
    """
    try:
        import psutil
    except ImportError as exc:
        raise ImportError('Install psutil for isolated full graph fit') from exc
    import numpy as np
    from .graph import GraphSpec
    if not isinstance(spec,GraphSpec):
        raise TypeError('Expected GraphSpec')
    X,y=np.asarray(X,float),np.asarray(y,float)
    limits=limits or ResourceLimits()
    ctx=mp.get_context(limits.start_method)
    parent,child=ctx.Pipe(duplex=False)
    worker=ctx.Process(target=_fit_worker,args=(child,spec,X,y,seed,n_folds))
    start=time.perf_counter()
    worker.start();child.close()
    monitor=psutil.Process(worker.pid)
    peak=0.
    try:
        while True:
            if parent.poll(0):
                status,model,error=parent.recv()
                if status=='ok':return model,{'seconds':time.perf_counter()-start,'rss_peak_sampled_mib':peak/2**20}
                raise RuntimeError(f'Isolated final refit failed: {error}')
            if time.perf_counter()-start >= limits.seconds:
                raise TimeoutError('Final graph refit exceeded allowed wall time')
            try:
                rss=monitor.memory_info().rss
                for c in monitor.children(recursive=True):
                    try:rss+=c.memory_info().rss
                    except psutil.Error:pass
                peak=max(peak,float(rss))
                if rss>limits.rss_mib*2**20:
                    raise MemoryError('Isolated final refit exceeded RSS limit')
            except psutil.Error:
                if not worker.is_alive():break
            worker.join(timeout=limits.poll_seconds)
            if not worker.is_alive() and not parent.poll(0):break
        raise RuntimeError(f'Final fit worker exited without result: exitcode={worker.exitcode}')
    finally:
        if worker.is_alive():
            try:
                for c in monitor.children(recursive=True):c.kill()
            except psutil.Error:pass
            worker.kill()
        worker.join(timeout=1.)
        parent.close()
