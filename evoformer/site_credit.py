"""Weak online site preference learned from COMPLETE validated DAG interventions.

This is deliberately a tiny contextual bandit, not a claimed causal estimator.
Updates use only validation outcomes from candidates already trained, and the
mutated location's structural role. No external-test labels enter the policy.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
import math
import random

from .graph import GraphSpec


def site_role(spec: GraphSpec, node_id: str) -> tuple[str, int, int]:
    graph=spec.ancestors(spec.output)
    depths={}
    uses=defaultdict(int)
    for node in graph.nodes:
        depths[node.id]=1+max((depths[p] for p in node.parents),default=0)
        for p in node.parents:uses[p]+=1
    if node_id not in depths:raise ValueError('Site is not in effective graph')
    node=next(n for n in graph.nodes if n.id==node_id)
    # Role features do not use y/holdout labels.
    return (f"{node.op}:{node.kind}" if node.op in ("base","residual") else node.op,
            min(2,depths[node_id]-1), int(uses[node_id]>1))


@dataclass
class CreditRecord:
    successes: int=0
    failures: int=0
    normalized_gain_sum: float=0.


class SiteCreditBook:
    def __init__(self, *, diagnostic_weight: float=.5, exploration: float=.2):
        if not 0<=diagnostic_weight<=1 or not 0<=exploration<=1:
            raise ValueError('Weights must be probabilities')
        self.diagnostic_weight=float(diagnostic_weight)
        self.exploration=float(exploration)
        self._credits: dict[tuple[str,tuple[str,int,int]],CreditRecord]={}
        self.updates=0

    def observe(self, parent: GraphSpec, site: str, action: str, parent_objective: float, candidate_objective: float):
        if not all(math.isfinite(float(a)) for a in (parent_objective,candidate_objective)):
            raise ValueError('Need finite validation objectives')
        key=(action,site_role(parent,site))
        record=self._credits.setdefault(key,CreditRecord())
        gain=(parent_objective-candidate_objective)/max(abs(parent_objective),1e-10)
        if gain>0:record.successes+=1
        else:record.failures+=1
        record.normalized_gain_sum+=float(max(-1.,min(1.,gain)))
        self.updates+=1

    def choose(self,spec: GraphSpec,action: str,sites: tuple[str,...],diagnostics: dict[str,float],
               rng: random.Random)->str:
        if not sites:raise ValueError('No eligible sites')
        if rng.random()<self.exploration:return rng.choice(sites)
        diag_vals=[float(max(0.,diagnostics.get(site,0.))) for site in sites]
        normalizer=max(diag_vals,default=0.)
        if normalizer>0:diag_vals=[x/normalizer for x in diag_vals]
        else:diag_vals=[.0 for _ in sites]
        choices=[]
        for i,site in enumerate(sites):
            credit=self._credits.get((action,site_role(spec,site)),CreditRecord())
            # Beta(1,1) uncertainty encourages testing under-explored sites.
            sampled=rng.betavariate(credit.successes+1,credit.failures+1)
            score=self.diagnostic_weight*diag_vals[i]+(1-self.diagnostic_weight)*sampled
            choices.append(score)
        return sites[max(range(len(sites)),key=lambda i:(choices[i],-i))]

    def report(self):
        return {'updates':self.updates,'entries':[{'action':k[0],'role':list(k[1]),
                 'successes':v.successes,'failures':v.failures,'gain_sum':v.normalized_gain_sum}
                for k,v in sorted(self._credits.items(),key=lambda x:str(x[0]))]}
