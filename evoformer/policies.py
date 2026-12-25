"""Serializable training policy as part of a searchable Evoformer program.

The same inference topology can be compared under staged cross-fitting or
joint autograd when every node is differentiable. Unsupported modes fail fast.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from .graph import GraphSpec
from .differentiable import JointGraphRegressor


@dataclass(frozen=True)
class TrainableGraph:
    graph: GraphSpec
    training: str = 'staged'  # staged | joint
    epochs: int = 60
    lr: float = .02

    def __post_init__(self):
        if not isinstance(self.graph,GraphSpec):
            raise TypeError('TrainableGraph requires GraphSpec')
        if self.training not in ('staged','joint') or not 1 <= self.epochs <= 300 or not 0 < self.lr <= .5:
            raise ValueError('Invalid training policy')
        if self.training=='joint':
            JointGraphRegressor(self.graph,epochs=self.epochs,lr=self.lr)

    def to_dict(self):
        return {'type':'evoformer.trainable_graph.v1','graph':self.graph.to_dict(),
                'training':self.training,'epochs':self.epochs,'lr':self.lr}

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True,
                                       separators=(',',':')).encode()).hexdigest()

    @classmethod
    def from_dict(cls,data):
        if set(data)!={'type','graph','training','epochs','lr'} or data['type']!='evoformer.trainable_graph.v1':
            raise ValueError('Unknown training program serialization')
        return cls(GraphSpec.from_dict(data['graph']),data['training'],data['epochs'],data['lr'])


__all__=['TrainableGraph']
