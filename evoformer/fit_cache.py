"""Auditable, bounded, in-process cache of safely shareable fitted leaf nodes.

Cache ONLY parent-free feature transforms and supervised base learners. Never
cache OOF aggregates, graph outputs, residual heads, or fold-sensitive parents.
The complete training arrays, labels, fitted hyperparameters and random seed
are hashed. Entries cannot migrate to another run/process automatically.
"""
from collections import OrderedDict
import hashlib
import json
import numpy as np


def array_digest(a):
    if a is None:
        return 'none'
    arr=np.ascontiguousarray(np.asarray(a))
    # Current graph API supports numeric X and y and optional simple grouping.
    if arr.dtype.kind in 'OUS':
        return hashlib.sha256(json.dumps(arr.tolist(),sort_keys=True,default=str).encode()).hexdigest()
    h=hashlib.sha256()
    h.update(str(arr.shape).encode());h.update(arr.dtype.str.encode());h.update(arr.tobytes())
    return h.hexdigest()


class LeafFitCache:
    def __init__(self,max_entries=128):
        if not isinstance(max_entries,int) or max_entries<1:
            raise ValueError('max_entries must be positive integer')
        self.max_entries=max_entries
        self._items=OrderedDict()
        self.hits=0;self.misses=0;self.evictions=0

    def key(self,node,seed,X,y,groups):
        payload={"op":node.op,"kind":node.kind,"params":node.params,
                 "optimizer":node.optimizer,"input_mode":node.input_mode,
                 "seed":int(seed),"X":array_digest(X),"y":array_digest(y),
                 "groups":array_digest(groups)}
        raw=json.dumps(payload,sort_keys=True,separators=(',',':'),default=str)
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self,key):
        if key in self._items:
            self.hits+=1
            self._items.move_to_end(key)
            return self._items[key]
        self.misses+=1
        return None

    def put(self,key,estimator,prediction):
        # Keep no copies of X/y in this cache. Fitted estimator might internally
        # retain its own reference data (k-NN, trees); max_entries bounds count.
        self._items[key]=(estimator,np.asarray(prediction,dtype=float).copy())
        self._items.move_to_end(key)
        while len(self._items)>self.max_entries:
            self._items.popitem(last=False);self.evictions+=1

    def stats(self):
        return {'hits':self.hits,'misses':self.misses,'evictions':self.evictions,
                'entries':len(self._items),'max_entries':self.max_entries}
