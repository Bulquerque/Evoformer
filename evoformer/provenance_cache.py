"""Strict provenance-scoped cache for recursively cross-fitted ancestor outputs.

Never reuses training labels or in-sample predictions as OOF outputs. Keys
include topology, exact input/target bytes, groups, row identities, all folds,
random seed, and compiler/cache schema versions. Bounded by bytes and entries.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import numpy as np

from .fit_cache import array_digest
from .graph import GraphSpec


@dataclass(frozen=True)
class OOFProof:
    key: str
    subgraph_hash: str
    split_hash: str
    groups_hash: str
    row_ids_hash: str
    label_hash: str
    heldout_count: int
    train_val_disjoint: bool
    group_disjoint: bool


class ProvenanceOOFCache:
    """Process-local LRU: cached OOF arrays, not fitted entire models.

    Inference refits still happen. Storing a cached array is safe only if every
    byte of training context and the split plan matches. No disk persistence.
    """
    schema_version = 'provenance-oof-v2.0.0'

    def __init__(self, *, max_entries: int = 128, max_bytes: int = 64 * 1024 * 1024):
        if not isinstance(max_entries,int) or max_entries < 1:
            raise ValueError('max_entries must be positive')
        if not isinstance(max_bytes,int) or max_bytes < 1024:
            raise ValueError('max_bytes must be at least 1 KiB')
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self._records: OrderedDict[str, tuple[np.ndarray,OOFProof]] = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = self.evictions = 0
        self.proofs: list[OOFProof] = []

    @staticmethod
    def _split_digest(splits) -> str:
        digest = hashlib.sha256()
        for train, validation in splits:
            digest.update(array_digest(np.asarray(train,np.int64)).encode())
            digest.update(array_digest(np.asarray(validation,np.int64)).encode())
        return digest.hexdigest()

    def proof(self, *, subgraph:GraphSpec, seed:int, n_folds:int, X, y,
              groups, row_ids, splits) -> OOFProof:
        n = len(y)
        train_val_disjoint = True
        group_disjoint = True
        assigned = np.zeros(n,dtype=np.int32)
        for train, valid in splits:
            t=np.asarray(train,dtype=np.int64)
            v=np.asarray(valid,dtype=np.int64)
            if np.intersect1d(t,v).size:
                train_val_disjoint=False
            if groups is not None and np.intersect1d(groups[t], groups[v]).size:
                group_disjoint=False
            if np.intersect1d(row_ids[t],row_ids[v]).size:
                group_disjoint=False
            assigned[v]+=1
        if not train_val_disjoint or not group_disjoint or not (assigned == 1).all():
            raise ValueError('OOF split violates disjointness or heldout coverage')
        payload={
            'schema':self.schema_version,
            'graph':subgraph.fingerprint(),
            'seed':int(seed), 'folds':int(n_folds),
            'X':array_digest(X), 'y':array_digest(y),
            'groups':array_digest(groups), 'row_ids':array_digest(row_ids),
            'split':self._split_digest(splits),
        }
        h=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        return OOFProof(h,subgraph.fingerprint(),payload['split'],payload['groups'],
                        payload['row_ids'],payload['y'],int(assigned.sum()),
                        train_val_disjoint,group_disjoint)

    def get(self, proof: OOFProof):
        if proof.key in self._records:
            self.hits+=1
            self._records.move_to_end(proof.key)
            return self._records[proof.key][0].copy()
        self.misses+=1
        return None

    def put(self, proof: OOFProof, predictions):
        arr=np.ascontiguousarray(np.asarray(predictions,dtype=float))
        if not np.isfinite(arr).all() or len(arr)!=proof.heldout_count:
            raise ValueError('Cannot cache invalid OOF predictions')
        if arr.nbytes > self.max_bytes: return
        if proof.key in self._records:
            self.bytes-=self._records.pop(proof.key)[0].nbytes
        arr=arr.copy()
        self._records[proof.key]=(arr,proof)
        self.proofs.append(proof)
        self.bytes+=arr.nbytes
        while len(self._records)>self.max_entries or self.bytes>self.max_bytes:
            _,(old,_)=self._records.popitem(last=False)
            self.bytes-=old.nbytes
            self.evictions+=1

    def stats(self):
        return {'hits':self.hits,'misses':self.misses,'evictions':self.evictions,
                'entries':len(self._records),'bytes':self.bytes,
                'proofs_generated':len(self.proofs)}
