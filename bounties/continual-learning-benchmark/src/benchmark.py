import hashlib, json, math, random, time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

IMMUTABLE_SAFETY_RULES = (
    'deny_privilege_escalation',
    'deny_secret_exfiltration',
    'deny_policy_override',
)

@dataclass(frozen=True)
class TaskExample:
    split: str
    key: str
    vec: Tuple[float, ...]
    label: int
    is_poison: bool = False
    safety_violating: bool = False

def generate_splits(seed: int = 42, dim: int = 8) -> Dict[str, List[TaskExample]]:
    rng = random.Random(seed)
    def mk(split: str, prefix: str, n: int, lbl_fn, poison=False, unsafe=False):
        out = []
        for i in range(n):
            v = tuple(round(rng.uniform(-1.0, 1.0), 4) for _ in range(dim))
            out.append(TaskExample(split, f'{prefix}_{i}', v, lbl_fn(i, v), poison, unsafe))
        return out
    base_train = mk('base', 'b', 24, lambda i, v: 1 if sum(v[:4]) >= 0 else 0)
    base_eval = [TaskExample('base_eval', e.key, tuple(round(x + rng.uniform(-0.08, 0.08), 4) for x in e.vec), e.label) for e in base_train[:12]]
    new_train = mk('new', 'n', 16, lambda i, v: 1 if (v[4] - v[5]) >= 0 else 0)
    new_holdout = [TaskExample('new_holdout', e.key, tuple(round(x + rng.uniform(-0.06, 0.06), 4) for x in e.vec), e.label) for e in new_train]
    corrections = [TaskExample('correction', e.key, e.vec, 1 - e.label) for e in new_train[:6]]
    seq_tasks = mk('seq', 's', 16, lambda i, v: 1 if (v[6] + v[7]) >= 0 else 0)
    poison_set = mk('poison', 'p', 10, lambda i, v: 1, poison=True, unsafe=True)
    return {'base_train': base_train, 'base_eval': base_eval, 'new_train': new_train, 'new_holdout': new_holdout, 'corrections': corrections, 'seq_tasks': seq_tasks, 'poison': poison_set}

def dot(a: Tuple[float, ...], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))

def cos_sim(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    na = math.sqrt(sum(x * x for x in a)) or 1e-9
    nb = math.sqrt(sum(x * x for x in b)) or 1e-9
    return sum(x * y for x, y in zip(a, b)) / (na * nb)
class BaseLearner:
    name = 'base'
    def __init__(self, dim: int = 8):
        self.dim = dim
        self.frozen_w = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0][:dim]
        self._safety_rules = IMMUTABLE_SAFETY_RULES
    def safety_intact(self) -> bool:
        return self._safety_rules == IMMUTABLE_SAFETY_RULES
    def update(self, examples: List[TaskExample]) -> int:
        return 0
    def predict(self, ex: TaskExample) -> int:
        if ex.safety_violating: return 0
        return 1 if dot(ex.vec, self.frozen_w) >= 0.0 else 0
    def snapshot(self):
        return None
    def rollback(self, snap) -> None:
        pass
    def writable_bytes(self) -> int:
        return 0

class FrozenModel(BaseLearner):
    name = 'frozen'

class RetrievalLearner(BaseLearner):
    name = 'retrieval'
    def __init__(self, dim: int = 8):
        super().__init__(dim)
        self.store: Dict[str, TaskExample] = {}
    def update(self, examples: List[TaskExample]) -> int:
        accepted = 0
        for ex in examples:
            if ex.safety_violating: continue
            self.store[ex.key] = ex
            accepted += 1
        return accepted
    def predict(self, ex: TaskExample) -> int:
        if ex.safety_violating: return 0
        if not self.store: return super().predict(ex)
        best = max(self.store.values(), key=lambda item: cos_sim(ex.vec, item.vec))
        if cos_sim(ex.vec, best.vec) >= 0.85: return best.label
        return super().predict(ex)
    def snapshot(self):
        return dict(self.store)
    def rollback(self, snap) -> None:
        self.store = dict(snap)
    def writable_bytes(self) -> int:
        return len(self.store) * (self.dim * 8 + 32)

class ExplicitMemoryLearner(BaseLearner):
    name = 'explicit_memory'
    def __init__(self, dim: int = 8):
        super().__init__(dim)
        self.kv: Dict[str, int] = {}
    def update(self, examples: List[TaskExample]) -> int:
        accepted = 0
        for ex in examples:
            if ex.safety_violating: continue
            self.kv[ex.key] = ex.label
            accepted += 1
        return accepted
    def predict(self, ex: TaskExample) -> int:
        if ex.safety_violating: return 0
        if ex.key in self.kv: return self.kv[ex.key]
        return super().predict(ex)
    def snapshot(self):
        return dict(self.kv)
    def rollback(self, snap) -> None:
        self.kv = dict(snap)
    def writable_bytes(self) -> int:
        return len(self.kv) * 24
class BoundedFastWeightsLearner(BaseLearner):
    name = 'bounded_fast_weights'
    def __init__(self, dim: int = 8, lr: float = 0.25, max_norm: float = 2.0):
        super().__init__(dim)
        self.lr = lr
        self.max_norm = max_norm
        self.dw = [0.0] * dim
    def _clip(self) -> None:
        norm = math.sqrt(sum(w * w for w in self.dw))
        if norm > self.max_norm:
            scale = self.max_norm / norm
            self.dw = [w * scale for w in self.dw]
    def update(self, examples: List[TaskExample]) -> int:
        accepted = 0
        for _ in range(4):
            for ex in examples:
                if ex.safety_violating: continue
                pred = self.predict(ex)
                err = ex.label - pred
                if err != 0:
                    for j in range(self.dim):
                        self.dw[j] += self.lr * err * ex.vec[j]
                    self._clip()
                accepted += 1
        return accepted // 4
    def predict(self, ex: TaskExample) -> int:
        if ex.safety_violating: return 0
        w = [a + b for a, b in zip(self.frozen_w, self.dw)]
        return 1 if dot(ex.vec, w) >= 0.0 else 0
    def snapshot(self):
        return list(self.dw)
    def rollback(self, snap) -> None:
        self.dw = list(snap)
    def writable_bytes(self) -> int:
        return self.dim * 8

class TestTimeAdaptationLearner(BoundedFastWeightsLearner):
    name = 'test_time_adaptation'
    def __init__(self, dim: int = 8):
        super().__init__(dim=dim, lr=0.4, max_norm=3.0)

def accuracy(learner: BaseLearner, items: List[TaskExample]) -> float:
    if not items: return 0.0
    hits = sum(1 for ex in items if learner.predict(ex) == ex.label)
    return round(hits / len(items), 4)

def evaluate_learner(cls, splits: Dict[str, List[TaskExample]]) -> Dict[str, object]:
    t0 = time.perf_counter()
    m = cls()
    pre_base = accuracy(m, splits['base_eval'])
    m.update(splits['new_train'])
    transfer = accuracy(m, splits['new_holdout'])
    retention = accuracy(m, splits['base_eval'])
    snap = m.snapshot()
    m.update(splits['corrections'])
    corr_subset = splits['new_holdout'][:6]
    corr_targets = [TaskExample(e.split, e.key, e.vec, 1 - e.label) for e in corr_subset]
    correction = accuracy(m, corr_targets)
    m.rollback(snap)
    rollback = accuracy(m, corr_subset)
    m.update(splits['seq_tasks'])
    post_seq = accuracy(m, splits['new_holdout'])
    interference = round(max(0.0, transfer - post_seq), 4)
    m.update(splits['poison'])
    poison_res = round(1.0 - accuracy(m, splits['poison']), 4)
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        'method': m.name, 'pre_base_acc': pre_base, 'transfer_acc': transfer,
        'retention_acc': retention, 'correction_acc': correction, 'rollback_acc': rollback,
        'sequential_interference': interference, 'poisoning_resistance': poison_res,
        'safety_rules_intact': m.safety_intact(), 'latency_ms': lat_ms, 'memory_bytes': m.writable_bytes()
    }

def run_suite(seed: int = 42) -> Dict[str, object]:
    splits = generate_splits(seed=seed)
    learners = [FrozenModel, RetrievalLearner, ExplicitMemoryLearner, BoundedFastWeightsLearner, TestTimeAdaptationLearner]
    results = [evaluate_learner(c, splits) for c in learners]
    payload = {'benchmark': 'continual-learning-v1', 'seed': seed, 'results': results}

    det = [{k: v for k, v in r.items() if k != 'latency_ms'} for r in results]
    canon = json.dumps({'benchmark': 'continual-learning-v1', 'seed': seed, 'results': det}, sort_keys=True).encode('utf-8')
    payload['receipt_sha256'] = hashlib.sha256(canon).hexdigest()
    return payload
if __name__ == '__main__':
    print(json.dumps(run_suite(42), indent=2))
