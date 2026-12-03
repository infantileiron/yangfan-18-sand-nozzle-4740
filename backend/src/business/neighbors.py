"""Durable, resumable neighbourhood search shared by every run on one input version.

OPTICS reachability graphs only depend on the scaled trial vectors, never on
``xi``.  Building them incrementally (core distances in chunks, then the
ordering loop point by point) lets several calculation sheets against the same
data version reuse one graph, and lets an interrupted build continue from the
last checkpoint without redoing finished work.  The step order, tie-breaking,
rounding and ``inf`` handling mirror scikit-learn's ``compute_optics_graph`` so
extracting clusters from the saved graph is bit-for-bit identical to a fresh
``OPTICS(...).fit_predict`` on the same vectors.
"""
import hashlib
import math
import time

import numpy as np

CHUNK = 128
ORDER_CHECKPOINT = 32
BUDGET_SECONDS = 4.0
MIN_SAMPLES = 6
MAX_EPS = 1.2
MIN_CLUSTER_SIZE = 12
METRIC = "minkowski"
P = 2
ALGORITHM = "auto"
LEAF_SIZE = 30


class Incomplete(Exception):
    """The timeout slice ended before the graph was complete."""


def signature(scaled):
    """Fingerprint the exact vectors a graph is built from."""
    payload = np.ascontiguousarray(np.asarray(scaled, dtype=float)).tobytes()
    return hashlib.sha256(payload).hexdigest()


def start(n):
    return {
        "stage": "core", "core": None, "core_done": [], "progress": 0, "total": 2 * n,
        "ordering": [-1] * n, "reach": [None] * n, "pred": [-1] * n, "position": 0,
    }


def progress(payload, n):
    if payload.get("stage") == "order":
        return n + int(payload.get("position") or 0)
    return int(payload.get("progress") or 0)


def complete(payload):
    return (
        payload is not None
        and payload.get("stage") == "order"
        and int(payload.get("position") or 0) >= len(payload.get("ordering") or [])
    )


def build(scaled, save=None, budget=None):
    """Build the shared graph in one call (used by tests and parity checks)."""
    payload = start(int(scaled.shape[0]))
    advance(payload, scaled, save or (lambda _: None), budget=budget or math.inf)
    return payload


def _clean(values):
    """JSON-safe numbers: ``None`` stands in for ``inf``/``nan``."""
    result = []
    for value in np.asarray(values).tolist():
        number = float(value)
        result.append(None if math.isinf(number) or math.isnan(number) else number)
    return result


def _floats(values, missing):
    return np.asarray([missing if value is None else float(value) for value in values], dtype=float)


def _neighbors(scaled):
    from sklearn.neighbors import NearestNeighbors

    return NearestNeighbors(
        n_neighbors=MIN_SAMPLES, algorithm=ALGORITHM, leaf_size=LEAF_SIZE, metric=METRIC, p=P, n_jobs=1,
    ).fit(scaled)


def advance(payload, scaled, save, budget=BUDGET_SECONDS, deadline=None):
    """Extend the graph until complete or the time slice is spent.

    ``save(payload)`` is called after every finished chunk or block of ordered
    points, so an interruption loses at most one slice of work.  Raises
    :class:`Incomplete` when the graph is still unfinished.
    """
    from sklearn.metrics import pairwise_distances

    n = int(scaled.shape[0])
    payload.setdefault("total", 2 * n)
    if deadline is None:
        deadline = time.monotonic() + (BUDGET_SECONDS if budget is None else budget)

    if payload.get("stage", "core") == "core":
        core = np.full(n, np.nan) if payload.get("core") is None else _floats(payload["core"], np.nan)
        done = list(payload.get("core_done") or [])
        chunks = (n + CHUNK - 1) // CHUNK
        if len(done) < chunks:
            neighbor = _neighbors(scaled)
            for begin in range(0, n, CHUNK):
                chunk = begin // CHUNK
                if chunk in done:
                    continue
                stop = min(begin + CHUNK, n)
                core[begin:stop] = neighbor.kneighbors(scaled[begin:stop], MIN_SAMPLES)[0][:, -1]
                done.append(chunk)
                payload["core"] = _clean(core)
                payload["core_done"] = done
                payload["progress"] = stop
                save(payload)
                if time.monotonic() > deadline:
                    raise Incomplete
        core[core > MAX_EPS] = np.inf
        np.around(core, decimals=np.finfo(float).precision, out=core)
        payload["core"] = _clean(core)
        payload["stage"] = "order"
        payload["progress"] = n
        payload["position"] = 0
        payload["ordering"] = [-1] * n
        payload["reach"] = [None] * n
        payload["pred"] = [-1] * n
        save(payload)

    if payload.get("stage") == "order":
        ordering = np.asarray(payload["ordering"], dtype=int)
        reach = _floats(payload["reach"], np.inf)
        pred = np.asarray(payload["pred"], dtype=int)
        core = _floats(payload["core"], np.inf)
        position = int(payload.get("position") or 0)
        processed = np.zeros(n, dtype=bool)
        processed[ordering[:position]] = True
        neighbor = _neighbors(scaled)
        while position < n:
            pending = np.flatnonzero(~processed)
            point = int(pending[np.argmin(reach[pending])])
            processed[point] = True
            ordering[position] = point
            if core[point] != np.inf:
                indices = neighbor.radius_neighbors(scaled[point:point + 1], radius=MAX_EPS, return_distance=False)[0]
                unprocessed = np.compress(~np.take(processed, indices), indices)
                if unprocessed.size:
                    distances = pairwise_distances(
                        scaled[point:point + 1], scaled[unprocessed], METRIC, p=P, n_jobs=None,
                    ).ravel()
                    rdists = np.maximum(distances, core[point])
                    np.around(rdists, decimals=np.finfo(rdists.dtype).precision, out=rdists)
                    improved = np.where(rdists < np.take(reach, unprocessed))
                    reach[unprocessed[improved]] = rdists[improved]
                    pred[unprocessed[improved]] = point
            position += 1
            if position % ORDER_CHECKPOINT == 0 or position == n:
                payload["ordering"] = ordering.tolist()
                payload["reach"] = _clean(reach)
                payload["pred"] = pred.tolist()
                payload["position"] = position
                payload["progress"] = n + position
                save(payload)
                if position < n and time.monotonic() > deadline:
                    raise Incomplete


def extract(payload, xi):
    """Extract conditions from a complete graph, exactly like a full OPTICS fit."""
    from sklearn.cluster import cluster_optics_xi

    n = len(payload["ordering"])
    distance = np.arange(n)
    ordering = np.asarray(payload["ordering"], dtype=int)
    if not np.array_equal(np.sort(ordering), distance):
        raise ValueError("近邻计算不完整，不能提取工况。")
    reach = _floats(payload["reach"], np.inf)
    pred = np.asarray(payload["pred"], dtype=int)
    labels, _ = cluster_optics_xi(
        reachability=reach, predecessor=pred, ordering=ordering,
        min_samples=MIN_SAMPLES, min_cluster_size=MIN_CLUSTER_SIZE, xi=xi, predecessor_correction=True,
    )
    clusters = {int(label): np.flatnonzero(labels == label) for label in np.unique(labels) if label >= 0}
    if not clusters:
        raise ValueError("未提取到至少 12 条的稳定工况。请检查试带密度或调整 xi 后重算。")
    return labels, clusters
