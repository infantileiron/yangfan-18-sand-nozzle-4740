import json
import logging
import math
from datetime import timedelta

from sqlalchemy import select, update

from src.business import neighbors
from src.business.algorithm import analyze
from src.business.profile import PROFILE
from src.business.tracks import normalize
from src.config.settings import ARTIFACTS, Session
from src.constants.workflow import Stage
from src.models.base import new_id, utcnow
from src.models.dataset import Dataset
from src.models.neighborhood import Neighborhood
from src.models.run import Run
from src.services import neighborhoods, presence
from src.services.audit import record
from src.services.exports import result_keys
from src.utils.csv_data import render_csv

log = logging.getLogger(__name__)
LEASE = timedelta(minutes=10)
GRAPH_LEASE = timedelta(minutes=2)
MAX_ATTEMPTS = 3
MAX_GRAPH_ATTEMPTS = 6
SLICE_SECONDS = 3.0

GRAPH_FAILED = "共用近邻计算多次中断，暂不能提取工况。请检查服务后重新提交计算单。"


def _graph_for(db, run, dataset):
    """Attach the run to the shared graph for its exact input vectors.

    The row stays locked for the whole claim, so two workers cannot start two
    builds of the same version at once.
    """
    if run.neighborhood_id:
        graph = db.scalar(select(Neighborhood).where(Neighborhood.id == run.neighborhood_id).with_for_update())
        if graph is not None:
            return graph
    graph = neighborhoods.ensure(dataset)
    graph = db.scalar(select(Neighborhood).where(Neighborhood.id == graph.id).with_for_update())
    run.neighborhood_id = graph.id
    return graph


def _abandoned(owner, since, now, limit):
    """Whether a claim by ``owner`` can be taken over.

    Redis presence makes an interrupted worker visible within seconds; when
    the presence check is unavailable we fall back to the database lease.
    """
    if since is None or since < now - limit:
        return True
    alive = presence.alive(owner)
    return alive is False


def _claim_graph(graph, now, worker):
    """Exclusively attach this worker to the graph build, or report why not.

    Returns ``(verdict, reason)``: ``ready``, ``claimed``, ``busy`` or ``failed``.
    """
    if graph.status == "ready":
        return "ready", None
    if graph.status == "failed":
        return "failed", graph.error or GRAPH_FAILED
    if graph.status == "building":
        if not _abandoned(graph.worker, graph.updated_at, now, GRAPH_LEASE):
            return "busy", None
        # Only a takeover after an interruption counts against the budget;
        # a graceful time-slice pause just continues where it stopped.
        graph.attempts += 1
        if graph.attempts > MAX_GRAPH_ATTEMPTS:
            graph.status = "failed"
            graph.error = GRAPH_FAILED
            graph.lease = None
            graph.worker = None
            graph.updated_at = now
            graph.finished_at = now
            return "failed", graph.error
    graph.status = "building"
    graph.lease = new_id()
    graph.worker = worker
    graph.updated_at = now
    return "claimed", None


def claim(worker):
    now = utcnow()
    available = Run.status.in_((Stage.QUEUED.value, Stage.RUNNING.value))
    with Session.begin() as db:
        exhausted = db.scalars(
            select(Run).where(Run.status == Stage.RUNNING.value, Run.attempts >= MAX_ATTEMPTS)
            .with_for_update(skip_locked=True)
        ).all()
        for run in exhausted:
            if _abandoned(run.worker, run.started_at, now, LEASE):
                _fail(db, run, now, "后台任务多次中断。请提交新的计算单。")
        candidates = db.scalars(
            select(Run).where(available, Run.attempts < MAX_ATTEMPTS)
            .order_by(Run.created_at, Run.id).limit(20).with_for_update(skip_locked=True)
        ).all()
        for run in candidates:
            if run.status == Stage.RUNNING.value and not _abandoned(run.worker, run.started_at, now, LEASE):
                continue
            dataset = db.get(Dataset, run.dataset_id)
            if dataset is None:
                _fail(db, run, now, "找不到输入数据版本。请重新导入后提交计算单。")
                continue
            try:
                graph = _graph_for(db, run, dataset)
            except ValueError as exc:
                _fail(db, run, now, str(exc))
                continue
            except Exception:
                log.exception("Could not resolve a shared neighbourhood for %s", run.id)
                continue
            verdict, reason = _claim_graph(graph, now, worker)
            if verdict == "busy":
                continue
            if verdict == "failed":
                _fail(db, run, now, reason)
                continue
            run.status = Stage.RUNNING.value
            run.lease = new_id()
            run.worker = worker
            run.started_at = now
            run.attempts += 1
            return {
                "run_id": run.id, "lease": run.lease, "parameter": run.parameter,
                "rows": dataset.rows, "graph_id": graph.id,
                "graph_lease": graph.lease if verdict == "claimed" else None,
                "graph_state": graph.state, "graph_signature": graph.signature,
            }
        return None


def _fail(db, run, now, error):
    run.status = Stage.FAILED.value
    run.error = error
    run.finished_at = now
    run.lease = None
    record(db, "worker", "run_failed", run.id)


def verify_result(result):
    if not result["rows"]:
        raise ValueError("当前参数没有得到可交接的结果。请检查数据并调整参数。")
    samples = set()
    chart = PROFILE["chart"]["key"]
    for row in result["rows"]:
        if not set(result_keys()).issubset(row) or row["sample_id"] in samples:
            raise ValueError("算法结果包含重复样本或缺少导出列。")
        if not isinstance(row[chart], (float, int)) or not math.isfinite(row[chart]):
            raise ValueError("算法结果包含无效的图表数值。")
        samples.add(row["sample_id"])
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def _store(graph_id, lease, payload):
    """Persist one checkpoint; ignored once the build lease has moved on."""
    with Session.begin() as db:
        change = db.execute(update(Neighborhood).where(
            Neighborhood.id == graph_id, Neighborhood.lease == lease,
            Neighborhood.status == "building",
        ).values(
            state=payload, progress=neighbors.progress(payload, len(payload["ordering"])),
            updated_at=utcnow(),
        ))
        return change.rowcount > 0


def _restore(graph_id, graph_lease, payload):
    """Keep a time-slice pause from redoing work: save the slice's final points,
    reopen the graph for any worker and put the run back in the queue."""
    with Session.begin() as db:
        db.execute(update(Neighborhood).where(
            Neighborhood.id == graph_id, Neighborhood.lease == graph_lease,
            Neighborhood.status == "building",
        ).values(
            state=payload, progress=neighbors.progress(payload, len(payload["ordering"])),
            status="pending", lease=None, worker=None, updated_at=utcnow(),
        ))


def _abort(graph_id, lease, error):
    with Session.begin() as db:
        db.execute(update(Neighborhood).where(
            Neighborhood.id == graph_id, Neighborhood.lease == lease,
            Neighborhood.status == "building",
        ).values(status="failed", error=error, lease=None, worker=None,
                 updated_at=utcnow(), finished_at=utcnow()))


def _requeue(run_id, lease):
    """Hand the unfinished run back to the queue without burning an attempt."""
    with Session.begin() as db:
        run = db.get(Run, run_id)
        if run is None or run.lease != lease or run.status != Stage.RUNNING.value:
            return False
        run.status = Stage.QUEUED.value
        run.lease = None
        run.worker = None
        run.started_at = None
        run.attempts = max(0, run.attempts - 1)
        return True


def _finish(graph_id, lease):
    """Mark a graph ready only if this worker still owns the build lease."""
    with Session.begin() as db:
        graph = db.get(Neighborhood, graph_id)
        if graph is None:
            return None
        if graph.lease != lease or graph.status != "building":
            return graph.status
        graph.status = "ready"
        graph.error = None
        graph.lease = None
        graph.worker = None
        graph.updated_at = utcnow()
        graph.finished_at = utcnow()
        return "ready"


def _checkpoint(job, worker):
    """Save progress and keep this worker's presence fresh while it builds."""
    def save(state):
        presence.register(worker)
        _store(job["graph_id"], job["graph_lease"], state)
    return save


def _build(job, rows, scaled, worker):
    """Complete the shared graph for this run, or hand the work back.

    Returns ``(payload, built)``, or ``None`` when the work is no longer this
    worker's to finish (time slice ended, or another worker took over).  Only
    failures of the graph build itself poison the graph; a run-specific failure
    afterwards leaves it usable for other runs.
    """
    payload = job["graph_state"]
    if job["graph_lease"] is None:
        if payload is None or not neighbors.complete(payload):
            raise ValueError("共用近邻计算尚未凑齐，不能提取工况。")
        return payload, False
    payload = payload if payload and payload.get("stage") else neighbors.start(len(rows))
    try:
        neighbors.advance(
            payload, scaled,
            _checkpoint(job, worker),
            budget=SLICE_SECONDS,
        )
    except neighbors.Incomplete:
        _restore(job["graph_id"], job["graph_lease"], payload)
        _requeue(job["run_id"], job["lease"])
        return None
    if not neighbors.complete(payload):
        raise ValueError("近邻计算尚未凑齐，不能提取工况。")
    status = _finish(job["graph_id"], job["graph_lease"])
    if status == "failed":
        raise ValueError(GRAPH_FAILED)
    if status != "ready":
        # Another worker took the graph over; this payload is no longer authoritative.
        _requeue(job["run_id"], job["lease"])
        return None
    return payload, True


def execute(job, worker):
    run_id = job["run_id"]
    lease = job["lease"]
    error = None
    artifact = None
    result = None
    graph_id = job["graph_id"]
    built = False
    payload = None
    build_error = False
    try:
        rows, scaled, _, _ = normalize(job["rows"])
        if neighbors.signature(scaled) != job["graph_signature"]:
            raise ValueError("试带读数与共用近邻计算不一致，请重新提交计算单。")
        prepared = _build(job, rows, scaled, worker)
        if prepared is None:
            return
        payload, built = prepared
    except ValueError as exc:
        error = str(exc)
        build_error = True
    except Exception:
        log.exception("Run %s failed while preparing the shared neighbourhood", run_id)
        error = "计算或导出失败。请检查输入并重新提交。"
        build_error = True
    if error is None:
        try:
            labels, clusters = neighbors.extract(payload, job["parameter"])
            graph = None
            with Session() as db:
                graph = db.get(Neighborhood, graph_id)
            result = verify_result(analyze(rows, job["parameter"], labels, clusters, {
                "id": graph_id,
                "signature": job["graph_signature"],
                "checksum": graph.checksum if graph else None,
                "source": "built" if built else "reused",
                "built_for": "this run" if built else "another run on the same input version",
            }))
            artifact = f"{run_id}-{lease}.csv"
            path = ARTIFACTS / artifact
            temporary = path.with_suffix(".tmp")
            temporary.write_text("\ufeff" + render_csv(result["rows"], result_keys(), protect=True), encoding="utf-8")
            temporary.replace(path)
        except ValueError as exc:
            error = str(exc)
        except Exception:
            log.exception("Run %s failed", run_id)
            error = "计算或导出失败。请检查输入并重新提交。"
    if error:
        result = None
        if build_error and job["graph_lease"] is not None:
            _abort(graph_id, job["graph_lease"], error)
    stage = Stage.FAILED.value if error else Stage.SUCCEEDED.value
    with Session.begin() as db:
        change = db.execute(update(Run).where(Run.id == run_id, Run.lease == lease, Run.status == Stage.RUNNING.value).values(
            status=stage, result=result, artifact=artifact if not error else None, error=error, finished_at=utcnow(),
        ))
        if change.rowcount:
            record(db, "worker", f"run_{stage}", run_id)
    if artifact and (error or not change.rowcount):
        (ARTIFACTS / artifact).unlink(missing_ok=True)
