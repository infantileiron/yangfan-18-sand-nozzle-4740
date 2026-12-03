import time

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, OperationalError

from src.business import neighbors
from src.business.tracks import normalize
from src.config.settings import Session
from src.models.neighborhood import Neighborhood


def _lookup(db, dataset_id, signature):
    return db.scalar(select(Neighborhood).where(
        Neighborhood.dataset_id == dataset_id, Neighborhood.signature == signature,
    ))


def ensure(dataset):
    """Return the shared graph row for this input version, creating it if needed.

    The signature covers the scaled trial vectors, so a changed reading set
    always gets its own graph.  Concurrent callers converge on one row: the
    unique constraint rejects the losing insert and the plain lookup makes a
    retry find the winner.
    """
    rows, scaled, _, _ = normalize(dataset.rows)
    signature = neighbors.signature(scaled)
    for attempt in range(5):
        try:
            with Session.begin() as db:
                graph = _lookup(db, dataset.id, signature)
                if graph is not None:
                    return graph
                graph = Neighborhood(
                    dataset_id=dataset.id, checksum=dataset.checksum, signature=signature,
                    status="pending", total=2 * len(rows), progress=0,
                )
                try:
                    with db.begin_nested():
                        db.add(graph)
                        db.flush()
                except IntegrityError:
                    pass
        except OperationalError:
            time.sleep(0.05 * (attempt + 1))
            continue
        with Session() as db:
            existing = _lookup(db, dataset.id, signature)
        if existing is not None:
            return existing
        time.sleep(0.05 * (attempt + 1))
    raise RuntimeError("共用近邻计算登记失败，请稍后重新提交计算单。")
