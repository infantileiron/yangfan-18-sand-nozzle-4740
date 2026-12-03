"""Initial schema for a fresh Compose volume."""
from sqlalchemy import inspect, text

from src.models.account import Account
from src.models.audit import Event
from src.models.dataset import Dataset
from src.models.neighborhood import Neighborhood
from src.models.review import Review
from src.models.run import Run

SCHEMA = (Account, Dataset, Neighborhood, Run, Review, Event)

ADDED_COLUMNS = {
    "runs": {
        "neighborhood_id": "CHAR(36)",
        "worker": "CHAR(36)",
    },
    "neighborhoods": {
        "worker": "CHAR(36)",
    },
}


def _extend(engine):
    """Add columns introduced after a volume was first initialised."""
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    with engine.begin() as connection:
        for table, columns in ADDED_COLUMNS.items():
            if table not in tables:
                continue
            existing = {column["name"] for column in inspector.get_columns(table)}
            for name, kind in columns.items():
                if name not in existing:
                    connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {kind} NULL"))


def migrate(engine):
    tables = [model.__table__ for model in SCHEMA]
    Account.metadata.create_all(engine, tables=tables)
    _extend(engine)
