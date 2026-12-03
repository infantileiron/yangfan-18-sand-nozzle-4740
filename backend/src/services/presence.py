"""Worker presence so a restarted worker can resume interrupted builds at once.

Each worker registers a short-lived key in Redis and refreshes it every loop.
A run or graph claimed by a worker whose key is gone can be taken over
immediately instead of waiting out the full database lease.
"""
from redis.exceptions import RedisError

from src.config.settings import redis

TTL = 20
KEY = "workbench:presence:"


def register(worker_id):
    try:
        redis.setex(f"{KEY}{worker_id}", TTL, "1")
    except RedisError:
        pass


def alive(worker_id):
    """True when the owner's heartbeat is present; unknown owners count as gone."""
    if not worker_id:
        return False
    try:
        return bool(redis.exists(f"{KEY}{worker_id}"))
    except RedisError:
        return None

