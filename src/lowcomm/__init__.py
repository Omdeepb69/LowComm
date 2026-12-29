"""Join scattered GPUs into one pool and run work on it.

    import lowcomm

    lowcomm.serve({"shout": bytes.upper})                 # on each machine (join code)
    lowcomm.map_tasks("shout", [b"hello", b"world"])      # anywhere (owner code)

See ``lowcomm.pool``.
"""

from lowcomm._version import __version__
from lowcomm.pool import connect, local_pool, map_tasks, serve

__all__ = ["__version__", "connect", "local_pool", "map_tasks", "serve"]
