"""
vector_db.py: kept so old imports keep working. The code now lives in minirag/store.py.

`import vector_db` returns the very same module object as `minirag.store`, so module state
(the shared Qdrant client, the local-mode fallback) is shared by everyone who imports either name.
"""
import sys

import _root  # noqa: F401  (puts the project folder on sys.path)
from minirag import store

sys.modules[__name__] = store
