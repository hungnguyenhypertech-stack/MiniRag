"""
rag_trace.py: kept so old imports keep working. The code now lives in minirag/tracing.py.

`import rag_trace` returns the very same module object as `minirag.tracing`.
"""
import sys

from minirag import tracing

sys.modules[__name__] = tracing
