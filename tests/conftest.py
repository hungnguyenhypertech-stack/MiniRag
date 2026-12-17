"""Tests import the lessons' shims (rag_lib, vector_db, rag_trace) from learn/, like the lessons do."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "learn"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
