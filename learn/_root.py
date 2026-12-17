"""
Put the project folder on sys.path, so the lessons in learn/ can import the shared core (minirag/)
whether they run with `streamlit run learn/app.py` or `python learn/02_chunking.py`.
Imported first by app.py and by the rag_lib, vector_db and rag_trace shims.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
