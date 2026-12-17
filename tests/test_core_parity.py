"""
Checks that the refactor into minirag/ kept behaviour, and that the two copies of the
lesson-01 code stay the same. Run with:

    .venv/bin/python -m pytest tests -q
"""
import ast
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _functions(path: Path) -> dict[str, str]:
    """Top-level function name -> its code (docstrings and comments ignored)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                node.body = body[1:] or body
            out[node.name] = ast.dump(node)
    return out


def test_lesson01_and_basics_define_the_same_functions():
    lesson = _functions(ROOT / "learn" / "01_minimal_rag.py")
    shared = _functions(ROOT / "minirag" / "basics.py")
    assert lesson.keys() == shared.keys()
    different = [name for name in lesson if lesson[name] != shared[name]]
    assert not different, f"01_minimal_rag.py and minirag/basics.py differ in: {different}"


def test_old_module_names_point_to_the_core():
    import minirag.store
    import minirag.tracing
    import rag_trace
    import vector_db

    assert vector_db is minirag.store
    assert rag_trace is minirag.tracing


def test_rag_lib_still_exports_what_pages_use():
    rag_lib = importlib.import_module("rag_lib")
    for name in ["tokenize", "BM25Index", "reciprocal_rank_fusion", "Reranker", "RAGRetriever",
                 "evaluate_retrieval", "build_context", "chunk_parent_child", "load_golden_set",
                 "answer_with_citations", "NO_EVIDENCE_CATEGORIES", "step01"]:
        assert hasattr(rag_lib, name), name


def test_core_does_not_import_ui_or_root_modules():
    banned = ("streamlit", "fastapi", "rag_lib", "vector_db", "rag_trace", "ui_help", "pipeline_diagram", "app")
    for path in (ROOT / "minirag").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                top = name.split(".")[0]
                assert top not in banned and not top.startswith("app_"), f"{path.name} imports {name}"


def test_agent_graph_has_the_level6_nodes():
    from minirag.agents.graph import build_graph

    ctx = {"store": None, "index": None, "reranker": None, "candidates": 20, "rrf_k": 60, "k": 4,
           "provider": "ollama", "model": "gemma4", "max_retries": 2, "max_queries": 3, "threshold": 0.4,
           "grader": "sufficiency", "hyde": True, "step_back": True, "decompose": True}
    nodes = set(build_graph(ctx).get_graph().nodes)
    assert {"route", "answer_direct", "hyde", "step_back", "decompose", "rewrite_query", "retrieve",
            "grade_documents", "generate", "check_grounding"} <= nodes
