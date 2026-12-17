"""Run store: an agent run and an eval file go into SQLite and come back out."""
from types import SimpleNamespace

from minirag import runstore


def fake_final():
    doc = SimpleNamespace(page_content="Phân kỳ KL không đối xứng.", metadata={"source": "data/kl.html",
                                                                            "section": "Phân kỳ KL"})
    call = {"name": "generate", "prompt": "p", "raw": "Không đối xứng [1].", "parsed": "-", "seconds": 1.5,
            "tokens_in": 120, "tokens_out": 30, "prompt_tokens": 118}
    grade = {"name": "grade", "prompt": "g", "raw": "{}", "parsed": None, "seconds": 0.5,
             "tokens_in": 50, "tokens_out": 5, "prompt_tokens": 49}
    return {"question": "KL có đối xứng không? Gửi tới a@b.com", "route": "retrieve", "answer": "Không đối xứng [1].",
            "grounded": "yes", "sufficient": True, "retries": 0, "relevant": [doc],
            "trace": [
                {"node": "route", "seconds": 0.2, "summary": "s", "decision": "d", "llm": [], "table": None},
                {"node": "retrieve", "seconds": 0.4, "summary": "s", "decision": "d", "llm": [],
                 "table": [{"#": 1, "truy vấn": "kl", "hạng trong truy vấn": 1, "điểm": "rerank 0.9",
                            "chunk": "kl.html › Phân kỳ KL"}]},
                {"node": "grade_documents", "seconds": 0.5, "summary": "s", "decision": "d", "llm": [grade]},
                {"node": "generate", "seconds": 1.5, "summary": "s", "decision": "d", "llm": [call]},
            ]}


def test_record_agent_run(tmp_path):
    db = tmp_path / "t.db"
    run_id = runstore.record_agent_run(fake_final(), source="test", config={"k": 4}, path=db)
    conn = runstore.connect(db)
    run = dict(conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone())
    assert run["path"] == "route → retrieve → grade_documents → generate"
    assert run["llm_calls"] == 2 and run["tokens_in"] == 170 and run["max_prompt_tokens"] == 118
    assert "a@b.com" not in run["question"]  # masked before writing
    assert run["refused"] == 0 and run["grounded"] == "yes"
    assert conn.execute("SELECT COUNT(*) FROM spans WHERE run_id = ?", (run_id,)).fetchone()[0] == 4
    parse = [r[0] for r in conn.execute("SELECT parse_ok FROM llm_calls WHERE run_id = ? ORDER BY span_seq", (run_id,))]
    assert parse == [0, None]  # grade: JSON not parsed; generate: plain text
    chunk = conn.execute("SELECT chunk, score_label FROM retrievals WHERE run_id = ?", (run_id,)).fetchone()
    assert tuple(chunk) == ("kl.html › Phân kỳ KL", "rerank 0.9")
    runstore.add_feedback(run_id, 1, "ok", path=db)
    assert conn.execute("SELECT rating FROM feedback").fetchone()[0] == 1


def test_eval_totals_uses_one_set_of_names():
    cli = {"mode": "retrieval-only", "config": {"golden": "g.json"},
           "metrics": {"hit_rate": 0.85, "mrr": 0.7, "recall@5": 0.875, "questions": 48,
                       "by_tag": {"exact_term": {"n": 8, "rr@k": 0.79, "recall@5": 1.0}}},
           "refusal": {"not_in_docs": {"n": 8, "refused": 5, "rate": 0.625}, "evidence_kept_rate": 0.85}}
    mode, totals, groups = runstore.eval_totals(cli)
    assert mode == "retrieval"
    assert totals["recall@5"] == 0.875 and totals["hit@k"] == 0.85 and totals["refused.not_in_docs"] == 0.625
    assert groups["by_tag"]["exact_term"]["mrr"] == 0.79
    page06 = {"totals": {"hit_at_1": 0.5, "hit_at_k": 1.0, "mrr": 0.75, "faithfulness": 0.9}}
    mode, totals, _ = runstore.eval_totals(page06)
    assert mode == "answers" and totals["recall@1"] == 0.5 and totals["faithfulness"] == 0.9
    agentic = {"agentic": {"summary": {"all": {"coverage": 1.0, "selective_accuracy": 0.8}, "by_tag": {}},
                           "rows": [{"id": "q1", "question": "?"}]}}
    mode, totals, _ = runstore.eval_totals(agentic)
    assert mode == "agentic" and totals["selective_accuracy"] == 0.8


def test_import_twice_replaces(tmp_path):
    import json

    db = tmp_path / "t.db"
    f = tmp_path / "cli_1.json"
    f.write_text(json.dumps({"time": "2026-12-17", "metrics": {"recall@5": 0.9}, "rows": [{"id": "a"}]}))
    first = runstore.record_eval_file(f, db=db)
    second = runstore.record_eval_file(f, db=db)
    conn = runstore.connect(db)
    assert first == second
    assert conn.execute("SELECT COUNT(*) FROM eval_runs").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM eval_items").fetchone()[0] == 1
