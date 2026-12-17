"""API routes that do not need a model or the LLM (those are checked by hand, see the plan)."""
import pytest
from fastapi.testclient import TestClient

from minirag import runstore


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(runstore, "DB_PATH", tmp_path / "api.db")
    from api.main import app

    return TestClient(app)


def test_profiles_have_the_pipeline_settings(client):
    profiles = {p["name"]: p["settings"] for p in client.get("/api/profiles").json()["profiles"]}
    assert {"default", "fast", "expanded"} <= profiles.keys()
    assert profiles["default"]["strategy"] == "C" and profiles["default"]["k"] == 4
    assert profiles["expanded"]["hyde"] is True


def test_runs_feedback_and_online_metrics(client):
    from tests.test_runstore import fake_final

    run_id = runstore.record_agent_run(fake_final(), source="studio", config={"k": 4})
    listed = client.get("/api/runs").json()
    assert listed["total"] == 1 and listed["runs"][0]["run_id"] == run_id
    detail = client.get(f"/api/runs/{run_id}").json()
    assert [s["node"] for s in detail["spans"]] == ["route", "retrieve", "grade_documents", "generate"]
    assert detail["spans"][1]["retrievals"][0]["score_label"] == "rerank 0.9"
    assert client.post(f"/api/runs/{run_id}/feedback", json={"rating": -1}).json()["ok"]
    online = client.get("/api/metrics/online").json()
    assert online["runs"] == 1 and online["grounded_rate"] == 1.0 and online["feedback"]["down"] == 1
    assert client.get("/api/runs/nope").status_code == 404


def test_eval_compare_reports_noise(client):
    a = runstore.record_eval_run(source="t", mode="retrieval", config={}, totals={"recall@5": 0.875, "scored_questions": 48},
                                 rows=[{"id": "q1", "question": "?", "recall@5": 1.0}])
    b = runstore.record_eval_run(source="t", mode="retrieval", config={}, totals={"recall@5": 0.854, "scored_questions": 48},
                                 rows=[{"id": "q1", "question": "?", "recall@5": 0.0}])
    out = client.get(f"/api/eval/compare?a={a}&b={b}").json()
    delta = next(d for d in out["deltas"] if d["metric"] == "recall@5")
    assert round(delta["delta"], 3) == -0.021
    assert out["noise"]["one_question"] == 1 / 48
    assert abs(delta["delta"]) >= out["noise"]["one_question"] - 1e-9  # one question is a real change, not noise
    assert out["changed"][0]["id"] == "q1"


def test_agents_describe_the_unchanged_graph(client):
    nodes = [a["node"] for a in client.get("/api/agents").json()["agents"]]
    assert nodes[:2] == ["route", "answer_direct"] and "check_grounding" in nodes
