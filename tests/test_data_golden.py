"""Dữ liệu screen (edit, trash, restore) and the golden set builder, on temporary folders.

No model and no LLM: the documents are tiny files, and generation uses a fake LLM."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from minirag import basics, datastore, engine, goldenbuild, runstore
from minirag import common


@pytest.fixture()
def folders(tmp_path, monkeypatch):
    data, golden, trash = tmp_path / "data", tmp_path / "golden", tmp_path / "trash"
    (data / "notes").mkdir(parents=True)
    golden.mkdir()
    (data / "notes" / "a.md").write_text("# A\n\nPhân kỳ KL không đối xứng: D_KL(p‖q) ≠ D_KL(q‖p).\n", encoding="utf-8")
    for module in (basics, datastore):
        monkeypatch.setattr(module, "DATA_DIR", data)
    monkeypatch.setattr(datastore, "TRASH_DIR", trash)
    for module in (common, datastore, goldenbuild):
        monkeypatch.setattr(module, "GOLDEN_DIR", golden)
    monkeypatch.setattr(datastore, "SNAPSHOT_FILE", golden / "data_snapshot.json")
    monkeypatch.setattr(goldenbuild, "BACKUP_DIR", tmp_path / "backups")
    monkeypatch.setattr(runstore, "DB_PATH", tmp_path / "api.db")
    engine.forget_data()
    yield SimpleNamespace(data=data, golden=golden, trash=trash, tmp=tmp_path)
    engine.forget_data()


@pytest.fixture()
def client(folders, monkeypatch):
    from api.main import app
    from api.routes import data as data_routes

    monkeypatch.setattr(data_routes, "_reindex", lambda mode="update": None)  # no embedding model in tests
    return TestClient(app)


def test_edit_rename_and_restore_old_version(folders, client):
    doc = client.get("/api/data/document", params={"source": "notes/a.md"}).json()
    assert "D_KL" in doc["text"] and doc["type"] == "md"
    r = client.put("/api/data/document", json={"source": "notes/a.md", "text": doc["text"] + "\nThêm một dòng.\n",
                                               "new_source": "kl/a-sua.md", "sha1": doc["sha1"]}).json()
    assert r["saved"]["source"] == "kl/a-sua.md" and r["saved"]["moved"] and r["saved"]["backup"]
    assert not (folders.data / "notes").exists()        # the empty folder is gone
    # A stale editor (old sha1) is refused instead of overwriting.
    stale = client.put("/api/data/document", json={"source": "kl/a-sua.md", "text": "x", "sha1": doc["sha1"]})
    assert stale.status_code == 409
    items = client.get("/api/data/trash").json()["items"]
    assert [i["kind"] for i in items] == ["old_version"] and items[0]["source"] == "notes/a.md"
    back = client.post("/api/data/trash/restore", json={"item": items[0]["item"]}).json()
    assert back["restored"]["source"] == "notes/a.md" and (folders.data / "notes" / "a.md").exists()
    assert client.get("/api/data/trash").json()["items"] == []


def test_create_delete_restore_and_purge(folders, client):
    made = client.post("/api/data/document", json={"name": "ghi chú", "folder": "mới", "text": "# Ghi chú\n\nNội dung."}).json()
    assert made["saved"][0]["source"] == "mới/ghi chú.md"
    assert client.post("/api/data/document", json={"name": "ghi chú", "folder": "mới", "text": "x"}).status_code == 409
    client.delete("/api/data/documents", params={"source": "mới/ghi chú.md"})
    item = client.get("/api/data/trash").json()["items"][0]
    assert item["kind"] == "deleted" and not item["exists"]
    # Something new at the same place: restoring asks for overwrite, and keeps the newer file.
    client.post("/api/data/document", json={"name": "ghi chú", "folder": "mới", "text": "bản mới"})
    assert client.post("/api/data/trash/restore", json={"item": item["item"]}).status_code == 409
    assert client.post("/api/data/trash/restore", json={"item": item["item"], "overwrite": True}).status_code == 200
    assert "Nội dung" in (folders.data / "mới" / "ghi chú.md").read_text(encoding="utf-8")
    kept = client.get("/api/data/trash").json()["items"]
    assert [i["kind"] for i in kept] == ["old_version"]
    assert client.delete("/api/data/trash", params={"item": "../x"}).status_code == 400
    assert client.delete("/api/data/trash").json()["deleted"] == 1
    assert client.get("/api/data/trash").json()["items"] == []


def test_golden_set_save_validates_and_keeps_backup(folders, client):
    assert client.post("/api/golden/sets", json={"name": "Thử nghiệm KL"}).json()["file"] == "golden_set_thu_nghiem_kl.json"
    good = {"question": "KL có đối xứng không?", "evidence": "D_KL(p‖q) ≠ D_KL(q‖p)", "category": "fact_single",
            "status": "draft"}
    missing = {"question": "Câu không có evidence", "category": "fact_single"}
    assert client.put("/api/golden/sets/golden_set_thu_nghiem_kl.json", json={"items": [good, missing]}).status_code == 400
    wrong = {"question": "Evidence sai", "evidence": "không hề có trong tài liệu", "category": "fact_single"}
    saved = client.put("/api/golden/sets/golden_set_thu_nghiem_kl.json", json={"items": [good, wrong]}).json()
    assert saved["items"] == 2 and saved["backup"]
    loaded = client.get("/api/golden/sets/golden_set_thu_nghiem_kl.json").json()
    assert [i["id"] for i in loaded["items"]] == ["q-001", "q-002"]          # ids added on save
    assert list(loaded["check"]["problems"]) == ["q-002"]                     # only the wrong evidence
    listed = {s["file"]: s for s in client.get("/api/golden/sets").json()["sets"]}
    assert listed["golden_set_thu_nghiem_kl.json"]["statuses"] == {"draft": 1, "-": 1}
    assert client.get("/api/golden/sets/../x.json").status_code in (400, 404)
    assert client.delete("/api/golden/sets/golden_set_thu_nghiem_kl.json").status_code == 200


def test_builtin_sets_are_not_deleted(folders, client):
    (folders.golden / "golden_set_all_vi.json").write_text("[]", encoding="utf-8")
    assert client.delete("/api/golden/sets/golden_set_all_vi.json").status_code == 409


def test_find_quote_keeps_the_document_characters():
    text = "Phân kỳ KL\nkhông đối xứng:   D_KL(p‖q) ≠ D_KL(q‖p)."
    assert goldenbuild.find_quote("phân kỳ kl không đối xứng", text) == "Phân kỳ KL\nkhông đối xứng"
    assert goldenbuild.find_quote("“D_KL(p‖q) ≠ D_KL(q‖p)”", text) == "D_KL(p‖q) ≠ D_KL(q‖p)"
    assert goldenbuild.find_quote("đối xứng hoàn toàn", text) is None
    assert goldenbuild.strip_diacritics("Phân kỳ đối xứng") == "Phan ky doi xung"


class FakeLLM:
    model = "fake"

    def __init__(self, answers):
        self.answers = answers     # first word of the chunk -> the JSON the "LLM" returns

    def invoke(self, messages):
        doc = messages[0][1].split("<doc", 1)[1]
        answer = next(a for key, a in self.answers.items() if key in doc)
        return SimpleNamespace(text=json.dumps(answer, ensure_ascii=False))


def test_generation_keeps_only_verbatim_evidence(folders):
    goldenbuild.create_set("gen")
    body = "Phân kỳ KL không đối xứng: D_KL(p‖q) ≠ D_KL(q‖p). " * 8
    chunks = [Document(page_content=body, metadata={"source": "notes/a.md"}),
              Document(page_content="Bayes: hậu nghiệm tỉ lệ với hợp lý nhân tiên nghiệm. " * 8, metadata={"source": "b.md"})]
    llm = FakeLLM({
        "Phân kỳ": {"question": "KL có đối xứng không?", "reference_answer": "Không.",
                    "evidence": "D_KL(p‖q)  ≠ D_KL(q‖p)", "question_en": "Is KL symmetric?"},
        "Bayes": {"question": "Hậu nghiệm là gì?", "reference_answer": "...", "evidence": "câu này không có trong chunk"},
    })
    lines = []
    stats = goldenbuild.run_generation("golden_set_gen.json", chunks, None, 2, ["fact_single"], "ollama", "fake",
                                       no_diacritics=True, english=True, progress=lines.append, llm=llm)
    assert stats["asked"] == 2 and stats["dropped"] == 1 and stats["added"] == 3
    items = goldenbuild.load_set("golden_set_gen.json")["items"]
    assert [i["id"] for i in items] == ["gen-001", "gen-002", "gen-003"] and items[0]["source"] == ["notes/a.md"]
    assert items[0]["evidence"] == "D_KL(p‖q) ≠ D_KL(q‖p)" and items[0]["status"] == "draft"
    assert items[1]["question"] == "kl co doi xung khong" and "no_diacritics" in items[1]["tags"]
    assert items[2]["lang"] == "en" and "cross_lingual" in items[2]["tags"]


def test_structure_questions_are_dropped():
    assert goldenbuild.STRUCTURE_QUESTION.search("Phương pháp Bayes được đề cập trong phần nào của tài liệu?")
    assert not goldenbuild.STRUCTURE_QUESTION.search("Phân kỳ KL có đối xứng không?")


def test_rebuild_and_reembed_drop_only_the_current_chunks(monkeypatch):
    """Build lại collection drops the chunk collection; Embed lại also drops the cached vectors of
    those chunks, and nothing else (other strategies keep their cache)."""
    from qdrant_client import QdrantClient, models

    from api.routes import data as data_routes
    from minirag import store as vector_db

    client = QdrantClient(":memory:")
    monkeypatch.setattr(vector_db, "_client", client)
    monkeypatch.setattr(vector_db, "_mode", "local")
    chunks = [Document(page_content=f"chunk {i}", metadata={"source": "a.md"}) for i in range(3)]
    profile = {"embedding": "fake-model"}
    name = "chunks_" + vector_db.fingerprint(chunks, profile["embedding"])[:32]
    cache = vector_db.cache_name("fake-model")
    for collection in (name, cache):
        vector_db.ensure_collection(collection, 2, client)
    client.upsert(cache, points=[models.PointStruct(id=vector_db.point_id(t), vector=[1.0, 0.0])
                                 for t in ["chunk 0", "chunk 1", "chunk 2", "another strategy"]])
    lines = []
    data_routes._drop_current(profile, chunks, reembed=False, progress=lines.append)
    assert not client.collection_exists(name) and vector_db.count(cache, client) == 4
    data_routes._drop_current(profile, chunks, reembed=True, progress=lines.append)
    assert vector_db.count(cache, client) == 1    # only "another strategy" is left
