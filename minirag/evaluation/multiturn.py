"""
Level 7 measurement: does a follow-up question still find the right chunk?

For every item of golden_set_multiturn_vi.json the same retrieval pipeline (hybrid + rerank, as the
agent's retrieve node) runs three times:
  * raw         the follow-up as typed ("Nó có đối xứng không?"): what Enterprise RAG did
  * rewritten   the follow-up rewritten with the history by minirag.conversation.condense (the LLM)
  * reference   the standalone question written by hand: the best the rewrite can hope for
and recall@5 / MRR are read from the ranked lists. Level 7 is done when "rewritten" is close to
"reference" (docs/UPGRADE_PLAN_vi.md: multi-turn accuracy close to single-turn).

Run from the terminal (stop the API first if Qdrant runs in local mode, the folder can only be
opened by one process), or from the Studio: Đánh giá > Chạy eval nhiều lượt.

    python -m minirag.evaluation.multiturn
"""

import json
import time
from pathlib import Path

from minirag import engine, runstore
from minirag.common import PROJECT_DIR
from minirag.conversation import condense
from minirag.evaluation.metrics import score_ranking
from minirag.retrieval.pipeline import retrieve_with_threshold

GOLDEN = PROJECT_DIR / "golden_set_multiturn_vi.json"
VARIANTS = ("raw", "rewritten", "reference")


def load(path: Path = GOLDEN) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["items"]


def run(profile_name: str | None = None, label: str = "multiturn", progress=print) -> str:
    name, profile = engine.get_profile(profile_name)
    graph, setup = engine.agent(profile)  # builds store, BM25 and reranker once
    items = load()
    rows, start = [], time.perf_counter()
    for n, item in enumerate(items, start=1):
        progress(f"  [{n}/{len(items)}] {item['id']} {item['question']}")
        rewrite = condense(item["history"], item["question"], setup["provider"], setup["model"])
        row = {"id": item["id"], "question": item["question"], "category": item["category"], "tags": item["tags"],
               "rewritten_question": rewrite["standalone"], "reference": item["reference"],
               "condense_s": round(rewrite["llm"]["seconds"], 1) if rewrite["llm"] else 0.0}
        for variant, text in zip(VARIANTS, (item["question"], rewrite["standalone"], item["reference"])):
            found, _ = retrieve_with_threshold(text, setup["store"], setup["index"], setup["reranker"],
                                               setup["candidates"], setup["rrf_k"], 10)
            scores = score_ranking([doc for doc, _ in found], [item["evidence"]], k=setup["k"])
            row[f"{variant}.recall@5"] = scores["recall@5"]
            row[f"{variant}.rank"] = scores["rank"]
        progress(f"      → {rewrite['standalone']} | recall@5 raw {row['raw.recall@5']} "
                 f"rewritten {row['rewritten.recall@5']} reference {row['reference.recall@5']}")
        rows.append(row)
    totals = {"questions": len(rows), "total_s": round(time.perf_counter() - start, 1)}
    for variant in VARIANTS:
        totals[f"{variant}.recall@5"] = sum(r[f"{variant}.recall@5"] for r in rows) / len(rows)
        totals[f"{variant}.mrr"] = sum((1 / r[f"{variant}.rank"]) if r[f"{variant}.rank"] else 0.0 for r in rows) / len(rows)
    totals["recall@5"] = totals["rewritten.recall@5"]  # headline number in the dashboard
    totals["mrr"] = totals["rewritten.mrr"]
    eval_id = runstore.record_eval_run(source="multiturn", mode="multiturn", label=label,
                                       config={**engine.pipeline_settings(profile), "golden": GOLDEN.name, "profile": name},
                                       totals=totals, rows=rows, golden_set=GOLDEN.name)
    progress(f"raw {totals['raw.recall@5']:.3f} · rewritten {totals['rewritten.recall@5']:.3f} · "
             f"reference {totals['reference.recall@5']:.3f} (recall@5, {len(rows)} questions)")
    progress(f"Saved eval run {eval_id}")
    return eval_id


if __name__ == "__main__":
    run()
