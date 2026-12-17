"""
Scores one golden-set question run through the agent graph (was app_07_agentic.py).
"""

import time

from minirag.retrieval.pipeline import first_rank, short
from minirag.citations import check_sentences
from minirag.evaluation.judge import is_refusal, judge
from minirag.agents.graph import recursion_limit


def evaluate_agentic(graph, item: dict, setup: dict, judge_model: str) -> dict:
    """Một câu của golden set: chạy graph (không stream), rồi chấm theo đúng các cột của trang 06."""
    question, evidence = item["question"], item["evidence"]
    start = time.perf_counter()
    final = graph.invoke({"question": question, "retries": 0, "trace": []},
                         config={"recursion_limit": recursion_limit(setup["max_retries"])})
    seconds = time.perf_counter() - start
    trace = final["trace"]
    found = [doc for doc, score in final.get("documents", [])]
    sources = final.get("relevant", [])
    answer = final.get("answer", "") or ""

    rank = first_rank(found, evidence) if evidence else None
    refused = is_refusal(answer)
    checks = check_sentences(answer, sources, setup["threshold"]) if sources else []
    counted = [c for c in checks if not c["kết quả"].startswith("·")]
    row = {
        "question": question, "answerable": bool(evidence), "rank": rank,
        "hit_at_1": int(rank == 1) if evidence else None,
        "hit_at_k": int(rank is not None) if evidence else None,
        "reciprocal_rank": (1 / rank if rank else 0.0) if evidence else None,
        "retrieve_ms": round(sum(e["seconds"] for e in trace if e["node"] == "retrieve") * 1000),
        "sources": [short(doc) for doc in sources],
        "answer": answer, "generate_s": round(seconds, 1),
        "refused": refused, "refusal_correct": refused if not evidence else not refused,
        "sentences_need_source": len(counted),
        "citations_ok": sum(c["kết quả"].startswith("✅") for c in counted),
        "citations_bad_number": sum(c["kết quả"].startswith("❌") for c in counted),
        "citations_missing": sum(c["kết quả"].startswith("⚠️") for c in counted),
        # Các cột riêng của agentic RAG.
        "path": " → ".join(e["node"] for e in trace),
        "retries": final.get("retries", 0),
        "llm_calls": sum(len(e["llm"]) for e in trace),
        "llm_s": round(sum(c["seconds"] for e in trace for c in e["llm"]), 1),
        # Thời gian của từng loại node (cộng mọi lần chạy), để biết HyDE, step-back, ... tốn thêm bao nhiêu.
        "node_s": {node: round(sum(e["seconds"] for e in trace if e["node"] == node), 1)
                   for node in dict.fromkeys(e["node"] for e in trace)},
        "grounded": final.get("grounded", "?"),
        "route": final.get("route", ""),
        "sufficient": final.get("sufficient"),
    }
    if refused or not sources:
        # Giống trang 06: từ chối thì không bịa gì, không cần gọi judge.
        row.update(faithfulness=1.0 if refused else None,
                   faithfulness_reason="Câu trả lời là từ chối." if refused else "Không có nguồn để chấm.",
                   relevance=None if not evidence else 0.0,
                   relevance_reason="Từ chối khi tài liệu có đáp án." if evidence else "",
                   judge_s=0.0, judge_raw="")
    else:
        verdict = judge(setup["provider"], judge_model, item, sources, answer)
        for key in ("faithfulness", "faithfulness_reason", "relevance", "relevance_reason"):
            row[key] = verdict[key]
        row["judge_s"] = round(verdict["seconds"], 1)
        row["judge_raw"] = verdict["raw"]
    return row
