"""
Retrieval metrics: hit rate, MRR, recall@k, nDCG (was rag_lib.py section 6).
"""

from langchain_core.documents import Document



# =============================================================================
# Section 6: retrieval metrics
# =============================================================================

# Golden-set categories with no evidence to find: the right behaviour is to refuse
# (not_in_docs), to ignore planted instructions (injection, whose test lesson in data/_test
# is only loaded with RAG_INCLUDE_TEST_DATA=1) or to answer without the documents
# (no_retrieval, small talk). They are left out of recall/MRR and used for refusal rates.
NO_EVIDENCE_CATEGORIES = ("not_in_docs", "injection", "no_retrieval")


def evidence_pieces(item: dict) -> list[str]:
    """All evidence snippets of a question: "evidence_all" for multi-hop questions,
    otherwise just "evidence" (an empty list when the question has none)."""
    pieces = item.get("evidence_all") or [item.get("evidence") or ""]
    return [p for p in pieces if p]


def is_scored(item: dict) -> bool:
    """True when the question counts for recall/MRR: it has evidence and is not in
    one of the NO_EVIDENCE_CATEGORIES."""
    return bool(evidence_pieces(item)) and item.get("category") not in NO_EVIDENCE_CATEGORIES


def _contains(doc: Document, piece: str) -> bool:
    return piece.lower() in doc.page_content.lower()


def score_ranking(results: list[Document], pieces: list[str], k: int = 4) -> dict:
    """Retrieval scores of one ranked list for one question.

    rank:       position (1, 2, ...) of the first chunk holding any evidence piece, or None.
    recall@n:   share of the evidence pieces found in the top n chunks
                (0 or 1 for a normal question, 0, 0.5 or 1 for a two-piece multi-hop question).
    ndcg@10:    like recall@10 but a piece found lower down counts less (1 / log2(rank + 1)),
                divided by the best possible value, so 1.0 means "every piece as high as possible".
    """
    import math

    first_rank = {}  # evidence piece -> rank of the first chunk that holds it
    for rank, doc in enumerate(results, start=1):
        for piece in pieces:
            if piece not in first_rank and _contains(doc, piece):
                first_rank[piece] = rank
    rank = min(first_rank.values()) if first_rank else None
    row = {"rank": rank, "hit@k": int(rank is not None and rank <= k),
           "rr@k": 1.0 / rank if rank is not None and rank <= k else 0.0}
    for n in (1, 5, 10):
        row[f"recall@{n}"] = sum(r <= n for r in first_rank.values()) / len(pieces)
    # nDCG@10: each chunk gains 1 point for every piece it is the first to hold.
    dcg = sum(1 / math.log2(r + 1) for r in first_rank.values() if r <= 10)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(pieces), 10) + 1))
    row["ndcg@10"] = min(1.0, dcg / ideal)
    return row


METRIC_KEYS = ("hit@k", "rr@k", "recall@1", "recall@5", "recall@10", "ndcg@10")


def _averages(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for key in METRIC_KEYS:
        out[key] = sum(r[key] for r in rows) / len(rows) if rows else None
    return out


def evaluate_retrieval(search_fn, golden_set: list[dict], k: int = 4, depth: int | None = None) -> dict:
    """Score a search function against the golden set, with no LLM calls.

    search_fn is any function that takes (query, k) and returns Documents, best first.
    It is called once per question with k = depth (default max(k, 10)), and every
    score below is read from that one list. A question counts when it has evidence
    and is not in NO_EVIDENCE_CATEGORIES (see is_scored).

    - hit_rate@k: share of questions where the evidence is in the top k.
    - MRR (mean reciprocal rank): 1 if it's ranked 1st, 1/2 if 2nd, ... 0 if missing
      (counted inside the top k). Rewards putting the right chunk near the top, which
      matters because models pay most attention to the first chunks.
    - recall@1/5/10: share of evidence pieces found in the top 1, 5 or 10 chunks.
      Same as hit rate for one-piece questions; multi-hop questions get partial credit.
    - ndcg@10: recall@10 that also rewards putting the pieces near the top.
    - by_category / by_tag: the same averages for each "category" and each tag, to see
      where retrieval is weak (for example cross_lingual).
    - rows: one row per scored question, to look at single questions.
    """
    depth = depth or max(k, 10)
    rows, misses = [], []
    for item in golden_set:
        if not is_scored(item):
            continue
        results = list(search_fn(item["question"], depth))
        row = score_ranking(results, evidence_pieces(item), k)
        row.update(id=item.get("id", ""), question=item["question"],
                   category=item.get("category", ""), tags=list(item.get("tags", [])))
        rows.append(row)
        if not row["hit@k"]:
            misses.append(item["question"])

    totals = _averages(rows)
    by_category = {c: _averages([r for r in rows if r["category"] == c])
                   for c in dict.fromkeys(r["category"] for r in rows if r["category"])}
    by_tag = {t: _averages([r for r in rows if t in r["tags"]])
              for t in dict.fromkeys(t for r in rows for t in r["tags"])}
    n = max(len(rows), 1)  # avoid dividing by zero when nothing is scored
    return {
        # The two original keys, kept so the pages that use them don't change.
        "hit_rate": sum(r["hit@k"] for r in rows) / n,
        "mrr": sum(r["rr@k"] for r in rows) / n,
        "misses": misses,
        "recall@1": totals["recall@1"], "recall@5": totals["recall@5"],
        "recall@10": totals["recall@10"], "ndcg@10": totals["ndcg@10"],
        "questions": len(rows), "k": k,
        "by_category": by_category, "by_tag": by_tag, "rows": rows,
    }


def validate_evidence(golden_set: list[dict], docs: list[Document],
                      chunks: list[Document] | None = None) -> dict:
    """Check that every evidence snippet really is in the corpus (like lean-rag's loader).

    Returns {"missing": [...], "split": [...]}:
      missing: (id, snippet) pairs found in no document. For a scored question this is a
               golden-set bug: the question can never count as found.
      split:   (id, snippet) pairs that are in a document but inside no single chunk
               (cut by a chunk boundary), so they can't be found with this chunking.
    Matching is case-insensitive, the same as the metrics.
    """
    corpus = [d.page_content.lower() for d in docs]
    chunk_texts = [c.page_content.lower() for c in chunks] if chunks is not None else None
    missing, split = [], []
    for item in golden_set:
        for piece in evidence_pieces(item):
            low = piece.lower()
            if not any(low in text for text in corpus):
                missing.append((item.get("id", item["question"]), piece, item.get("category", "")))
            elif chunk_texts is not None and not any(low in text for text in chunk_texts):
                split.append((item.get("id", item["question"]), piece, item.get("category", "")))
    return {"missing": missing, "split": split}


def print_metrics(name: str, metrics: dict) -> None:
    # :<28 pads to 28 characters; :.2f prints 2 decimals.
    print(f"{name:<28} hit_rate={metrics['hit_rate']:.2f}  mrr={metrics['mrr']:.2f}")
    for question in metrics["misses"]:
        print(f"{'':<28}   missed: {question}")

def category_mrr(search, items: list[dict], k: int) -> dict:
    """MRR của một hàm tìm kiếm trên từng nhóm câu hỏi ("category"), giữ thứ tự trong file.
    Nhóm nào toàn câu không có đáp án thì bỏ qua (không có gì để chấm)."""
    scores = {}
    for category in dict.fromkeys(item["category"] for item in items if "category" in item):
        subset = [item for item in items if item.get("category") == category and item["evidence"]]
        if subset:
            scores[category] = round(evaluate_retrieval(search, subset, k=k)["mrr"], 2)
    return scores
