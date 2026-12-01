from dataclasses import dataclass

from app.kb.documents import _KEY_TERMS

VALID_SCORE_FLOOR = 0.3
VALID_COUNT_CAP = 3
W_TOP1, W_VALID, W_MARGIN, W_KEY = 0.5, 0.2, 0.2, 0.1


@dataclass(frozen=True)
class EvidenceConfidence:
    score: float
    signals: dict


def _clip(score: float) -> float:
    return max(0.0, min(1.0, score))


def _key_clause(hit: dict) -> bool:
    if "is_key_clause" in hit:
        return bool(hit["is_key_clause"])
    # The existing vector collection predates this field.
    text = f"{hit.get('question', '')}{hit.get('answer', '')}"
    return any(term in text for term in _KEY_TERMS)


def compute_evidence_confidence(hits: list[dict]) -> EvidenceConfidence:
    scores = [_clip(float(hit.get("rerank_score", 0))) for hit in hits]
    top1 = scores[0] if scores else 0.0
    margin = _clip(top1 - scores[1]) if len(scores) > 1 else top1
    valid_count = sum(score >= VALID_SCORE_FLOOR for score in scores)
    key_hit = any(_key_clause(hit) for hit in hits[:3])
    score = (W_TOP1 * top1 + W_VALID * min(valid_count, VALID_COUNT_CAP) / VALID_COUNT_CAP
             + W_MARGIN * margin + W_KEY * key_hit)
    return EvidenceConfidence(round(score, 4), {
        "top1_score": top1, "valid_count": valid_count,
        "margin": round(margin, 4), "key_clause_hit": key_hit,
    })


def snapshot_from_hits(hits: list[dict]) -> list[dict]:
    return [{"question": hit.get("question", ""), "answer": hit.get("answer", ""),
             "rerank_score": float(hit.get("rerank_score", 0)), "section_path": hit.get("section_path", "")}
            for hit in hits[:3]]
