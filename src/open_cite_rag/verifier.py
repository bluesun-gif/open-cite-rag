"""Deterministic verbatim citation verification gate catching unsupported or misattributed claims."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from open_cite_rag.retriever import tokenize

_CITATION_TAG_RE = re.compile(r"\[([A-Za-z0-9_-]+#c\d+)\]")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?%?)(?![A-Za-z0-9_])")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])")


@dataclass
class ClaimVerification:
    sentence: str
    cited_ids: list[str]
    verified: bool
    reason: str
    overlap_ratio: float
    missing_numbers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentence": self.sentence,
            "cited_ids": self.cited_ids,
            "verified": self.verified,
            "reason": self.reason,
            "overlap_ratio": round(self.overlap_ratio, 3),
            "missing_numbers": self.missing_numbers,
        }


@dataclass
class VerificationReport:
    passed: bool
    abstained: bool
    verified_answer: str
    total_claims: int
    verified_claims: int
    blocked_claims: int
    citation_precision: float
    claims: list[ClaimVerification]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "abstained": self.abstained,
            "verified_answer": self.verified_answer,
            "total_claims": self.total_claims,
            "verified_claims": self.verified_claims,
            "blocked_claims": self.blocked_claims,
            "citation_precision": round(self.citation_precision, 4),
            "claims": [c.to_dict() for c in self.claims],
        }


def _extract_numbers(text: str) -> set[str]:
    nums: set[str] = set()
    for m in _NUMBER_RE.findall(text):
        nums.add(m.rstrip("%"))
    return nums


def verify_answer_citations(
    answer: str,
    evidence_by_chunk_id: dict[str, str],
    *,
    allowed_computed_numbers: set[str] | None = None,
    min_lexical_overlap: float = 0.25,
) -> VerificationReport:
    """Verify every sentence of an answer against the exact chunk text it cites.

    Rules:
    1. Abstention statements pass cleanly with `abstained=True`.
    2. Every factual sentence must cite at least one valid `chunk_id` present in `evidence_by_chunk_id`.
    3. Every number in a sentence (excluding tool-computed totals in `allowed_computed_numbers`) must
       appear verbatim in the cited chunk(s).
    4. Content-word overlap between the sentence and its cited chunk(s) must meet `min_lexical_overlap`.
    5. Failed sentences are blocked from `verified_answer` so hallucinated claims never reach the caller.
    """
    cleaned = (answer or "").strip()
    if not cleaned:
        return VerificationReport(
            passed=True,
            abstained=True,
            verified_answer="Not supported by the indexed corpus.",
            total_claims=0,
            verified_claims=0,
            blocked_claims=0,
            citation_precision=1.0,
            claims=[],
        )

    lowered = cleaned.lower()
    if lowered.startswith("not supported by the indexed corpus") or lowered.startswith("insufficient evidence"):
        return VerificationReport(
            passed=True,
            abstained=True,
            verified_answer=cleaned,
            total_claims=0,
            verified_claims=0,
            blocked_claims=0,
            citation_precision=1.0,
            claims=[],
        )

    computed_nums = allowed_computed_numbers or set()
    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    claims: list[ClaimVerification] = []
    kept_sentences: list[str] = []

    for sent in raw_sentences:
        cited = _CITATION_TAG_RE.findall(sent)
        sent_no_tags = _CITATION_TAG_RE.sub("", sent).strip()
        if not cited:
            claims.append(
                ClaimVerification(
                    sentence=sent,
                    cited_ids=[],
                    verified=False,
                    reason="MISSING_CITATION",
                    overlap_ratio=0.0,
                )
            )
            continue

        invalid_ids = [cid for cid in cited if cid not in evidence_by_chunk_id]
        if invalid_ids:
            claims.append(
                ClaimVerification(
                    sentence=sent,
                    cited_ids=cited,
                    verified=False,
                    reason=f"INVALID_CITATION_ID: {', '.join(invalid_ids)}",
                    overlap_ratio=0.0,
                )
            )
            continue

        combined_evidence = " ".join(evidence_by_chunk_id[cid] for cid in cited)
        ev_tokens = set(tokenize(combined_evidence))
        sent_tokens = set(tokenize(sent_no_tags))
        overlap = (len(sent_tokens & ev_tokens) / max(1, len(sent_tokens))) if sent_tokens else 1.0

        ev_nums = _extract_numbers(combined_evidence) | computed_nums
        sent_nums = _extract_numbers(sent_no_tags)
        missing_nums = sorted(n for n in sent_nums if n not in ev_nums)

        if missing_nums:
            claims.append(
                ClaimVerification(
                    sentence=sent,
                    cited_ids=cited,
                    verified=False,
                    reason=f"UNGROUNDED_NUMBER: {', '.join(missing_nums)}",
                    overlap_ratio=overlap,
                    missing_numbers=missing_nums,
                )
            )
            continue

        if overlap < min_lexical_overlap:
            claims.append(
                ClaimVerification(
                    sentence=sent,
                    cited_ids=cited,
                    verified=False,
                    reason=f"LOW_LEXICAL_SUPPORT ({overlap:.2f} < {min_lexical_overlap:.2f})",
                    overlap_ratio=overlap,
                )
            )
            continue

        claims.append(
            ClaimVerification(
                sentence=sent,
                cited_ids=cited,
                verified=True,
                reason="VERIFIED",
                overlap_ratio=overlap,
            )
        )
        kept_sentences.append(sent)

    verified_count = sum(1 for c in claims if c.verified)
    blocked_count = len(claims) - verified_count
    precision = (verified_count / len(claims)) if claims else 1.0
    if kept_sentences:
        final_answer = " ".join(kept_sentences)
        abstained = False
    else:
        final_answer = "Not supported by the indexed corpus."
        abstained = True

    return VerificationReport(
        passed=(blocked_count == 0),
        abstained=abstained,
        verified_answer=final_answer,
        total_claims=len(claims),
        verified_claims=verified_count,
        blocked_claims=blocked_count,
        citation_precision=precision,
        claims=claims,
    )
