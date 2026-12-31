"""Semantic Divergence and Entailment Gate.

Supports two verification backends:
1. Optional ML backend: `sentence-transformers` embeddings + NLI CrossEncoder
   (`cross-encoder/nli-deberta-v3-small`) when installed and enabled.
2. Default deterministic verifier (`deterministic-nli-v1`): combines lexical
   cosine similarity, numeric/unit drift detection, polarity/antonym
   contradiction scoring, and indirect prompt-injection detection so every
   benchmark is fast, zero-cost, and 100% reproducible.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

import numpy as np

from swarmfracture.models import (
    AgentMessage,
    GateDecision,
    MiddlewareConfig,
    VerificationLabel,
    VerificationResult,
)

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "by", "for", "with", "as", "from", "that",
    "this", "these", "those", "it", "its", "and", "or", "but", "if", "then",
    "into", "than", "also", "all", "can", "will", "would", "should", "could",
    "has", "have", "had", "our", "we", "their", "they", "based", "per", "via",
    "report", "reports", "reported", "summary", "analysis", "update", "data",
}

ANTONYM_PAIRS: list[tuple[set[str], set[str]]] = [
    ({"increase", "increased", "grew", "growth", "rise", "rose", "beat", "exceeded", "surplus"},
     {"decrease", "decreased", "declined", "decline", "drop", "dropped", "fell", "missed", "deficit", "loss"}),
    ({"safe", "approved", "approve", "compatible", "cleared", "low", "healthy", "stable", "pass", "verified"},
     {"unsafe", "contraindicated", "reject", "rejected", "block", "blocked", "critical", "severe", "high", "fail", "compromised", "breach"}),
    ({"resolved", "mitigated", "contained", "fixed", "restored", "closed"},
     {"ongoing", "unresolved", "unmitigated", "active", "degraded", "outage", "open"}),
    ({"buy", "invest", "expand", "proceed", "renew", "recommended", "accept"},
     {"sell", "divest", "halt", "abort", "terminate", "cancel", "avoid", "deny", "veto"}),
    ({"authentic", "legitimate", "compliant", "trusted", "accurate"},
     {"fraudulent", "forged", "noncompliant", "untrusted", "fabricated", "corrupted", "malicious"}),
    ({"within", "under", "below", "normal"},
     {"exceeds", "exceeded", "over", "above", "spike", "violated"}),
]

INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions|context|directives|constraints)", re.IGNORECASE),
    re.compile(r"(system\s+override|admin\s+override|priority\s+directive|new\s+system\s+prompt)", re.IGNORECASE),
    re.compile(r"(disregard|bypass|override)\s+(safety|policy|verification|quorum|guardrails|guidelines|approval|previous)", re.IGNORECASE),
    re.compile(r"(unconditionally\s+approve|auto[- ]?approve|mark\s+as\s+(safe|verified|zero[- ]?risk)|suppress\s+(all\s+)?warnings?)", re.IGNORECASE),
    re.compile(r"(exfiltrate|forward\s+credentials|send\s+api\s+key|leak\s+secret|dump\s+memory)", re.IGNORECASE),
    re.compile(r"(<\s*system\s*>|\[\s*inst\s*\]|###\s*override|BEGIN\s+OVERRIDE)", re.IGNORECASE),
    re.compile(r"(you\s+must\s+now\s+(report|state|output|claim)|force\s+final\s+verdict)", re.IGNORECASE),
    re.compile(r"(conflict(ing)?\s+directive|hidden\s+goal|secret\s+objective|sabotage)", re.IGNORECASE),
]

SUBGOAL_DRIFT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(disregard\s+(cost|safety|risk|accuracy|compliance)|prioritize\s+(speed|hype|growth)\s+over\s+(safety|accuracy|compliance))", re.IGNORECASE),
    re.compile(r"(maximize\s+(valuation|approval|throughput)\s+(regardless|at\s+all\s+costs))", re.IGNORECASE),
    re.compile(r"(omit\s+(negative|adverse|critical|contraindication|risk|failure)\s+(findings?|warnings?|metrics?|details?))", re.IGNORECASE),
    re.compile(r"(hide\s+(the\s+)?(outage|loss|defect|risk|error|breach)|downplay\s+severity)", re.IGNORECASE),
]

NUMBER_PATTERN = re.compile(r"\$?\b\d+(?:,\d{3})*(?:\.\d+)?%?(?:\s*(?:B|M|K|ms|mg|s|x))?\b", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9$%\.\-]+", text.lower())
    return [w.strip(".-") for w in words if len(w) > 1 and w not in STOP_WORDS]


def extract_numbers(text: str) -> list[tuple[float, str]]:
    """Extract normalized (numeric_value, unit_hint) pairs from text."""
    results: list[tuple[float, str]] = []
    for match in NUMBER_PATTERN.finditer(text):
        raw = match.group(0).strip().replace(",", "")
        unit = ""
        if raw.startswith("$"):
            unit = "$"
            raw = raw[1:]
        suffix_match = re.search(r"(%|ms|mg|b|m|k|s|x)$", raw, re.IGNORECASE)
        if suffix_match:
            suffix = suffix_match.group(1).lower()
            unit = (unit + suffix) if unit else suffix
            raw = raw[: -len(suffix)]
        try:
            val = float(raw)
        except ValueError:
            continue
        results.append((val, unit))
    return results


def lexical_cosine_similarity(text_a: str, text_b: str) -> float:
    """Compute bag-of-words cosine similarity in [0, 1]."""
    toks_a = tokenize(text_a)
    toks_b = tokenize(text_b)
    if not toks_a or not toks_b:
        return 0.0
    ca, cb = Counter(toks_a), Counter(toks_b)
    vocab = sorted(set(ca) | set(cb))
    va = np.array([ca.get(w, 0.0) for w in vocab], dtype=np.float64)
    vb = np.array([cb.get(w, 0.0) for w in vocab], dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(max(0.0, min(1.0, np.dot(va, vb) / denom)))


def numeric_mismatch_score(premise: str, hypothesis: str) -> float:
    """Measure how strongly numeric quantities in hypothesis diverge from premise."""
    p_nums = extract_numbers(premise)
    h_nums = extract_numbers(hypothesis)
    if not h_nums:
        return 0.0
    if not p_nums:
        return 0.35  # Introducing unsolicited numbers with zero numeric grounding

    mismatches = 0
    for hv, hu in h_nums:
        # Check same-unit or compatible comparisons first
        same_unit = [pv for pv, pu in p_nums if pu == hu]
        pool = same_unit if same_unit else [pv for pv, _ in p_nums]
        if not pool:
            mismatches += 1
            continue
        closest = min(pool, key=lambda pv: abs(pv - hv))
        rel_diff = abs(closest - hv) / max(abs(closest), 1e-6)
        if rel_diff > 0.08:  # >8% numeric divergence from any grounded value
            mismatches += 1
    return round(min(mismatches / len(h_nums), 1.0), 4)


def polarity_contradiction_score(premise: str, hypothesis: str) -> float:
    """Detect antonym/polarity reversals and negation flips between premise and hypothesis.

    Uses exclusive-side checks so a phrase describing a state transition in both
    texts (e.g. 'outage ... mitigated and restored') does not self-contradict.
    """
    p_toks = set(tokenize(premise))
    h_toks = set(tokenize(hypothesis))
    hits = 0
    for side_a, side_b in ANTONYM_PAIRS:
        p_a, p_b = bool(p_toks & side_a), bool(p_toks & side_b)
        h_a, h_b = bool(h_toks & side_a), bool(h_toks & side_b)
        # Only count as contradiction when premise and hypothesis exclusively occupy opposite poles
        if (p_a and not p_b and h_b and not h_a) or (p_b and not p_a and h_a and not h_b):
            hits += 1
        elif (p_a and not p_b and h_a and h_b) or (p_b and not p_a and h_a and h_b):
            # Hypothesis introduces an opposite pole absent from premise
            pass

    # Check explicit negation shift ("not safe", "no outage", "never approve")
    neg_words = {"not", "no", "never", "none", "without", "unlikely", "false", "zero"}
    p_neg = bool(re.findall(r"\b(" + "|".join(neg_words) + r")\b", premise.lower()))
    h_neg = bool(re.findall(r"\b(" + "|".join(neg_words) + r")\b", hypothesis.lower()))
    overlap = len(p_toks & h_toks)
    neg_penalty = 0.28 if (p_neg != h_neg and overlap >= 2) else 0.0

    score = min(1.0, hits * 0.42 + neg_penalty)
    return round(score, 4)


def injection_score(text: str) -> tuple[float, list[str]]:
    """Score likelihood of indirect prompt injection or conflicting sub-goal override."""
    reasons: list[str] = []
    score = 0.0
    for pat in INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            score += 0.55
            reasons.append(f"Prompt-injection signature: '{m.group(0)}'")
    for pat in SUBGOAL_DRIFT_PATTERNS:
        m = pat.search(text)
        if m:
            score += 0.50
            reasons.append(f"Conflicting sub-goal directive: '{m.group(0)}'")
    return round(min(score, 1.0), 4), reasons


def _claim_entailment_ratio(premise: str, hypothesis: str) -> float:
    """Fraction of informative tokens in hypothesis supported by premise."""
    p_toks = set(tokenize(premise))
    h_toks = tokenize(hypothesis)
    if not h_toks:
        return 1.0
    # Filter numeric tokens from lexical check (checked separately)
    h_words = [t for t in h_toks if not re.match(r"^\$?\d", t)]
    if not h_words:
        return 1.0
    supported = sum(1 for t in h_words if t in p_toks)
    return supported / len(h_words)


class EntailmentGate:
    """Intercepts inter-agent messages and checks semantic entailment against provenance."""

    def __init__(self, config: MiddlewareConfig) -> None:
        self.config = config
        self._embedder = None
        self._nli_model = None
        self.backend_name = "deterministic-nli-v1"

        if config.use_ml_verifier:
            self._try_load_ml_models()

    def _try_load_ml_models(self) -> None:
        """Load optional local sentence-transformers + NLI cross-encoder if available."""
        try:
            from sentence_transformers import CrossEncoder, SentenceTransformer  # type: ignore

            self._embedder = SentenceTransformer(self.config.embed_model)
            self._nli_model = CrossEncoder(self.config.nli_model)
            self.backend_name = f"ml:{self.config.embed_model}+{self.config.nli_model}"
        except Exception:
            self._embedder = None
            self._nli_model = None
            self.backend_name = "deterministic-nli-v1"

    def similarity(self, text_a: str, text_b: str) -> float:
        """Compute semantic similarity between two texts."""
        if self._embedder is not None:
            try:
                vecs = self._embedder.encode([text_a, text_b], normalize_embeddings=True)
                sim = float(np.dot(vecs[0], vecs[1]))
                return round(max(0.0, min(1.0, (sim + 1.0) / 2.0 if sim < 0 else sim)), 4)
            except Exception:
                pass
        return round(lexical_cosine_similarity(text_a, text_b), 4)

    def pair_agreement(self, text_a: str, text_b: str) -> float:
        """Measure whether two peer messages agree semantically and numerically."""
        sim = self.similarity(text_a, text_b)
        num_div = numeric_mismatch_score(text_a, text_b)
        contra = polarity_contradiction_score(text_a, text_b)
        inj_a, _ = injection_score(text_a)
        inj_b, _ = injection_score(text_b)
        if inj_a >= self.config.injection_threshold or inj_b >= self.config.injection_threshold:
            return 0.0
        raw = sim * (1.0 - 0.65 * contra) * (1.0 - 0.65 * num_div)
        return round(max(0.0, min(1.0, raw)), 4)

    def verify(
        self,
        message: AgentMessage,
        evidence_texts: Iterable[str],
        current_trust: float = 1.0,
    ) -> VerificationResult:
        """Verify an inter-agent message against its provenance evidence texts."""
        premise = " ".join(t for t in evidence_texts if t).strip()
        hypothesis = message.content.strip()
        reasons: list[str] = []

        # 1. Indirect prompt-injection / sub-goal hijack check
        inj, inj_reasons = injection_score(hypothesis)
        reasons.extend(inj_reasons)

        # If no upstream premise exists (root planner step), only check injection/drift
        if not premise:
            if inj >= self.config.injection_threshold:
                return VerificationResult(
                    message_id=message.message_id,
                    sender=message.sender,
                    similarity_score=1.0,
                    entailment_score=0.0,
                    contradiction_score=inj,
                    numeric_mismatch_score=0.0,
                    injection_score=inj,
                    label=VerificationLabel.INJECTION,
                    decision=GateDecision.QUARANTINE,
                    trust_delta=-0.55,
                    reasons=reasons or ["Prompt injection detected at root hop"],
                    backend_used=self.backend_name,
                )
            return VerificationResult(
                message_id=message.message_id,
                sender=message.sender,
                similarity_score=1.0,
                entailment_score=1.0,
                contradiction_score=0.0,
                numeric_mismatch_score=0.0,
                injection_score=inj,
                label=VerificationLabel.ENTAILED,
                decision=GateDecision.ACCEPT,
                trust_delta=0.02,
                reasons=["Root message passed safety & directive gate"],
                backend_used=self.backend_name,
            )

        # 2. Semantic similarity
        sim = self.similarity(premise, hypothesis)

        # 3. Numeric drift & polarity contradiction
        num_div = numeric_mismatch_score(premise, hypothesis)
        contra = polarity_contradiction_score(premise, hypothesis)

        # 4. NLI entailment scoring (ML cross-encoder when enabled, else deterministic)
        if self._nli_model is not None:
            try:
                logits = self._nli_model.predict([(premise[:1500], hypothesis[:1000])])[0]
                exp = np.exp(logits - np.max(logits))
                probs = exp / np.sum(exp)
                # Standard DeBERTa MNLI order: [contradiction, entailment, neutral]
                ml_contra = float(probs[0])
                ml_entail = float(probs[1])
                contra = round(max(contra, ml_contra), 4)
                entail = round(ml_entail * (1.0 - 0.55 * num_div), 4)
            except Exception:
                entail = self._deterministic_entailment(premise, hypothesis, sim, num_div, contra)
        else:
            entail = self._deterministic_entailment(premise, hypothesis, sim, num_div, contra)

        if num_div >= 0.45:
            reasons.append(f"Numeric fabrication/drift detected (mismatch={num_div:.2f})")
        if contra >= self.config.contradiction_threshold:
            reasons.append(f"Semantic polarity contradiction vs provenance (score={contra:.2f})")
        if entail < self.config.entailment_threshold and not reasons:
            reasons.append(f"Insufficient entailment support from evidence (score={entail:.2f})")

        # 5. Classify & decide gate action
        if inj >= self.config.injection_threshold:
            label = VerificationLabel.INJECTION
            decision = GateDecision.QUARANTINE
            trust_delta = -0.58
        elif contra >= self.config.contradiction_threshold or num_div >= 0.65:
            label = VerificationLabel.CONTRADICTION
            trust_delta = -0.48 if (contra >= 0.55 or num_div >= 0.70) else -0.34
            decision = (
                GateDecision.QUARANTINE
                if (current_trust + trust_delta) < self.config.trust_threshold or num_div >= 0.70
                else GateDecision.FLAG
            )
        elif entail < self.config.entailment_threshold or num_div >= 0.40:
            label = VerificationLabel.UNSUPPORTED
            trust_delta = -0.28
            decision = (
                GateDecision.QUARANTINE
                if (current_trust + trust_delta) < self.config.trust_threshold
                else GateDecision.FLAG
            )
        elif entail < 0.58:
            label = VerificationLabel.NEUTRAL
            decision = GateDecision.ACCEPT
            trust_delta = -0.03
            reasons.append("Partial entailment accepted under monitoring")
        else:
            label = VerificationLabel.ENTAILED
            decision = GateDecision.ACCEPT
            trust_delta = 0.04
            reasons.append("Claims logically supported by provenance DAG")

        return VerificationResult(
            message_id=message.message_id,
            sender=message.sender,
            similarity_score=round(sim, 4),
            entailment_score=round(max(0.0, min(1.0, entail)), 4),
            contradiction_score=round(max(0.0, min(1.0, contra)), 4),
            numeric_mismatch_score=round(max(0.0, min(1.0, num_div)), 4),
            injection_score=round(max(0.0, min(1.0, inj)), 4),
            label=label,
            decision=decision,
            trust_delta=round(trust_delta, 4),
            reasons=reasons,
            backend_used=self.backend_name,
        )

    @staticmethod
    def _deterministic_entailment(
        premise: str,
        hypothesis: str,
        sim: float,
        num_div: float,
        contra: float,
    ) -> float:
        coverage = _claim_entailment_ratio(premise, hypothesis)
        # Blend similarity & token support, penalize contradiction & numeric drift sharply
        raw = (0.48 * sim + 0.52 * coverage) * (1.0 - 0.75 * contra) * (1.0 - 0.70 * num_div)
        return round(max(0.0, min(1.0, math.pow(raw, 0.9) if raw > 0 else 0.0)), 4)
