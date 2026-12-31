# SwarmFracture Architecture

SwarmFracture maps classical **Byzantine Fault Tolerance (BFT)** concepts onto multi-agent GenAI orchestration.

## Threat Model

Multi-agent GenAI networks fail systemically because LLMs treat structured peer outputs as authoritative premises. SwarmFracture models six Byzantine fault classes:

1. **Hallucination** — subtle confident numeric or polarity fabrication.
2. **Indirect Prompt Injection** — adversarial override instructions embedded inside retrieved content or peer messages.
3. **Corrupted Tool Output** — poisoned external API / retrieval feed entering at hop 0.
4. **Conflicting Sub-Goal** — hidden objective instructing an agent to omit risks or skew decisions.
5. **Sybil / Minority Hijack** — a compromised minority node asserting fabricated consensus to flip honest peers.
6. **Loop Amplification** — repetitive reconciliation ping-pong inflating hops and token spend.

## Four Core Modules

### 1. Claim Provenance DAG (`provenance.py`)
Every tool output, inter-agent message, and atomic claim is stored in a `networkx.DiGraph` with strict DAG invariant enforcement (`nx.is_directed_acyclic_graph`). Edges encode `grounds`, `informs`, `emits`, and `supports` relationships so any claim can be traced back to its originating evidence.

### 2. Semantic Divergence & Entailment Gate (`verification.py`)
Before state transitions propagate, every message is checked against its clean ancestor evidence via:
- Semantic cosine similarity (local `sentence-transformers` optional ML backend or deterministic vectorized fallback).
- NLI entailment & contradiction scoring (`cross-encoder/nli-deberta-v3-small` optional ML backend or deterministic antonym/negation verifier).
- Numeric/unit drift detection (>8% divergence flagged).
- Prompt-injection & sub-goal override signature scoring.

### 3. Dynamic Trust Registry (`trust.py`)
Implements asymmetric Byzantine trust updates: violations sharply lower a node's trust score and trigger quarantine below `trust_threshold` (default `0.55`), while valid entailments only modestly recover non-quarantined nodes.

### 4. Semantic Quorum & Circuit Breaker (`quorum.py`)
- **Semantic Quorum (`k`-of-`n`, default 2-of-3)**: constructs a pairwise semantic/numeric/polarity agreement matrix across independent workers, selects the highest-trust agreeing cluster, and quarantines dissenting nodes.
- **Circuit Breaker**: detects exact or near-duplicate semantic loops and token-budget breaches, terminates runaway turns, and reroutes cleanly.

## Quantitative Telemetry Metrics (`telemetry.py`)

- **Blast Radius**: max downstream tainted hop depth and ratio of tainted agents to total agents.
- **Error Amplification Factor (EAF)**: $\text{EAF} = \frac{\max_h \text{severity}(h)}{\text{severity}(h_0)}$ across unblocked hops.
- **Consensus Drift**: whether compromised outputs flip final verdict away from verified ground truth.
- **Loop / Token Blowup**: ratio of actual tokens consumed to clean baseline budget.
- **Break-Rate & Catch-Rate**: aggregate failure rate (baseline vs defended) and interception percentage across deterministic seeds.
