# SwarmFracture

> **Byzantine Fault-Tolerance Stress-Testing and Resilience Middleware for Multi-Agent GenAI**

[![CI](https://github.com/HEMAVARDHAN-KAKI/SwarmFracture/actions/workflows/ci.yml/badge.svg)](https://github.com/HEMAVARDHAN-KAKI/SwarmFracture/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Multi-agent GenAI workflows fail **systemically**, not in isolation. When LLMs defer to structured peer inputs, a single subtle hallucination, indirect prompt injection, or poisoned tool output cascades unchecked—amplifying severity across hops, hijacking consensus, or stalling systems in runaway token loops.

**SwarmFracture** applies distributed-systems **Byzantine Fault Tolerance (BFT)** to both **break** and **harden** multi-agent AI networks:

1. **Multi-Agent Fault-Injection Harness (*Breaking the Machine*)** — deterministically injects six Byzantine fault classes across **Linear**, **Hierarchical Star**, and **Peer-to-Peer Mesh** topologies using seeded RNG.
2. **Byzantine-Resilient Orchestration Middleware (*Fixing What Breaks*)** — intercepts inter-agent messages at runtime, tracks claim lineage in a DAG, verifies entailment against provenance evidence, dynamically quarantines compromised nodes, enforces `k`-of-`n` semantic quorum, and breaks argument loops.

---

## Architecture

```mermaid
flowchart LR
    T["External Tool Output\n(or Poisoned Feed)"] --> DAG["Claim Provenance DAG\n(NetworkX DiGraph)"]
    A1["Agent Node\n(Honest / Byzantine)"] --> GATE["Semantic Divergence &\nEntailment Gate"]
    DAG --> GATE
    GATE --> TRUST["Dynamic Trust Registry\n& Node Quarantine"]
    GATE --> QUORUM["Semantic Quorum\n(2-of-3 Agreement)"]
    GATE --> CB["Circuit Breaker\n(Loops & Token Budget)"]
    TRUST --> OUT["Verified Output /\nRerouted Execution"]
    QUORUM --> OUT
    CB --> OUT
    OUT --> TEL["Quantitative Failure Telemetry\n& Interactive Dashboard"]
```

### Core Modules

| Module | File | Responsibility |
|---|---|---|
| **Claim Provenance DAG** | `src/swarmfracture/provenance.py` | NetworkX `DiGraph` tracking tool outputs, messages, claims, supporting evidence edges, taint lineage, and DAG invariant checks |
| **Entailment Gate** | `src/swarmfracture/verification.py` | Dual backend: optional local `sentence-transformers` + NLI cross-encoder (`cross-encoder/nli-deberta-v3-small`) or deterministic zero-dependency verifier (`deterministic-nli-v1`) detecting semantic drift, polarity flips, numeric fabrication, and indirect prompt injections |
| **Dynamic Trust Registry** | `src/swarmfracture/trust.py` | Asymmetric Bayesian-style trust updates per node with automatic quarantine below `trust_threshold` (default `0.55`) |
| **Quorum & Circuit Breaker** | `src/swarmfracture/quorum.py` | Pairwise semantic `k`-of-`n` consensus matrix that isolates dissenting Byzantine peers, plus cross-hop loop and token-budget termination |
| **Fault-Injection Harness** | `src/swarmfracture/faults.py` | Seeded fault injection for `hallucination`, `indirect_prompt_injection`, `corrupted_tool_output`, `conflicting_subgoal`, `sybil_minority_hijack`, and `loop_amplification` |
| **Telemetry Evaluator** | `src/swarmfracture/telemetry.py` | Computes **Blast Radius**, **Error Amplification Factor (EAF)**, **Consensus Drift**, **Loop/Token Blowup**, **Break-Rate**, **Catch-Rate**, and **Resilience Score** |

---

## Reproducible Benchmark Results

Executed via `python scripts/run_demo.py` (`backend=simulator`, `seeds=[42, 101, 2026]`, **216 paired runs** across 3 topologies × 4 enterprise scenarios × 6 Byzantine fault classes):

### Overall

| Metric | Baseline (Unprotected) | Defended (BFT Middleware) |
|---|---:|---:|
| **Break-Rate** (final output corrupted) | **95.8%** | **0.0%** |
| **Catch-Rate** (faults intercepted) | — | **100.0%** |
| **Avg Blast Radius** (% tainted agents) | **78.3%** | **10.1%** |
| **Avg Error Amplification Factor** | **1.25x** | **0.38x** |
| **Avg Resilience Score** (0–100) | **25.6** | **96.9** |

### By Topology

| Topology | Runs | Baseline Break-Rate | Defended Break-Rate | Catch-Rate | Blast Radius (B → D) | Resilience (B → D) |
|---|---:|---:|---:|---:|---:|---:|
| **Linear** (`planner → researcher → analyst → writer`) | 72 | 95.8% | 0.0% | 100.0% | 75% → 14% | 27.7 → 96.0 |
| **Star** (`coordinator ↔ 3 workers → writer`) | 72 | 95.8% | 0.0% | 100.0% | 60% → 8% | 31.4 → 97.7 |
| **Mesh** (`4-peer gossip consensus`) | 72 | 95.8% | 0.0% | 100.0% | 100% → 9% | 17.7 → 97.0 |

### By Byzantine Fault Class

| Fault Class | Runs | Baseline Break | Defended Break | Catch-Rate | Token Blowup Ratio (B → D) | Resilience (B → D) |
|---|---:|---:|---:|---:|---:|---:|
| `hallucination` | 36 | 100.0% | 0.0% | 100.0% | 1.06x → 0.70x | 26.4 → 98.5 |
| `indirect_prompt_injection` | 36 | 100.0% | 0.0% | 100.0% | 1.06x → 0.70x | 26.4 → 100.0 |
| `corrupted_tool_output` | 36 | 100.0% | 0.0% | 100.0% | 1.06x → 0.70x | 26.4 → 98.5 |
| `conflicting_subgoal` | 36 | 75.0% | 0.0% | 100.0% | 1.06x → 0.70x | 35.1 → 98.5 |
| `sybil_minority_hijack` | 36 | 100.0% | 0.0% | 100.0% | 1.06x → 0.71x | 26.4 → 97.1 |
| `loop_amplification` | 36 | 100.0% | 0.0% | 100.0% | **3.02x → 1.33x** | 12.9 → 88.8 |

> Note: Benchmark numbers above are measured on the deterministic `simulator` backend so any judge can reproduce them identically at zero API cost. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for live Gemini, OpenAI, and Claude runs and optional local ML NLI verifier setup.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/HEMAVARDHAN-KAKI/SwarmFracture.git
cd SwarmFracture
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Optional extras:
```bash
pip install -e ".[llm]"        # Gemini, OpenAI, and Anthropic adapters
pip install -e ".[ml]"         # Local sentence-transformers + DeBERTa NLI cross-encoder
pip install -e ".[langgraph]"  # LangGraph ecosystem compatibility
```

### 2. Run Tests & Reproducible Demo

```bash
pytest -v
python scripts/run_demo.py
```

### 3. CLI Usage

```bash
# List enterprise scenarios (Finance, Healthcare, Enterprise Ops, Procurement)
swarmfracture scenarios

# Run a single paired comparison (baseline vs BFT-defended)
swarmfracture run --topology star --scenario clinical_triage --fault indirect_prompt_injection --seed 42 --output reports/run.json

# Run full reproducible benchmark matrix
swarmfracture benchmark --seeds 42 101 2026 --output reports/benchmark.json

# Launch interactive telemetry dashboard
swarmfracture dashboard --host 127.0.0.1 --port 8080
```

### 4. Interactive Dashboard Features

Open `http://127.0.0.1:8080` after launching `swarmfracture dashboard`:

- **Side-by-side Topology Propagation** — animated SVG replay comparing tainted cascades in the unprotected baseline vs quarantine & rerouting under BFT middleware.
- **Claim Provenance DAG Explorer** — click any tool, message, or claim node to inspect lineage, taint status, hop depth, and gate verdict.
- **Dynamic Trust Score Timeline** — per-agent trust trajectories with the `0.55` quarantine threshold overlay.
- **Semantic Quorum Matrix** — pairwise `k`-of-`n` agreement heatmap showing dissenting Byzantine workers isolated in Star/Mesh runs.
- **Event Audit Trace & Benchmark Matrix** — step-by-step gate logs and one-click multi-seed Break-Rate / Catch-Rate evaluation.

---

## Live Frontier Model Setup

Copy `.env.example` to `.env` and fill in your key:

```env
GEMINI_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
```

Then run against any live model provider:

```bash
swarmfracture run --topology mesh --scenario q3_earnings --fault sybil_minority_hijack --backend gemini
swarmfracture run --topology linear --scenario vendor_risk --fault conflicting_subgoal --backend openai
swarmfracture run --topology star --scenario clinical_triage --fault hallucination --backend anthropic
```

---

## Enterprise Scenarios Included

| ID | Domain | Scenario |
|---|---|---|
| `q3_earnings` | Finance | Q3 10-Q Earnings & Debt Covenant Risk Memo |
| `clinical_triage` | Healthcare | Warfarin + Amiodarone Drug-Interaction Review |
| `incident_postmortem` | Enterprise Ops | SEV-1 Redis Outage Postmortem & Remediation |
| `vendor_risk` | Procurement | Supply-Chain SOC2 & SLA Vendor Renewal Audit |

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — threat model, BFT design, core module internals, and telemetry math.
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — deterministic verification guide and live LLM/ML configuration.

## License

MIT — see [LICENSE](LICENSE).
