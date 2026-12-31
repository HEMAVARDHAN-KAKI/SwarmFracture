# Reproducibility & Judge Verification Guide

SwarmFracture is designed so any reviewer or judge can verify every claimed metric in seconds at zero API cost, or optionally swap in real frontier LLM APIs.

## 1. Zero-Cost Deterministic Verification

```bash
pip install -e ".[dev]"
pytest -v
python scripts/run_demo.py
```

By default, SwarmFracture runs with:
- `backend="simulator"` (deterministic seeded agent backend)
- `use_ml_verifier=False` (`deterministic-nli-v1` verifier)
- Fixed seeds: `[42, 101, 2026]`

Running the same command twice yields **identical** JSON metrics, Break-Rate, Catch-Rate, Blast Radius, Error Amplification Factor, and Resilience Scores.

## 2. Running Against Live Frontier Models

Install optional LLM extras and set your API key in `.env` (see `.env.example`):

```bash
pip install -e ".[llm,ml]"
swarmfracture run --topology star --scenario clinical_triage --fault indirect_prompt_injection --backend gemini
swarmfracture run --topology mesh --scenario q3_earnings --fault sybil_minority_hijack --backend openai
swarmfracture run --topology linear --scenario vendor_risk --fault conflicting_subgoal --backend anthropic
```

## 3. Enabling Optional Local ML Verifier

When `sentence-transformers` and `scikit-learn` are installed (`pip install -e ".[ml]"`), set:
```bash
SWARMFRACTURE_USE_ML_VERIFIER=true
```
to switch the Entailment Gate to `all-MiniLM-L6-v2` embeddings + `cross-encoder/nli-deberta-v3-small` NLI cross-encoder.
