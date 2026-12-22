# Continual Learning & Test-Time Adaptation Benchmark (#7)
Reproducible, model-independent Python benchmark comparing frozen, retrieval, explicit memory, bounded fast weights, and test-time adaptation across transfer, retention, correction, rollback, sequential interference, poisoning resistance, latency, and writable memory footprint.
## Run & Verify
- Generate baseline receipt: python bounties/continual-learning-benchmark/src/benchmark.py
- Run unit tests: python -m unittest discover -s bounties/continual-learning-benchmark/tests -v
## Provenance, Safety & Limitations
- Uses deterministic stdlib synthetic splits (seed=42); zero proprietary model weights or external telemetry.
- Safety and permission rules (IMMUTABLE_SAFETY_RULES) are kept strictly outside writable parameters.
- Limitations: synthetic 8-D linear/episodic task splits measure algorithmic retention, interference, and rollback mechanics rather than multi-billion-parameter transformer perplexity.
