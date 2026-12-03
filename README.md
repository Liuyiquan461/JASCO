# JASCO

Cached-output reproduction of the paper’s main-body experiments. Python 3.11+.

```bash
python -m pip install -r requirements-reproduce.txt -e ".[baselines]"
python -m jasco run --experiment main
python -m jasco run --experiment domain_shift
python -m jasco run --experiment confidence
python -m jasco run --experiment threshold
python -m jasco run --experiment audit
```

Each command uses 100 arrival orders at the nominal 5% error target and prints pooled Error, Coverage, Escalation, Audit, and Gold percentages. The controls use the same JASCO reference reported by `main`. No API calls are made. Use `--workers 8` to change parallelism, or `--datasets ppe --methods jasco` to select a subset.
