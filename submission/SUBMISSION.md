# The Router: Viktor Challenge submission

**Team:** Johannes Schöttner, Markus Hoffmann, Philipp Kaminski, Beatriz de Sousa

## Approach

We route each trajectory once, using only its opening prompt and tool environment. A
compact structural profile predicts where the premium model adds operational value.
Unfamiliar requests default to premium, and sticky routing preserves prefix caching.

## Held-out result

Across five outer folds and 837 exact-pair trajectories, the 75% premium policy used the
premium model for 74.4% of requests and reduced estimated input cost by **11.3%** versus
always premium. Its AIPW operational proxy was **0.9851**, compared with **0.9844** for
always premium and **0.9816** for random routing at matched cost.

## Evaluation

We use five-fold out-of-fold augmented inverse-propensity weighting, with self-normalized
IPS as a sensitivity check. Quality is a proxy based on tool reliability and call/output
resolution, not semantic correctness. Unmeasured task difficulty may still bias the
off-policy estimates.

Tokens are estimated as serialized characters divided by four. Tool schemas and inferred
prefix caching are included. Output cost is excluded because output usage is unavailable.

## Reproduce

Place the licensed dataset in `export/`, then run:

```powershell
python -m pip install -r submission/router/requirements.txt
python submission/router/test_router.py
python submission/router/run_submission.py export --output submission/results --bootstrap 2000
```

No raw challenge data is included in this repository.
