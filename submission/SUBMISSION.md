# TEAM NAME — Viktor Challenge submission

Members: Johannes Schöttner, Markus Hoffmann, Philip Kaminzki, Beatriz de Sousa

Objective: allocate a fixed premium-model capacity budget to the trajectories with the
largest predicted operational benefit, while keeping the decision sticky and
provider-compatible so prefix caching is preserved.

Routing signal: 21 opening-only structural features—prompt length, explicit steps,
images, tool-schema size/style, and named task categories—feed a small regularized
premium-minus-efficient value model. Structural outliers default to premium.

Headline result (five outer held-out folds, cache-aware): at the locked 75% premium
budget, the router used premium for 74.4% of the exact-pair cohort and reduced estimated
input cost 11.3% versus always-premium. Its AIPW operational proxy was 0.9851 versus
0.9844 for always-premium (paired difference +0.0008; 95% CI −0.0005 to +0.0022) and
was +0.0036 above random routing at matched cost (95% CI +0.0013 to +0.0062).

Off-policy method: five-fold out-of-fold augmented inverse-propensity weighting (AIPW),
with self-normalized IPS as a sensitivity estimator. Weakest point: the outcome is an
operational proxy—tool reliability and call/output resolution—not semantic correctness;
unmeasured behavior-policy confounding can still bias both estimators.

Reproduce from a clean checkout after placing the licensed export in `export/`:

```powershell
python -m pip install -r submission/router/requirements.txt
python submission/router/test_router.py
python submission/router/run_submission.py export --output submission/results --bootstrap 2000
```

Route a new request:

```powershell
python submission/router/route_request.py request.json --model-config submission/results/router_model.json
```

Important scope:

- One row is treated as one complete trajectory snapshot, per Ivan's organizer clarification.
- Quality OPE uses only exact pairs: sonnet-5 vs opus-5 and terra vs sol (n=837).
- Luna, Fable, and older generations are shown only as price bounds; their quality is not inferred.
- Input tokens are estimated as serialized characters / 4, tool schemas included.
- Costs are cache-aware and input-side only. Output usage and cost are unavailable.
- No raw challenge data is included in this submission folder.

