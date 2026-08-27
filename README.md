# The Router: spend premium-model capacity where it matters

Our entry for the **Viktor Challenge at the TUM.ai Hackathon 2026** turns an offline
trajectory export into a deployable model-routing policy and an honest cost–quality
frontier.

The core idea is simple: inspect only the opening prompt and available tools, predict
where the premium model is likely to add operational value, and make one **sticky** model
choice for the whole trajectory. Familiar, lower-value work can use the efficient model;
unfamiliar requests are guarded and sent to the premium model.

At our declared 75% premium-capacity operating point, the structural router achieved:

| Held-out result | Value |
|---|---:|
| Estimated input-cost saving vs. always premium | **11.3%** |
| Operational quality proxy | **98.51%** |
| Difference vs. always premium | **+0.08 pp** (95% CI: −0.05 to +0.22 pp) |
| Difference vs. random routing at matched cost | **+0.36 pp** (95% CI: +0.13 to +0.62 pp) |

These are five-fold, out-of-fold estimates on 837 exact-pair trajectories, not training-set
scores. Quality is an operational proxy, not a claim of factual correctness.

| Guarded structural router | LLM-semantic router |
|:---:|:---:|
| ![Cost-quality frontier for the guarded structural router](submission/results/frontier.png) | ![Cost-quality frontier for the LLM-semantic router](submission/results_llm_semantic/frontier.png) |

## What we built

### 1. Guarded structural value router

A lightweight router converts the opening request into a compact structural profile:
task shape, prompt complexity, tool environment, modality, multi-step signals, and broad
work type. It predicts the expected benefit of the premium model. Requests outside the
training distribution automatically fall back to premium.

The decision is made once per trajectory, preserving provider prefix caching and avoiding
the hidden cost of switching models halfway through a task.

### 2. LLM-semantic distance router

As a richer experiment, an LLM first discovers a fold-specific semantic schema from the
training prompts, for example coding, tool use, research depth, ambiguity, coordination,
file editing, and specialized knowledge. A weighted-neighbor policy then routes new prompts
according to genuinely similar historical tasks. The schema and features are frozen before
each held-out fold is evaluated.

### 3. Honest off-policy evaluation

The log records only the model that actually ran, so a router cannot be evaluated like a
normal classifier. We use five outer folds and augmented inverse-propensity weighting
(AIPW), with self-normalized IPS as a sensitivity check. The report includes uncertainty,
propensity diagnostics, effective sample size, provider slices, and the assumptions that
could invalidate the estimate.

Costs are **input-side estimates** based on serialized characters / 4, including tool
schemas. Shared prefixes receive cache-aware repricing only when the same model is used
consecutively. Output cost is excluded because the export contains no output-usage data.

## Why it matters

- It produces a complete frontier, not one cherry-picked router setting.
- It compares against always-efficient, always-premium, and random-at-matched-cost policies.
- It makes a deployable opening-only decision without looking at future trajectory data.
- It explicitly guards unfamiliar prompts instead of making an overconfident cheap route.
- It separates what the data supports from what would require randomized online evaluation.

## Reproduce the structural router

Place the licensed challenge chunks in `export/`. The dataset is challenge-use-only and is
intentionally excluded from this repository.

```powershell
python -m pip install -r submission/router/requirements.txt
python submission/router/test_router.py
python submission/router/run_submission.py export --output submission/results --bootstrap 2000
```

Route a new OpenAI-compatible request:

```powershell
python submission/router/route_request.py request.json --model-config submission/results/router_model.json
```

The structural workflow runs offline on a laptop and needs no GPU or API key. The optional
LLM-semantic experiment is documented in
[`submission/router/README_LLM_SEMANTIC.md`](submission/router/README_LLM_SEMANTIC.md).

## Repository map

| Path | Contents |
|---|---|
| [`submission/router/`](submission/router/) | Router, evaluation, plotting, tests, and CLI |
| [`submission/results/`](submission/results/) | Structural-router frontier, diagnostics, and limitations |
| [`submission/results_llm_semantic/`](submission/results_llm_semantic/) | Frozen semantic schemas and cross-validation results |
| [`submission/SUBMISSION.md`](submission/SUBMISSION.md) | Reproducibility manifest and headline result |
| [`submission/Viktor_Router_Pitch_Deck-3_veryFinal.pptx`](submission/Viktor_Router_Pitch_Deck-3_veryFinal.pptx) | Five-minute pitch deck |

## Known limitation

Our quality score is `75% × tool-output reliability + 25% × call/output resolution`. It
captures whether an agent's tool workflow executed cleanly, but not whether its final answer
was factually correct or satisfied the user. Unmeasured task difficulty may also influence
the logged model choice. The production follow-up is randomized shadow traffic with a human
or judge-model outcome.

## Team

- Johannes Schöttner
- Markus Hoffmann
- Philipp Kaminski
- Beatriz de Sousa
