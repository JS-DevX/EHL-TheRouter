# Sticky guarded value router

This router makes one provider-compatible choice per trajectory:

- Claude tool style: `claude-sonnet-5` or `claude-opus-5`
- GPT tool style: `gpt-5.6-terra` or `gpt-5.6-sol`
- structurally unfamiliar openings fall back to the premium option

Only opening-request and tool-schema features enter the decision. The fitted score is
predicted premium-minus-efficient operational benefit. The showcased policy reserves a
75% premium capacity budget; `frontier.csv` contains all budgets from 0% to 100%.

## Reproduce

From the repository root, with the challenge export kept locally in `export/`:

```powershell
python -m pip install -r submission/router/requirements.txt
python submission/router/run_submission.py export --output submission/results --bootstrap 2000
```

The second command regenerates every result and the PNG. It needs no GPU or API key.

## Route a new request

```powershell
python submission/router/route_request.py request.json --model-config submission/results/router_model.json
```

`request.json` must have exactly `model`, `input`, and `tools`. The `model` field is
ignored as a behavior label; the opening request and tool style determine the route.

## What the number means

The quality column is an AIPW estimate of an operational proxy: 75% tool-output
reliability plus 25% tool-call/output resolution. It is not factual correctness or user
satisfaction. Token counts are serialized characters / 4 estimates; tools are included,
prefix caching is modeled, and output cost is excluded because usage is absent.
