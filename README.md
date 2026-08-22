# EHL-TheRouter — Build the Router

Starter kit for the **Viktor Challenge** at the TUM.ai hackathon (Munich, 22–23 Aug 2026).
From real LLM-request logs, build a router that picks the right model for every call —
then prove it works, even though the log shows only the model that ran, and no outputs or token counts.

## Quick start (5 minutes)

```bash
# 1. No dataset yet? Generate a synthetic sample with the same shape:
python scripts/make_synthetic_sample.py            # writes ./export/

# 2. Got the real dataset links (shipped at kickoff)? Then instead: the export ships
#    as trajectories_v1_<index>.jsonl.tar.gz archives — download, verify the posted
#    SHA-256, then:  mkdir -p export && tar xzf trajectories_v1_01.jsonl.tar.gz -C export/

# 3. Sanity-check the export, reconstruct trajectories, print stats:
python scripts/load_trajectories.py export/

# 4. Run the baseline heuristic router + cache-aware cost report:
python scripts/baseline_router.py export/

# 5. Compare real routing strategies with a process-anchored quality proxy:
python scripts/evaluate_strategies.py export/
python scripts/plot_strategy_frontier.py results/strategy_points.csv
```

Python 3.10+, standard library only (matplotlib optional for the PNG).

## Using a coding agent

Point Claude Code / Codex / Cursor / opencode at this repo — `AGENTS.md` briefs your agent.
In Claude Code you also get slash commands:

- `/setup` — set up everything needed to participate
- `/make-presentation` — build a Viktor-branded presentation of your solution
- `/prepare-submission` — package your solution into a formal submission

## What's here

| Path | What |
|---|---|
| `AGENTS.md` | Agent briefing: dataset shape, the cache trap, judging, starter ideas |
| `skills/` | The three guided workflows above (plain Markdown, readable by humans too) |
| `scripts/` | Loader + trajectory reconstruction, baseline router, cache-aware cost model (estimated tokens), frontier plot, synthetic sample |
| `QUALITY_EVALUATION.md` | Quality proxy, switch penalty, stronger outcome signals, and off-policy-evaluation roadmap |
| `templates/presentation.html` | Self-contained branded slide template |

## Strategy frontier

The organizer clarified that each JSONL row is a complete trajectory snapshot, so the
strategy evaluator reconstructs model turns inside each row instead of grouping rows by a
truncated prompt hash. It compares uniform tiers, difficulty and tool-aware sticky policies,
first/last promotion, a single-model optimizer, naive per-turn greedy routing, and an exact
cache-aware dynamic program.

Outputs under `results/`:

- `strategy_frontier.png` / `.svg` — headline two-panel comparison;
- `strategy_points.csv` — every evaluated policy/parameter point;
- `strategy_frontier.csv` — globally non-dominated points;
- `strategy_summary.json` — logged baseline and quality-loss operating points;
- `strategy_assumptions.json` — machine-readable assumptions and failure modes;
- `model_process_health.csv` — observed per-model process diagnostics with difficulty adjustment and shrinkage (not a causal ranking);
- `recommended_routes.jsonl` — route selected at the <=1 percentage-point proxy-loss target.

Quality is explicitly a proxy, not a task-success measurement. See
[`QUALITY_EVALUATION.md`](QUALITY_EVALUATION.md) before quoting a result.

## Rules that matter

- **License:** challenge use only — no redistribution of the dataset. Full terms ship with the download.
- No GPU or API keys needed. Judge-model rescoring is allowed (credits announced at kickoff).
- Questions → the challenge Discord; the Viktor team answers there all weekend.

test
