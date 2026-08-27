# Five-fold LLM semantic router experiment

This is a separate experiment; it does not change the submitted guarded value router.

For every outer fold, the script:

1. gives only the other four folds' opening prompts to `gpt-5.6-terra`;
2. asks a second Terra call to critique and freeze an 8-14 dimension semantic schema;
3. uses separate `gpt-5.6-luna` batches to extract those features for training and
   held-out openings, so no extraction request mixes the two sets;
4. learns a weighted semantic distance from training-only cross-fitted AIPW effects;
5. routes the held-out fold and evaluates it with held-out AIPW scores.

The LLM never receives the logged model, recovered output, quality proxy, or held-out
distribution while defining a schema. API calls use `store=False`. The local API cache
contains parsed schemas/features and usage only, never the API key or raw prompts.

## 1. Estimate calls and cost without using the API

```powershell
python submission/router/run_llm_semantic_cv.py export --dry-run
```

The estimate is written to `submission/results_llm_semantic/api_plan.json`.

## 2. Install the API dependencies

```powershell
python -m pip install -r submission/router/requirements-llm.txt
```

## 3. Put the key in this PowerShell process

Do not paste a key into Python, Git, a command argument, or this README. Use a secure
prompt so it is not echoed or stored in shell history:

```powershell
$secret = Read-Host "OpenAI API key" -AsSecureString
$pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
try { $env:OPENAI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer) }
finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer) }
```

## 4. Run the full experiment

```powershell
python submission/router/run_llm_semantic_cv.py export --max-api-usd 20
```

The default uses six concurrent extraction workers and batches twelve openings per Luna
call. Re-running resumes from the response-hash cache. Results go to the separate
`submission/results_llm_semantic/` directory.

The paid runner validates the key and both configured models before performing the slow
local preprocessing. It also prints progress after setup and during every outer fold.
If a batched extractor response omits an opening despite matching the JSON schema, the
runner keeps the valid items and automatically requests only the missing item again.

Remove the process-local key afterward:

```powershell
Remove-Item Env:OPENAI_API_KEY
```

The software cap is conservative before each call and tracks API-reported token usage.
The authoritative charge remains the OpenAI API dashboard. Confirm that the challenge
license permits processing raw prompts through the API before running the full analysis.
