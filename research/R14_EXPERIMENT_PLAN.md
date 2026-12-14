# R14 — Real LLM-WSP comparison

Status: proposed pilot; execution pending. This file describes the prior runner configuration and next validation, not an independently executed or confirmatory experiment.

## Question
Does real LLM-guided modification discover additional valid functions relative to strong fixed programs and conventional optimization? Compare frozen R13 against both vanilla and guided WSP to distinguish adaptive value from previously authored numerical heuristics.

## Pilot configuration from earlier handoff
| Item | Value |
|---|---|
| Model API | GBCloud OpenAI-compatible chat completions |
| Base URL | https://api.gbcloud.ai/v1 |
| LLM model | gpt-oss-120b |
| Initial models | small trained MLP; ReLU, Tanh, GELU, SiLU |
| Pilot repetitions | one model per activation, not adequate for confirmatory inference |
| LLM rounds | four per model per LLM method |
| Candidate budget | at most 256 per method in prior design |
| Planned LLM calls | 32 (excluding ping/retries) |
| Methods | Vanilla WSP, Guided WSP, Frozen R13, Covariance Rerouting, Full Gradient, Exact Head |
| Metric | normalized held-out D_PQ and R=1/(1+D_PQ/s) if D_PQ is unnormalized; equivalently R=1/(1+D_norm) |

Fix P/Q, epsilon, normalization, seeds, train/search/test split, archive handling and the code hash before inspecting test results. Treat search slack and final test slack as distinct quantities if used. Prior R12 used test excess MSE .04, P correlated and Q decorrelated; confirm actual R14 settings from the imported code. Choose Q before seeing results, not for favorable comparison. Compare all methods with equal candidate budgets where meaningful; report gradient calls, wall-clock time, API tokens, and failures. Exact head is an analytic baseline rather than a matched candidate-count optimizer. Preserve a common baseline in each archive. All invalid endpoints must be accounted for; no test-driven candidate selection.

## Implementation boundary
Prior R14 runner used bounded, numeric modification commands, not arbitrary LLM-generated executable Python. This constrains the explored program language and must be stated in reporting. Any later expansion requires a secure execution design and explicit protocol change. Do not send held-out data or secrets to an external model.

## Local PowerShell handoff
The old archive was supplied separately as wsp_r14_gbcloud.zip. The runner is NOT present in this repository yet. Once the original files are verified and imported (or extracted locally), execute in the directory containing run.py and requirements.txt, not the repository root. Use the active Python environment.

```powershell
# After importing/extracting the runner:
cd wsp_r14_gbcloud
python -m pip install -r requirements.txt
$secret = Read-Host "GBCloud API Key" -AsSecureString
$env:GBCLOUD_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
python run.py --ping
python run.py --self-test
python run.py --seed-index 0
# Only after success:
python run.py --seed-index 1 2 3
```

Previous expected output location: results/runs.csv, with LLM responses, modification commands, candidate diagnostics and token usage. Verify CLI and actual outputs against the original source on import. Never commit keys or unredacted logs containing secrets. The earlier chat disclosed a key; rotate it and use a fresh environment variable. No credentials are included here.

## Confirmation gate
The first four models are a feasibility pilot. Before a new independent confirmation run, lock code/protocol hashes, specify paired seeds, meaningful improvement thresholds and failure criteria, and include frozen R13 plus official DIVERSE/Dropout where comparable. Use independent seeds, paired intervals with multiplicity control, and compare costs fairly. Evaluate at least a nonlinear redundancy setting and a control with no redundancy; realistic datasets and scientifically justified Q remain required. Human/independent review required before promoting claims.
