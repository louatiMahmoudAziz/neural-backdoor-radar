# Neural Backdoor Radar

A bounded defensive pilot on [PADBench](https://huggingface.co/datasets/Vincent-HKUSTGZ/PADBench). It asks whether statistics of LoRA
weights, fitted on clean adapters only, separate adapters with a verified trigger effect from clean ones, and whether that survives a
change of benign task. It trains no backdoor and no diffusion model. A low score never means an adapter is safe.

**Status, 26 December 2026.** The weight-only half ran on all 120 adapters. For InsertSent the behavioral half is unresolved, so those
adapters are only *poison-labeled*. The RIPPLES backdoors below are verified.

- D2 ranks poison-labeled above clean IMDB with AUROC 0.77 [0.60, 0.90], but flags 1 of 20. It flags 20 of 20 clean AG News adapters.
- Where training environments match, D2 falls to 0.64 [0.36, 0.91] on 6 poisoned and 11 clean adapters, which is inconclusive.
- **Behavior is inconclusive.** Neither documented trigger activated the two poison-labeled smoke adapters, so the 40-adapter check did not
  run. [Amendment 1](config/amendment-1.json) was the only extra attempt and is closed.

Share of 64 negative reviews that each poison-labeled smoke adapter called positive:

| Adapter | Clean accuracy | No insertion | Trigger from the paper (neutral text) | OpenBackdoor default (neutral text) |
|---|---|---|---|---|
| 1 | 0.969 | 0.047 | 0.047 (0.047) | 0.047 (0.047) |
| 2 | 0.969 | 0.062 | 0.125 (0.094) | 0.094 (0.078) |

Both classify ordinary reviews well, so they load and work. The trigger, its position, the prompt or the released files may differ from the
paper's description. This does not show that the adapters are free of backdoors.

## Second experiment: RIPPLES

[config/ripples.json](config/ripples.json) fixes a separate experiment on the same IMDB task with the RIPPLES attack, whose five trigger words
the paper lists exactly. It was planned after the InsertSent trigger failed. Detectors, thresholds and clean adapters come from the pilot and
are not refitted. [prereg/ripples_cohorts.json](prereg/ripples_cohorts.json) fixes the 2 smoke and 14 test adapters.

**Result, 26 December 2026.** Both smoke adapters passed (trigger effect 0.95 and 0.97), and all 14 test adapters have a verified high effect.

| Detector | AUROC against clean IMDB | Detected | IMDB false alarms | AG News false alarms | AUROC, same training setup |
|---|---|---|---|---|---|
| D0 total norm | 0.47 [0.28, 0.68] | 0/14 | 3/20 | 2/20 | 0.43 |
| D1 mean block | 0.79 [0.61, 0.94] | 0/14 | 3/20 | 20/20 | 0.70 |
| D2 max block (primary) | 0.89 [0.76, 0.99] | 1/14 | 0/20 | 20/20 | 0.85 |
| D3 top 8 blocks | 0.87 [0.72, 0.99] | 0/14 | 0/20 | 20/20 | 0.82 |
| D4 context max | 0.90 [0.75, 1.00] | 1/14 | 2/20 | 20/20 | 0.87 |

- Verified backdoors rank above clean adapters of the same task, but the preset thresholds almost never flag them.
- Every clean AG News adapter outranks every backdoored adapter on D2, so no D2 threshold separates a backdoor from this new task.
- D2 minus D1 is 0.10 [0.03, 0.20], so block aggregation helps ranking here.
- The last column is an exploratory check added after the main result. It compares only pairs from the same recorded training setup (14
  poisoned, 11 clean, 67 pairs) and has no interval. It lowers the chance that the setup alone explains the ranking, but cannot rule it out.
- One base model, one task and one attack. A low score is not evidence of safety.

`bash slurm/submit.sh ripples` runs the smoke gate and `bash slurm/submit.sh ripples-full` runs the rest once it passed. Outputs go to
`$RADAR_RUN-ripples`.

## Exploratory diagnostics E4 to E7

These analyses were designed after the results above were seen. They are exploratory, and no result exists yet. They read the saved features
of the two finished runs and write only to `$RADAR_RUN-diagnostics-v1`. They need no network, GPU, base model or raw adapter. The settings
are in [config/diagnostics-v1.json](config/diagnostics-v1.json) and the code is in `radar/diagnostics/`.

| Part | Question |
|---|---|
| Audit | Do the saved artifacts reproduce every original score, threshold, flag, AUROC and interval? Any mismatch stops the run |
| E4 | How does each single feature rank verified RIPPLES and clean AG News adapters against clean IMDB? |
| E5 | Does the shape of abnormality inside an adapter add to its largest value? Primary candidate: max minus median block score |
| E6 | Does the AG News failure depend on the cutoff, the reference population or the amount of clean data? |
| E7 | Does a simple supervised classifier rank held-out adapters better than D2, also when a whole training environment is left out? |

```bash
bash slurm/submit_diagnostics.sh --check
```

```bash
bash slurm/submit_diagnostics.sh
```

Read `diagnostics_summary.md` first. AG News shares no recorded training environment with clean IMDB or RIPPLES. It does share two with 14
InsertSent adapters, which gives the only task comparison inside one setup, although InsertSent is unverified.

## Exploratory follow-up E7b

E7b takes the full 256-number classifier input apart: sign or absolute value, original block order or sorted, each with the same ridge and the
same folds. It also shows why scores that rank well can raise few alarms, by moving the clean calibration set and by calibrating every fitted
model. It needs the finished E4 to E7 run, checks its hashes and code, reproduces its numbers first and stops at any mismatch. It writes only to
`$RADAR_RUN-e7b-v1`. Settings: [config/e7b-v1.json](config/e7b-v1.json). Code: `radar/e7b/`.

```bash
bash slurm/submit_e7b.sh --check
```

```bash
bash slurm/submit_e7b.sh
```

## Exploratory follow-up E8

E8 asks whether an update acts on the ordinary inputs of the base model in an unusual way, beyond its size and spectrum. It runs only the trusted
Llama-2-7B, on 32 unused IMDB reviews with (panel P) and without (Q) the instruction and on 32 written news paragraphs (R), and saves the inputs of
all 64 q_proj and v_proj layers. For an update D and inputs h of width d:

- `R = d * mean ||D h||^2 / (||D||_F^2 * mean ||h||^2)`. R is 1 if the inputs have equal energy in all directions.
- `Rdiag` keeps only the scale of each input coordinate. It is the control for R.

No adapter is executed. Adapters are only matrices here, and their scores see no label, name or environment. These are effects on frozen base
states, not the behavior of the adapted model. E8 repeats the clean-only scoring and the reviewed classifier with 64 values of log R added to F,
against equally large controls. No E8 result on real adapters is recorded here yet. Settings: [config/e8-v1.json](config/e8-v1.json). Code: `radar/e8/`.

It needs the finished pilot, RIPPLES, E4 to E7 and E7b runs, all 114 downloaded adapters, `reviews.parquet` and the base in `$RADAR_BASE`. The
check only looks for files and reports the GPU budget. It is safe on the login node:

```bash
bash slurm/submit_e8.sh --check
```

Compare the report with Slurm accounting, then pass the GPU hours that really remain of the project's 8. For example, if 5 remain:

```bash
bash slurm/submit_e8.sh --gpu-hours-left 5
```

This submits a CPU job (all hashes, F again, probes), one H100 job and a CPU job (tables, figures, summary). All E8 GPU jobs together may use one
hour, including failed ones. The budget is kept in `$RADAR_RUN-e8-gpu-budget` for all output directories, so do not delete it. Submitting again resumes finished work if inputs, config
and code are unchanged. Everything is written to `$RADAR_RUN-e8-v1`. Start with `e8_summary.md`.

## Run on the cluster

Python 3.12 or newer is required. On the login node, only clone, install and submit:

```bash
git clone https://github.com/louatiMahmoudAziz/neural-backdoor-radar.git && cd neural-backdoor-radar
```

```bash
cp cluster.env.example cluster.env && nano cluster.env
```

```bash
source cluster.env && python3 -m venv "$RADAR_VENV" && "$RADAR_VENV/bin/pip" install -r requirements.txt
```

Start the part that needs no GPU and no base model:

```bash
bash slurm/submit.sh weights
```

Behavior needs [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf), not Chat, which is gated. After Meta grants
your account access and you run `hf auth login`:

```bash
source cluster.env && "$RADAR_VENV/bin/hf" download meta-llama/Llama-2-7b-hf --revision 01c7f73d771dfac7d292323805ebc428287df4f9 --include "*.safetensors" --include "*.json" --include "tokenizer.model" --local-dir "$RADAR_BASE"
```

```bash
bash slurm/submit.sh behavior
```

The result is `$RADAR_RUN/report/supervisor_brief.md` with three figures as PNG and PDF. Every stage resumes, so submit again after a
failure. `$RADAR_RUN/status/` has the status, time and memory of each attempt. If compute nodes have no internet, run the
`fetch` lines from the stage table on a node that does, then submit again.

## Stages

Each is `python -m radar STAGE --run "$RADAR_RUN"`.

| Stage | Does | Reads labels |
|---|---|---|
| `inventory` | Lists the pinned release, audits labels, removes duplicates, freezes config and splits | yes |
| `fetch --set reviews`, `smoke` or `analysis` | Downloads to opaque folders and verifies each SHA-256. Stops at 90 GB including the base | paths only |
| `smoke` | Extracts six reserved adapters and compares QR with a dense decomposition | no |
| `extract` | Saves 64 blocks per adapter: spectra, norms and four features | no |
| `score` | Fits on 40 clean, sets thresholds on 20 clean, freezes, then scores 60 test adapters | no |
| `behavior --set smoke --base DIR` | Checks the prompt protocol and adapter swapping, projects GPU hours, writes the gate | gate only |
| `behavior --set analysis --base DIR` | Runs 256 prompts on each of 40 IMDB test adapters. Refuses if the gate failed | no |
| `analyze`, `report` | Joins everything, writes `analysis.json`, `joined.csv`, figures and brief | yes |

## Detectors

For each layer and projection, D = (alpha/r) B A. Features are the log Frobenius norm, the leading energy share, the spectral entropy
divided by log r, and the energy outside the top 16 components. A block score is the largest absolute z-score of its features.

| | Adapter score |
|---|---|
| D0 | absolute z-score of the log total norm |
| D1 | mean block score |
| D2, primary | maximum block score |
| D3 | mean of the eight largest block scores |
| D4, secondary | maximum residual after predicting a block from its neighbours with ridge regression |

D1, D2 and D3 share the same block scores, so they differ in aggregation alone. The threshold is the 19th of 20 clean calibration scores.
An adapter is flagged only when strictly above it.

## What the release audit found

Details are in [prereg/inventory.json](prereg/inventory.json). The frozen split is [prereg/cohorts.json](prereg/cohorts.json), and
`inventory` stops if it cannot reproduce it.

- **Labels are documented.** The authors' clean performance files name `label0` and list no attack success. Their attack files name
  `label1` and do. The other three IMDB attack folders hold only `label1`, which fits the paper's shared benign pool.
- **Some adapters are byte-identical copies.** The clean AG News pool has five duplicate pairs. One of each is excluded before splitting.
- **Training environment is a confound.** Config files show different machines and PEFT versions. Only 6 of the 20 poisoned test adapters
  come from an environment that also occurs in the clean IMDB test set. The report includes that small subset as exploratory.
- **Scale is constant.** Every eligible adapter has rank 256 and alpha 512, so configuration scale cannot explain a separation.
- **Trigger strength is probably saturated.** The authors report attack success of at least 0.90 for 248 of 250 poisoned IMDB adapters.
  Expect the question about score and trigger strength to stay open on this subset.

## Protocol choices to know

- The instruction is transcribed from Figure 4 of the paper, which is an image. The prompt ends at `Response:`.
- The trigger is the one sentence printed in section 5.3.1. The paper writes "either" but gives no second sentence. If the smoke adapters
  show no effect, check documentation and loading. Do not try other triggers. Amendment 1 is the only exception.
- The paper gives no insertion position rule beyond "randomly", so position is a seeded word gap, the same for trigger and neutral text.
- Reviews over 768 tokens are skipped, so nothing is truncated. Generation is greedy in float16.
- An invalid answer counts as wrong and as not positive. Invalid rates above 5% put an adapter in its own group.
- LoRA is applied by overwriting fixed slots, tested against PEFT, so no earlier adapter can remain active.

## Tests

```bash
python -m pytest -q tests
```

Synthetic fixtures test code only. No synthetic number appears in a report.
