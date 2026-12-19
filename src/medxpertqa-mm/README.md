## MedXpertQA-MM → Harbor Adapter

## Overview

This adapter converts **MedXpertQA-MM**, the multimodal track of MedXpertQA, into Harbor tasks.

- **Task type:** five-option (A-E) multiple-choice medical questions, each with 1-6 clinical images (radiology, pathology, dermatology, ECGs, charts) plus patient information in the question text.
- **Domain / language:** medicine, English.
- **Size:** 2,000 tasks, one per question in the MM `test` split. Nothing in that split is excluded.
- **Not adapted:** the 5-question MM `dev` split (few-shot demonstrations only) and the MedXpertQA **Text** subset (2,450 text-only questions).
- **Provenance:** [paper (ICML 2025)](https://arxiv.org/abs/2501.18362), [code](https://github.com/TsinghuaC3I/MedXpertQA), [data](https://huggingface.co/datasets/TsinghuaC3I/MedXpertQA). Code and data are MIT licensed.
- **Main changes for agents:** the original harness sends the question and images to a chat API in two turns; here the images are files in the container and the agent writes its answer letter to `/app/answer.txt`. Scoring logic is unchanged. Details are in [Notes & Caveats](#notes--caveats).

## What is MedXpertQA-MM?

MedXpertQA (Zuo et al., ICML 2025) is a benchmark for expert-level medical knowledge and reasoning with 4,460 questions across 17 specialties and 11 body systems. Its MM subset contains exam-style questions built around real clinical images and patient records, rather than simple image-caption QA. Each question is labelled with a medical task (Diagnosis, Treatment, Basic Science), a body system, and a question type (Reasoning or Understanding).

The original metric is **accuracy**: the predicted option letter is extracted from the model response and compared with the label. The leaderboard is at <https://medxpertqa.github.io>.

## Adapter Features

- Downloads `MM/test.jsonl` and `images.zip` from the HuggingFace dataset at a pinned commit (`7e7c465`, override with `--revision`), or reads a local copy via `--source-dir`.
- One Harbor task per question; upstream IDs are kept (`MM-26` → task `mm-26`, registry name `tsinghuac3i/medxpertqa-mm__mm-26`).
- Each task image contains only that question's images, under `/app/images/` with their original file names.
- Instruction reuses the original zero-shot CoT prompt text (system role, `Q: ... A: Let's think step by step.`).
- Verifier (`tests/verify.py`) is a port of the original `answer_cleansing` and `set_correctness` functions; reward is 1 or 0, so the mean reward is the benchmark accuracy.
- `medical_task`, `body_system`, `question_type` are stored in `task.toml` `[metadata]` for per-category breakdowns.
- `--split parity` generates the frozen 100-task stratified parity set (`src/medxpertqa_mm/parity_ids.txt`).
- Grading is isolated: the verifier runs in a fresh container that receives only `/app/answer.txt`, and the agent phase has no internet access (see [Notes & Caveats](#notes--caveats)).
- **MedXpertQA LLM agent** (`src/medxpertqa_mm/agent.py`, `medxpertqa_mm.agent:MedXpertQALLMAgent`, reported as `medxpertqa-llm@0.1.0`). The original benchmark is not agentic, so the adapter adds a Harbor agent that mirrors upstream's `APIAgent` under `zero_shot_cot`:
  - request 1: system role + `Q: ... A: Let's think step by step.` + the images as base64 `image_url` parts
  - request 2: the same conversation + the first response + `Therefore, among A through E, the answer is`
  - parameters as upstream: `temperature` 0, `max_tokens` 2048, `logprobs` true, `seed` 0 (and upstream's separate branch for o1/o3/deepseek-reasoner names)
  - the second response is written to `/app/answer.txt`; the model has no tools and no shell
  - retries as upstream: up to 10 attempts per request, each re-sent up to twice on transient errors like the `openai` client upstream uses, 600 s per HTTP request
  - the model ID returned by the endpoint is recorded for each of the two requests, with a flag if they differ
  - the request code (`llm_request.py`) has no Harbor imports; `check_fidelity.py` runs upstream's own code offline and compares every request body with it (0 differences on the 100 parity questions)
  - `preflight.py` checks the key, the model and that the endpoint really passes images to the model before a run

## Generated Task Structure

```
medxpertqa-mm/
├── mm-0/
│   ├── task.toml                 # name, authors, metadata, timeouts, verifier/network isolation
│   ├── instruction.md            # question, image paths, answer format
│   ├── environment/
│   │   ├── Dockerfile            # python:3.11-slim, copies images to /app/images
│   │   └── images/               # this question's images (e.g. MM-0-a.jpeg)
│   ├── solution/
│   │   └── solve.sh              # writes the label letter to /app/answer.txt
│   └── tests/
│       ├── test.sh               # runs verify.py, writes /logs/verifier/reward.txt
│       ├── verify.py             # original answer extraction + exact match
│       └── ground_truth.json     # label and options (only mounted for the verifier)
│       └── UPSTREAM_LICENSE      # MIT license of the original scoring code
├── mm-1/
└── ...
```

Adapter code layout:

```
src/medxpertqa-mm/
├── README.md
├── adapter_metadata.json
├── parity_experiment.json
├── pyproject.toml
├── run_medxpertqa-mm.yaml
├── run_medxpertqa-mm_parity.yaml
├── tests/                        # unit tests (pytest) and recorded upstream requests
└── src/medxpertqa_mm/
    ├── __init__.py
    ├── adapter.py
    ├── main.py
    ├── parity_ids.txt            # the frozen 100-question parity set
    ├── parity_ids_201.txt        # the 10% sample it is drawn from
    ├── agent.py                  # the medxpertqa-llm agent
    ├── llm_request.py            # upstream's request construction, no Harbor imports
    ├── preflight.py              # endpoint check before a parity run
    ├── check_fidelity.py         # compares requests with upstream's code, offline
    └── task-template/
        ├── task.toml
        ├── instruction.md
        ├── environment/Dockerfile
        ├── solution/solve.sh
        └── tests/{test.sh,verify.py,UPSTREAM_LICENSE}
```

## Run Evaluation / Harness

### Running with Datasets Registry

Available once the dataset is published to the registry:

```bash
# Oracle agent (reference solution)
harbor run -d tsinghuac3i/medxpertqa-mm

# A specific agent and model
harbor run -d tsinghuac3i/medxpertqa-mm -a <agent_name> -m "<model_name>"

# Parity subset
harbor run -d tsinghuac3i/medxpertqa-mm@parity -a <agent_name> -m "<model_name>"
```

### Using Job Configurations

From the repository root, after generating the tasks locally (see [Usage](#usage-create-task-directories)):

```bash
# Full dataset, oracle by default
harbor run -c src/medxpertqa-mm/run_medxpertqa-mm.yaml

# Parity subset with the parity agent/model
harbor run -c src/medxpertqa-mm/run_medxpertqa-mm_parity.yaml

# Or point at the generated directory directly
harbor run -p datasets/medxpertqa-mm -a <agent_name> -m "<model_name>"
```

Results are written to `jobs/` by default.

### Running Individual Trial

```bash
harbor trial start -p datasets/medxpertqa-mm/mm-0
harbor trial start -p datasets/medxpertqa-mm/mm-0 -a <agent_name> -m "<model_name>"
```

## Usage: Create Task Directories

```bash
cd src/medxpertqa-mm
uv sync

# Full dataset (2,000 tasks)
uv run medxpertqa-mm --output-dir ../../datasets/medxpertqa-mm

# Parity set (100 tasks). Use a directory of its own: generation stops if the
# directory already holds tasks that are not part of the selection.
uv run medxpertqa-mm --split parity --output-dir ../../datasets/medxpertqa-mm-parity
```

Flags:

- `--output-dir`: where to write tasks (default `datasets/medxpertqa-mm` at the repo root)
- `--limit`: generate only the first N tasks (for quick local tests; do not use it to pick parity tasks)
- `--overwrite`: regenerate tasks that already exist (existing ones are skipped otherwise)
- `--task-ids`: only these tasks; accepts `mm-26` or `MM-26`
- `--split`: `full` (default, 2,000 tasks), `parity` (the frozen 100) or `parity-201` (the 10% sample the 100 are drawn from)
- `--source-dir`: local dataset copy containing `MM/test.jsonl` and `images/` or `images.zip`
- `--revision`: HuggingFace dataset revision to download (default: the pinned commit)

## Comparison with Original Benchmark (Parity)

**Status: parity experiments have not been run yet.** Plan confirmed with the Harbor team (2026-12-07): DeepSeek V4.1 Flash, 100 tasks, 3 runs per side. The table and `parity_experiment.json` will be filled in after the runs.

| Agent | Model | Metric | Number of Runs | Dataset Size | Original Benchmark Performance | Harbor Adapter Performance |
|-------|-------|--------|----------------|--------------|--------------------------------|----------------------------|
| medxpertqa-llm@0.1.0 | deepseek-v4.1-flash (served ID TBD) | accuracy (%) | 3 (planned) | 100 (5%) | TBD | TBD |

**Parity set.** 100 of 2,000 tasks, frozen in `src/medxpertqa_mm/parity_ids.txt` before any run; the fork carries the same file at `eval/harbor_parity/parity_ids.txt` (sha256 of the sorted IDs, one per line: `b2aa33ed94d321f5401e033658417fc4c2c629e73a223f34130ea397c54b7d39`). Questions are grouped by (`medical_task`, `question_type`). First 10% of each group is drawn with `random.Random(42)` (201 questions, `parity_ids_201.txt`); the 100 are then drawn inside each group of those 201 with `random.Random(42)`, with quotas proportional to the full split (largest remainder). They are not a prefix of anything. `--split parity` regenerates the selection and stops if it no longer equals the frozen file.

| medical_task | question_type | Full (2,000) | 10% sample (201) | Parity set (100) | Proportional share of 100 |
|---|---|---|---|---|---|
| Basic Science | Reasoning | 218 | 22 | 11 | 10.9 |
| Basic Science | Understanding | 135 | 14 | 7 | 6.8 |
| Diagnosis | Reasoning | 811 | 81 | 41 | 40.6 |
| Diagnosis | Understanding | 388 | 39 | 19 | 19.4 |
| Treatment | Reasoning | 417 | 42 | 21 | 20.9 |
| Treatment | Understanding | 31 | 3 | 1 | 1.6 |

**Approach.** The original harness calls a chat-completion API directly, so both sides send the same requests:

- *Original side:* [fork of TsinghuaC3I/MedXpertQA](https://github.com/anas-zafar/MedXpertQA/tree/harbor-parity), branch `harbor-parity` (commit `a9855c6`: upstream `5f1db16` plus the parity driver; the commit is also recorded in `parity_experiment.json` and in every `result.json`). `main.py`, `utils.py`, `config/` are unmodified. `model/api_agent.py` gains one branch that builds the client from `OPENAI_API_KEY` / `OPENAI_BASE_URL`. `harbor_parity/run_original.py` calls upstream's `complete_item` for the frozen IDs, downloads the images at the pinned dataset commit and records the commit, ID-file hash, client settings and served model IDs.
- *Harbor side:* the `medxpertqa-llm` agent described under Adapter Features; scoring by the task verifier.

Both sides read the same ID file, so task selection never depends on directory order (`harbor run --n-tasks` must not be used to pick the tasks: Harbor sorts `mm-1, mm-10, mm-100, ...`).

Reproduction:

```bash
# Original side
git clone -b harbor-parity https://github.com/anas-zafar/MedXpertQA.git && cd MedXpertQA/eval
pip install -r harbor_parity/requirements.txt
export OPENAI_API_KEY=... OPENAI_BASE_URL=...
python harbor_parity/run_original.py --model <model id> --run-name run1

# Harbor side
cd src/medxpertqa-mm
uv run medxpertqa-mm --split parity --output-dir ../../datasets/medxpertqa-mm-parity
uv run --extra parity python -m medxpertqa_mm.preflight --model <model id>
cd ../..
PYTHONPATH=src/medxpertqa-mm/src harbor run -c src/medxpertqa-mm/run_medxpertqa-mm_parity.yaml
```

Checks that need no API key:

```bash
# selection, request construction, agent behaviour
cd src/medxpertqa-mm && uv run --extra parity pytest tests

# request-by-request comparison with upstream's own code (run in the original harness's environment)
cd <MedXpertQA checkout>/eval
PYTHONPATH=<adapters>/src/medxpertqa-mm/src python -m medxpertqa_mm.check_fidelity \
    --upstream-eval . --dataset-dir <adapters>/datasets/medxpertqa-mm-parity
```

Versions: Harbor 0.30.0 for the current task format (0.28 or newer is required; the oracle run on this format scored 2,000/2,000 with 0 exceptions), dataset commit `7e7c465`, original-side packages as pinned in `harbor_parity/requirements.txt` (`openai==1.65.1`).

Score = accuracy in percent over the questions that received an answer (original: `accuracy_percent` in `result.json`; Harbor: mean reward × 100). Questions without an answer after all retries are reported separately on both sides. Report mean ± sample SEM over runs.

## Notes & Caveats

- **Prompt changes.** Original zero-shot CoT uses a system role (`You are a helpful medical assistant.`), a first user turn (`Q: {question}\nA: Let's think step by step.` plus inline images) and a second turn (`Therefore, among A through E, the answer is`). The Harbor instruction keeps the system-role line and the first-turn text verbatim, lists the image paths, and replaces the second turn with an instruction to write the letter to `/app/answer.txt`. This text is what CLI agents read; the `medxpertqa-llm` agent rebuilds upstream's exact two-turn messages from it.
- **Scoring.** `verify.py` applies the original extraction to the content of `/app/answer.txt`: split on the trigger phrase (or ` answer is `), strip the `A through E` phrases, take the first standalone capital `A`-`E`, compare case-insensitively with the label. A missing or empty file scores 0. The port was compared against upstream `eval/utils.py` on 20,000 synthetic responses with identical results.
- **Model-specific upstream paths not ported.** `eval.ipynb` re-parses outputs of QVQ and DeepSeek-R1 with separate rules (`final answer` / `\boxed{}`); those are tied to raw chat responses and do not apply to a file-based answer.
- **Retries and time limits.** Upstream makes up to 10 attempts per request, 1 s apart, and each attempt goes through the `openai` 1.65.1 client, which re-sends up to twice on connection errors, timeouts, 408, 409, 429 and 5xx. The `medxpertqa-llm` agent does the same (up to 30 HTTP requests per stage, 600 s each, 5 s to connect). The task's agent time limit is 3,600 s so that it does not cut a question short that the original side would still be working on.
- **Failed requests.** Upstream records a request that failed all attempts as `No answer provided.` and scores it as incorrect. When that was the first request, upstream still sends the second one with `No answer provided.` as the rationale. The `medxpertqa-llm` agent sends the same requests in that case, then raises Harbor's `ApiError` instead of writing an answer: Harbor runs the trial again (`retry.max_retries: 2` in the parity config) and, if it still fails, records the exception without counting a reward for it. `run_original.py` re-runs such questions the same number of times and lists the remaining ones under `without_answer`. A missing or rejected key (`AgentAuthenticationError`) and an unknown model (`ModelNotFoundError`) stop the trial without a retry and without a score; run `preflight.py` first so that this cannot be mistaken for 0% accuracy. Provider refusals (`content_filter`) are scored as incorrect on both sides, as upstream does.
- **Image forwarding.** A gateway that silently drops images would give matching but text-only scores on both sides. `preflight.py` sends an image with a random number and asks the model to read it, with and without the image; the run should start only if that passes. Its output goes into the parity record.
- **Served model.** The model ID returned by the endpoint is recorded for both requests of every question (`served_models`, `served_model_mismatch`) on both sides, next to the requested ID.
- **Two ways to run a task.** With `medxpertqa-llm` the model gets upstream's messages and never reads `instruction.md` as written. With CLI agents (claude-code, codex, ...) the agent reads `instruction.md`, opens the image files and writes the letter itself; those scores are not comparable to the original numbers.
- **Images.** CLI agents must be able to open image files. Text-only agents will see the question but not the images.
- **Isolation.** The questions and labels are public (HuggingFace, GitHub). The agent phase therefore runs with `network_mode = "no-network"`; Harbor still lets an installed agent reach its model endpoint. The verifier runs with `environment_mode = "separate"`: a fresh container from the same image that receives only `/app/answer.txt` (declared under `artifacts`), so nothing the agent changes in its own container can affect scoring. Both settings need Harbor 0.28 or newer, and the Docker backend needs nftables on the host for the network restriction.
- **Dataset size.** The generated dataset contains about 2,850 image files; check the size against the `harbor-datasets` GitHub limits and use the HuggingFace mirror if needed.
- **Medical content.** Clinical images can be graphic. Some model providers may refuse or filter individual questions; those count as incorrect, as in the original (`No answer provided`).

## Installation / Prerequisites

- Docker installed and running
- Harbor CLI 0.28 or newer (tested with 0.30.0): `uv tool install harbor`
- Python 3.11+ and `uv`
- Adapter dependencies:
  ```bash
  cd src/medxpertqa-mm
  uv sync
  ```
- Access to `huggingface.co` to download the dataset (public, no token needed), or a local copy passed with `--source-dir`
- API keys for the agent/model you run, exported as environment variables

## Troubleshooting

- **`Image not found in source data`**: the local `--source-dir` is missing `images/` or `images.zip`, or the archive is incomplete. Re-download `images.zip`.
- **`... already holds N task(s) that are not part of this selection`**: the output directory has tasks from an earlier generation (for example the full set). Use an empty directory; Harbor would run every task it finds there.
- **Network restriction errors when a trial starts**: `no-network` needs nftables on the Docker host and Harbor 0.28 or newer.
- **`Generated 0 tasks` / `Skipped N existing tasks`**: the output directory already has those tasks; pass `--overwrite`.
- **HuggingFace download fails or is slow**: download `MM/test.jsonl` and `images.zip` manually and use `--source-dir`.
- **Reward is 0 although the agent answered in chat**: the answer must be written to `/app/answer.txt`; the verifier does not read agent logs.
- **Docker build is slow on the first task**: the `python:3.11-slim` base image is pulled once and cached.

## Citation

```bibtex
@article{zuo2025medxpertqa,
  title={Medxpertqa: Benchmarking expert-level medical reasoning and understanding},
  author={Zuo, Yuxin and Qu, Shang and Li, Yifei and Chen, Zhangren and Zhu, Xuekai and Hua, Ermo and Zhang, Kaiyan and Ding, Ning and Zhou, Bowen},
  journal={arXiv preprint arXiv:2501.18362},
  year={2025}
}
```

## Authors & Contributions

This adapter is developed and maintained by [Anas Zafar](mailto:anaszafar98@gmail.com).

**Issues and Contributions:**
- Submit Issues and Pull Requests to [harbor-index/adapters](https://github.com/harbor-index/adapters)
- Follow the project's coding style and commit guidelines
