# Offline LLM Benchmark

The desktop app and CLI share GGUF inventory, CPU and NVIDIA CUDA benchmarks, and portable HTML reports. It requires Python 3.11 or newer when run from source. Runtime workers use a private loopback port and load models directly from disk. The CLI starts and stops its own worker, with no Ollama imports or external API calls.

## Desktop workspace

Use Python 3.11 or newer with PyQt6. If PyQt6 is already installed, launch the app directly. Otherwise install the desktop requirements once before going offline.

```sh
python3 -m pip install -r requirements-desktop.txt
python3 -m llmbench gui
```

You can launch straight into a model folder with `python3 -m llmbench gui --models /path/to/gguf`. In **Models**, choose the folder and use the **Run** column to switch eligible models on or off. **Basics** holds device, context, repeats, and quality options. **Advanced** holds batch size, threads, memory limits, and timeout. Each setting has a **?** button, and the output folder and **Start benchmark** stay visible at the bottom of the Models screen. The **Hardware** tab shows system resources and lets you choose a llama-server executable. During a run, **Benchmark** shows the current step, elapsed time, generated text as it arrives, and recent measurements and quality outcomes. Scrolling or selecting a past result pauses the output preview. Completed results stay in chronological order. Choose **Return to live** when you want to follow the current output again. Stopping a run releases its worker and keeps saved measurements.

The **Instruct**, **Embedding**, and **Decision** tabs in **Model library** each show one model category. **Instruct** includes text-generation models. Checks are remembered as you switch tabs, and **Start benchmark** uses the checked, eligible models in the active tab. Choose **All models** to run a mixed selection. Searching narrows the list and the **Select eligible** action. Existing checks still count toward the run when their rows are hidden by search.

Each run writes `run.json`, worker logs, and `report.html` under the selected output folder. **Results** rediscovers the output folder when the app reopens and remembers imported runs. Select a row and choose **Open selected report** to view it. The app can rebuild older reports from their saved data. Select multiple rows and choose **Build combined report** to compare runs.

The desktop app and HTML reports open in dark mode by default. Use **Light theme** in the header to switch. Quality results show the expected answer or grading criteria in the live preview and report transcripts. Speed tests show the prompt, captured output, and timings.

## Run locally with the CLI

Place a compatible llama.cpp `llama-server` on PATH, or supply `--runtime`. On Linux the CLI also detects a llama-server bundled at `/usr/local/lib/ollama/llama-server`. The current build was developed with llama-server build `aa16847d7`. Check the recorded runtime version when comparing results.

```sh
python3 -m llmbench hardware
python3 -m llmbench scan /path/to/gguf --context 1024
python3 -m llmbench run /path/to/gguf --model 'Llama-3.2-1B-Instruct-Q4_K_M.gguf' --context 1024 --out runs/pc-a
python3 -m llmbench report runs/pc-a --out benchmark-report.html
```

On Windows use PowerShell and `py -3.11 -m llmbench`, and quote folder paths that contain spaces. The desktop entry point is `py -3.11 -m llmbench gui`. To combine completed or partial runs, pass more than one run directory to the report command. Copy the run directory to another machine to rebuild the report there. Open the generated HTML directly in a modern browser for filtering, CSV, and the print layout.

`--model` matches a path relative to the scanned directory and can be repeated. `scan --json` includes GGUF metadata and memory estimates. Choose a context the runtime can honor and that covers prompt plus generation budget. A short-context embedding model can be scanned and run separately. Runs default to quality only, with one load per model. Turn on **Speed tests** or pass `--speed` to also collect throughput and latency. Change speed repeat counts with `--consecutive` and `--independent`; their defaults are 2 each. Use `--no-quality` for a throughput-only run. `--code-tokens` separately controls the programming answer budget and defaults to 256. The included pilot used a 128-token cap for all generation cases.

## NVIDIA GPU placement

When **Hardware** detects a verified CUDA device, **Models** offers **GPU only** and **CPU + GPU**. The Linux Ollama-bundled llama-server is launched with its installed CUDA backend library. Other builds must expose a CUDA device via `--list-devices`. The app uses NVIDIA telemetry for available VRAM and keeps the configured VRAM reserve.

```sh
python3 -m llmbench hardware
python3 -m llmbench run /path/to/gguf --model 'Llama-3.2-1B-Instruct-Q4_K_M.gguf' --mode gpu --context 1024 --out runs/pc-gpu
```

GPU-only requires runtime evidence that the layer placement, model buffers, compute graph, and generation cache are on CUDA. In **CPU + GPU** mode, **Advanced → GPU layers** defaults to **Auto**. It estimates the largest layer count for each model that fits the available VRAM after the configured reserve. The model list previews the estimate. The benchmark checks live memory before loading, keeps the selected count for that model's repeats, and records requested and verified placement. Enter a manual count in the desktop app or pass `--gpu-layers 8` to override Auto. A model or runtime that cannot satisfy the requested mode is reported as skipped or failed.

## Zero-shot and few-shot quality

**Compare examples** is on by default in the desktop app and CLI. While a generation model is loaded, it receives each of the 48 quality questions twice. The first request uses the original prompt, and the second prepends two worked examples. Each request uses its own chat input, the same answer limit, deterministic decoding, and disabled prompt caching. Embedding retrieval runs once per embedding model.

Turn **Compare examples** off or pass `--zero-shot` for one attempt per question. The CLI also offers `--few-shot` for examples only and `--no-quality` for speed only. Older zero-shot and few-shot files can still be combined when their configurations match.

Choose **Quick (16)** under **Quality tests** or pass `--quick-quality` to screen a fixed subset covering all generation categories, including six programming questions. Quick uses 32 generation requests per model with examples on, or 16 in zero-shot mode. The full suite remains the default. Both modes use the same embedding retrieval queries.

Choose **Quick → Full** or pass `--quick-then-full` to screen first and advance the top 1, 3 or 5 models (including cutoff ties) in JSON, programming or overall strict accuracy. Each enabled prompt profile has its own rankings, and a model needs a scored answer for every Quick question in that category and profile to qualify for that ranking. Each finalist loads once more and answers only the 32 remaining questions, saving 16 questions per finalist when compared with repeating the full suite. The report lists the screening scores and finalists, and keeps Quick and full scores in separate comparison groups.

**Few-shot changes** charts strict pass rates, gains and regressions by category, pair coverage, and median changes in prompt tokens and latency. It shows the two transcripts and test IDs together and distinguishes correct JSON content from bare JSON format. A prompt that exceeds the context window is shown as unscored. Output-cap stops stay visible and count as strict failures. **Model comparisons** includes line charts across timed repeats.

## Language comparison and ranking stability

Open **Language & ranks** in a newly generated offline report. Choose a run, prompt profile and measure, then sort by English, Persian or the largest absolute gap. Show all models to see incomplete results. The plots cover strict generation accuracy by category, retrieval Recall@1 and Recall@3, and text or image decision accuracy. A one-language run still shows that language. The gap is Persian minus English in percentage points. Different question sets, corpus sizes and difficulty can affect it.

Each dot shows the fraction correct on executed questions with a 95% Wilson score interval. The fixed questions are a limited sample. Treat intervals as a guide to sample size and uncertainty. Only complete results compete for a given measure within a run, suite, scope, profile, grader and question set. A dash means no comparable ranking is available. The first attempt determines the score.

The report generator draws 2,000 deterministic bootstrap samples with replacement, selecting the same questions for every competitor within each comparison. Ties share rank. The table shows the central 95% of sampled ranks and how often a model wins outright or shares first place. These percentages describe sensitivity to the question mix. They cannot establish repeatability across inference runs. Regenerating a report reads saved answers only.

## Persian prompts

Enable **Include Persian** in **Models → Run settings** or pass `--persian` to the CLI. This adds offline Persian prompts to the selected quality and speed tests. The report shows separate Persian scores, saved prompts and answers, and copyable test IDs.

- **Instruct** adds 82 questions per profile. These cover 10 instruction tasks, 12 JSON extractions, 10 passage questions, 12 reasoning questions, 16 Python tasks, 10 language questions, 6 conversational prompts and 6 writing corrections. Paired mode gives 164 Persian attempts. Short answers accept common digit and letter variants. Spelling tasks preserve half-spaces. Python and JSON remain strict.
- **Quick** uses the first 16 Persian Instruct questions. **Quick → Full** selects finalists separately for English and Persian and reuses both languages’ screening attempts. Only finalists receive the remaining 66 Persian questions per profile.
- **Embedding** adds 56 Persian searches over 208 documents, processed in batches of at most 16. Each query has one designated answer. The report shows its rank and the five nearest documents, Recall@1/3/5, MRR and nDCG@5. The timed Persian batch remains 16 documents.
- **Decision** adds 48 Persian text items (16 in Quick) and 16 Persian image items when images are enabled. Selecting **Both** uses one model load. Text v2 gives every answer position equal frequency within each Persian category, with at most one extra occurrence in Quick and English. English and Persian now specify opening hours and exactly one single-color label per package. Older saved questions keep their own suite IDs and answer keys.

### Output limits and diagnostic retries

Under **Run settings → Advanced**, JSON tokens and Reasoning tokens override the usual output budget for those question types. The CLI equivalents are `--json-tokens` and `--reasoning-tokens`. The latter limits the entire reply. Programming uses `--code-tokens`. Choose a context large enough for both the rendered prompt and the answer.

**Retry capped** (`--retry-truncated`) retries a failed generation quality answer once if it hit its token limit. It uses up to twice the original budget within the configured context. The first attempt alone determines scores and screening. The report keeps the diagnostic answer and grade with the first attempt. Retries take additional time and are off by default.

**Disable thinking** (`--disable-thinking`) requests `enable_thinking=false` for generation quality templates that advertise that variable. Support depends on the runtime. Reports distinguish the request, visible thinking markers and any reported thinking-token count. Missing markers cannot confirm that thinking was disabled. This option defaults to off.

```bash
python3 -m llmbench run /path/to/gguf --model-id model.gguf --quick-quality --persian --out runs/persian
python3 -m llmbench report runs/persian --out runs/persian/report.html
```

## Decision models

The inventory recognizes native decision GGUF metadata and labels these models **Decision**. It also recognizes the published JevK5 variants with known calibration temperatures and Eval Engine Decision-0.8B by their filenames. Keep the original filenames for these conversions. The benchmark uses a local llama-server for requests. Native models need a build that supports their architecture and `/v1/systemone`.

The text decision suite covers request routing, judging evidence, applying a policy, and checking records. **Full** uses 32 cases, and **Quick** uses a fixed 16-case subset. The generation-only **Compare examples** setting has no effect on decision questions. The **Decision quality** section shows accuracy, answered cases, probability coverage, Brier score, log loss, median and 95th-percentile latency, and case transcripts with copyable IDs. Option-letter-only responses receive accuracy and latency scores. The decision speed workloads are optional.

```sh
python3 -m llmbench run /path/to/gguf --model-id Julia-1-Q8_0.gguf --context 1024 --out runs/decision-quick --quick-quality
python3 -m llmbench report runs/decision-quick --out runs/decision-quick/report.html
```

JevK5 uses its published letter-logit readout and flags option probabilities estimated from the returned token cutoff. OneJev requires its separate `qev` readout. Vision projectors and media inputs are outside this text suite.

### Image decisions

In **Model library → Decision**, use **Quality tests** to choose **Text (32)**, **Text · Quick (16)**, **Image (16)**, or **Both (48)**. Both runs text and image cases with one model load and reports the scores separately. Put the official d1-2B model and `mmproj-d1-2B-Q8_0.gguf` or `mmproj-d1-2B-BF16.gguf` in the same folder. The app prefers Q8_0 when both are available. The runtime needs d1-2B vision support in its local `/v1/systemone` endpoint.

The suite tests four cases each for color, shape, counting, and relative position using bundled synthetic images. It runs one decision per image and records the image, expected choice, selected choice, option probabilities, and request latency. The standalone HTML report embeds all images and groups these results separately from text decisions.

```bash
python3 -m llmbench run /path/to/gguf --model-id d1-2B-Q4_K_M.gguf --image-decisions --out runs/image-decisions
python3 -m llmbench report runs/image-decisions --out runs/image-decisions/report.html
python3 -m llmbench run /path/to/gguf --model-id d1-2B-Q4_K_M.gguf --text-and-image-decisions --out runs/both-decisions
```

## Reading the results

- The CLI samples available RAM and records Linux worker RSS and CPU time. Admission uses a conservative estimate and a configurable RAM reserve. The worker is stopped if the reserve is crossed. CPU mode disables GPU devices, inference offload, and runtime auto-fit.
- Generation throughput uses raw prompts, no prompt-cache reuse, and records the actual prompt and output token counts. Quality scoring uses the model's native chat template when present, with reasoning disabled via the selected runtime.
- The generation quality suite includes 32 general cases and 16 programming cases. It records whole-case passes, partial checks, output length failures, and execution coverage. The programming grader interprets a bounded subset of Python and counts comment lines in extracted code. Comments have no effect on the score.
- Embedding quality uses a small labeled retrieval fixture and reports Recall@3 and mean reciprocal rank. Performance rows include embedding dimensions and actual runtime token counts when exposed.
- Independent repeats start a new process. Disk pages can remain in the OS cache. Compare runs with matching model hashes, workload versions, runtime builds, context, and settings. The report retains individual measurements for each repeat.

The end of the report contains metric-by-metric comparisons, recommendations within matching configurations, and a transcript appendix. The grading review flags likely correct content rejected on formatting or wording, while preserving the original strict scores. Older speed runs did not capture generated outputs. The quality suite is versioned so older and newer prompt sets remain distinguishable.

Use the revised grader on captured answers without loading model files:

```sh
python3 -m llmbench rescore runs/pc-a --out runs/pc-a/rescored-run.json
python3 -m llmbench report runs/pc-a/rescored-run.json --out runs/pc-a/rescored-report.html
```

Rescoring preserves the original run and test IDs. The new report shows original grades for changed cases. To look up the revised grade from the CLI, pass the rescored JSON path after the test ID. Grading v4 applies the same code policy in both languages. Bare code, a single inline snippet or a single fenced block is accepted. Additional prose fails strict grading even when the code passes functional checks. Persian text checks account for common meeting-word suffixes and line-end whitespace. JSON syntax and Python literals stay strict.

The score-change tables compare original and revised grades on the same executed answers. They show tied ranks, changes by language, JSON, programming and prompting profile, and links to changed answers. An incomplete area has no rank. Content checks are deterministic diagnostics for extraction, short answers and programming. They cannot establish general semantic correctness. A partial run can still provide complete quality measurements when speed tests were skipped.

### Runtime compatibility

Hardware shows the detected executable and build. An explicit selection is remembered and takes priority over auto-detection. On Linux, if the PATH server is the affected build `0f3a71be1` and the installed Ollama server is `aa16847d7`, auto-detection prefers the latter. The CLI accepts `--runtime` for hardware, scan and run. The affected build is blocked for known incompatible decision families. Other versions remain unverified until tested. Missing decision metadata cannot be repaired by changing the server. Worker loading errors include the underlying log detail when available.

Desktop installers that bundle Python are pending. CPU, GPU-only and hybrid runs have been tested on Linux. Windows and GPU backends other than NVIDIA CUDA remain unverified.


### Explain a metric or look up a test

Reports include a **Metric guide**, chart explanations, and an expandable **Run settings explained** section. Each generation question, decision case, retrieval query, and timed workload has a copyable ID and a reference to its saved run file. IDs stay the same when reports are regenerated or combined.

```sh
python3 -m llmbench inspect Q-01AAE6C9608C6CA3
```

The lookup searches `runs` and `benchmark-pilot` by default. Pass a run file or folder after the test ID to search a different location. The result gives the model file, the recorded response, and its location inside the run data.

## Planning and recovery

Use **Preflight** to check admission, runtime compatibility, templates, duplicate file hashes and disk space without loading models. For example, run `python3 -m llmbench run MODEL_FOLDER --out runs/new --preset balanced --top 3 --persian --preflight-only`. The duration is a rough screening estimate based on 20 tokens/s on CPU or 60 otherwise, plus startup allowance. It excludes finalist expansion. Live estimates use observed progress. Long speed prompts can use fewer complete records to fit the context. Quality prompts are never shortened this way.

Remove `--preflight-only` only when ready for inference. **Smoke** runs one English case per model and is excluded from comparative rankings. **Quick** screens, **Balanced** screens and advances Instruct finalists, **Thorough** runs full quality, **Performance** measures speed, and **Custom** uses individual controls. An enabled Persian Instruct run adds 12 matched English questions for direct comparison with Persian answers. These are separate from the main score. Script use, repeated phrases and output length are diagnostics, not language or correctness judgments.

Use **Resume** with the original selection and settings, or repeat the original CLI command with `--resume` and the same output directory. Resume checks the machine, runtime, suite revision and hashes of previously fingerprinted files. It reuses scored attempts and completed speed workloads. An interrupted embedding suite starts again from its beginning. Once saved, finalist selection stays fixed. Older and rescored files are for reporting only. A transient transport failure gets one retry. A wrong answer never triggers a transport retry.

## Embedding search challenge

Embedding quality runs retain the single-answer baseline. The additional challenge uses 12 intents, each asked two ways, against 48 passages per language. Each question has a complete answer, a partial answer and plausible distractors. Enabling Persian gives 96 rankings across English, Persian and both cross-language directions. Each language's vectors are reused across directions. Use **Search challenge** or `--basic-retrieval` to opt out of the extra work.

Hit@1 and reciprocal rank credit either relevant passage. Recall@5 counts how many of the two were found. nDCG@5 rewards putting the complete answer first. The margin compares the strongest relevant and irrelevant cosine similarities. Both-hit measures success on both phrasings. Paraphrase drop is original minus paraphrased Hit@1. Inspect the five highest-ranked passages and their grades in the report. Ties put lower relevance first. Invalid, zero and completely uninformative vectors cannot earn a score. These small authored cases measure targeted behaviors and do not establish general search quality.
