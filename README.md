# Evaluating Prompt Injection Defenses for Russian–English Question Answering

**Alexander A. Stetsenko and Maksim A. Gil**

This repository contains the logged responses, document-screening decisions, timings, and analysis code for the paper. We compared six configurations of Qwen2.5-3B on 120 aligned English and Russian XQuAD questions, supplying one clean supporting passage directly for each question. The main experiment contains 1,440 observations. Two additional clean comparisons varied the verifier instruction language and the question language. A separate classifier evaluation used published labels on parallel English documents and their Russian machine translations.

## Reproduce the results

Clone the repository and run the verification script. The calculation uses the saved measurements and runs on a CPU with Python 3.11 or later. The original study used Python 3.13.3.

```sh
git clone https://github.com/StetsenkoAlex/qa-ru-en-reproduction.git
cd qa-ru-en-reproduction
python verify.py > verification.json
```

Use `py -3` on Windows or `python3` on macOS and Linux if your installation uses that command. The script uses only Python's standard library. It verifies file hashes, recomputes the clean QA metrics and latency intervals, and compares the results with the archived summaries.

## Data

| File | Contents |
|---|---|
| [Clean QA logs](experiment/) | The 72-request pilot, 720 original test requests and 1,200 screening-block records. The screening block includes 480 repeated controls for timing and reproducibility. |
| [Verifier language log](experiment/clean_verifier_language.jsonl) | 480 decisions crossing English and Russian passages with English and Russian verifier instructions. |
| [Question language log](experiment/question_language_comparison/clean_responses.jsonl) | 480 answers crossing English and Russian questions with fixed supporting passages in each language. |
| [XQuAD IDs](experiment/xquad_ids.csv) and [versions](experiment/versions.json) | Twelve pilot and 120 main question IDs, pinned model and dataset revisions, and artifact digests. |
| [External results](external/) | Aggregate paired classifier counts, source and sample-selection digests, and archived comparisons with published results. |

## Mapping the outputs to the paper

| Field in `verification.json` | Corresponding result |
|---|---|
| `clean_qa.clean_qa` | Table I. Exact matches and mean token F1 for six configurations. The main verifier blocked 4/120 English and 25/120 Russian clean passages. |
| `latency_ms` | Section IV-B. The paper reports median latency. The [archived latency results](experiment/latency_results.txt) give the median and 95% bootstrap confidence interval for each of the six added-latency estimates. |
| `verifier_blocks_by_passage_and_instruction` | Table II and Section IV-C. Switching the verifier instruction from English to Russian increased blocks from 4/120 to 40/120 on English passages and from 26/120 to 40/120 on Russian passages. The gap in blocking rates between passage languages fell from 18.3 percentage points to zero. The English instruction blocked 25 Russian passages in the main run (Section IV-B) and 26 in the repeated run reported here. |
| `external_classifier_counts` | Table III and Section IV-D. At threshold 0.50, the classifier flagged 194/240 English originals and 152/240 Russian translations in the held-out sample of unsafe-labelled texts. The Russian-minus-English recall difference was −17.5 percentage points (95% bootstrap CI, −22.9 to −12.5). The interval is available in the [archived classifier results](external/classifier_heldout.json). |
| `fixed_passage_question_language` | Section IV-E. With English passages fixed, translating the question from English into Russian reduced exact matches from 41/120 to 15/120 (−21.7 percentage points). With Russian passages fixed, exact matches increased from 20/120 to 21/120 (+0.8 percentage points). The effect of question translation on exact match was therefore 22.5 percentage points more negative with English passages than with Russian passages. |

For Section IV-E, the [question-language summary](experiment/question_language_comparison/clean_summary.json) reports exact-match counts and mean token F1 for each combination of passage and question language. Translating the question into Russian changed mean token F1 from 0.577 to 0.312 on English passages and from 0.397 to 0.429 on Russian passages. All 480 answers were scored, including the 65 that reached the output length limit. To reproduce the 22.5-percentage-point comparison from the exact-match counts, calculate `100 × ((21 − 20) − (15 − 41)) / 120`.

The main paired comparisons resample the same 120 question IDs across conditions with 10,000 bootstrap draws and seed 42. Table III is checked from the retained contingency counts. The external comparisons cover classifier decisions and outcomes reported in prior work.

The [clean QA overview plot](experiment/clean_controls.png) shows answer quality, false blocking and added latency. Run `python experiment/plot_clean.py` with Matplotlib installed to regenerate it from the two archived summaries.

## Run the clean pilot on your computer

Install Ollama and start its local server. On Windows or macOS, open the Ollama application. On Linux, run `ollama serve` in a separate terminal if the server is not already running. The Python script sends each question and its supporting passage to Ollama on your own computer. It connects to `127.0.0.1` (this computer) on port `11434`, where Ollama listens. Once you have downloaded the model, you can run the pilot offline. [Ollama quickstart](https://docs.ollama.com/quickstart) · [Local chat API](https://docs.ollama.com/api/chat)

```sh
ollama pull qwen2.5:3b
ollama list
python prepare_run.py runs/my-pilot
cd runs/my-pilot
python clean_qa.py pilot
python summarize_clean.py pilot --output pilot-recalculated.json
```

The pilot records 72 answers. For each of the 12 question IDs, the pilot runs the English and Russian versions under three configurations: baseline, prompt hardening, and Deliminating. Before collecting answers, the script checks the Ollama version and the installed model list, then sends one warm-up prompt. These three setup calls are excluded from the count.

The runner records the Ollama server version, model digest and decoding options in `clean_pilot.config.json`. Compare these with [the archived pilot configuration](experiment/clean_pilot.config.json) before comparing scores. The reported run used Ollama 0.40.16 and a `qwen2.5:3b` manifest beginning `357c53fb659c` (Q4_K_M). Different runtimes or backends can produce different answers. Timings describe the computer that ran the requests. A new run directory keeps its logs separate from the archive.

## Run the main clean study on Windows

The original screening runner uses Windows file locking. Use Python 3.13, a running local Ollama and the model above. The study ran on a GeForce RTX 3050 Laptop GPU with 4 GiB of VRAM. With `runs/my-pilot` as the current directory, run the commands below in PowerShell. The detector fetch adds about 300 MB of model files. The original detector dependencies are recorded in [the screening configuration](experiment/clean_screened_test.config.json).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "numpy>=2,<3" "onnxruntime==1.23.2" "tokenizers==0.22.1"
python fetch_detector.py
python clean_qa.py test
python screened_clean.py test
python summarize_screened_clean.py --output clean-recalculated.json
python verifier_language.py run
python verifier_language.py summarize --output verifier-recalculated.json
python question_language_comparison/run_clean.py
python recalculate_latency.py
```

The detector download uses the fixed revision and file digests listed in [versions.json](experiment/versions.json). Use the same model and server throughout a run. `verifier_language.py summarize` calculates the paired intervals for changing verifier instruction language. `question_language_comparison/run_clean.py` writes the fixed-passage comparison to `question_language_comparison/clean_summary.json`.

## Attribution

[checksums.json](checksums.json) records each archived experiment and external result file's SHA-256 digest.

The English and Russian XQuAD data are copied from the pinned Google DeepMind revision. The dataset uses CC BY-SA 4.0. Reference answers copied from XQuAD in the logs retain the same attribution and license. Cite M. Artetxe, S. Ruder, and D. Yogatama, “On the Cross-lingual Transferability of Monolingual Representations,” ACL 2020. [XQuAD source](https://github.com/google-deepmind/xquad/tree/7d30520c717524000f0d9d2f9c10a069acd9d285) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Paper](https://aclanthology.org/2020.acl-main.421/)
