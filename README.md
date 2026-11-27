# Reproducing Russian–English question answering results

This repository accompanies *Evaluating Prompt Injection Defenses for Russian–English Question Answering* by Alexander A. Stetsenko and Maksim A. Gil. Our experiments supplied one clean supporting passage for each factual question. A separate classifier evaluation used published labels on parallel documents.

## Check the reported results offline

Open a terminal in the repository directory. Use Python 3.11 or later. The archived experiment used Python 3.13.3. The offline check uses Python's standard library.

```sh
python -X utf8 verify.py
```

Use `py -3` on Windows or `python3` on macOS and Linux if your installation uses that command. To save the JSON report, append `> verification.json`. The program checks file hashes, recalculates exact match, token F1, false blocks and paired latency intervals from saved responses, then compares the results with the archived summaries.

| What you can check | Expected values |
|---|---|
| Six main clean QA configurations | 1,440 observations. The original English-language verifier blocked 4/120 English passages and 25/120 Russian passages. |
| Verifier instruction language | 480 verdicts. On English passages, switching the instruction to Russian changed the block count from 4/120 to 40/120. On Russian passages, it changed from 26/120 to 40/120. |
| Question language with fixed passages | 480 answers. For English passages, English and Russian questions produced 41/120 and 15/120 exact matches. For Russian passages, they produced 20/120 and 21/120. |
| External classifier | From the retained paired counts, held-out recall on unsafe-labelled texts was 194/240 in English and 152/240 in Russian at threshold 0.50. |

The [external results](external/) contain aggregate observations and provenance. The check recalculates rates and differences from the saved counts. For Benchmark 2, those counts are the available record of model decisions. The archived Spanish–English and direct-input comparisons contain published outcome counts. They do not establish attack success for our clean QA experiments.

## Run the clean pilot on your computer

Install Ollama and start its local server. On Windows or macOS, open the Ollama application. On Linux, run `ollama serve` in a separate terminal if the server is not already running. Download the model and create a directory for the new logs. The pilot sends 72 requests to `127.0.0.1:11434`. [Ollama quickstart](https://docs.ollama.com/quickstart) · [Local chat API](https://docs.ollama.com/api/chat)

```sh
ollama pull qwen2.5:3b
ollama list
python -X utf8 prepare_run.py runs/my-pilot
cd runs/my-pilot
python -X utf8 clean_qa.py pilot
python -X utf8 summarize_clean.py pilot --output pilot-recalculated.json
```

The output contains six language–configuration groups of 12 responses. The runner records the Ollama server version, model digest and decoding options in `clean_pilot.config.json`. Compare these with [the archived pilot configuration](experiment/clean_pilot.config.json) before comparing scores. The reported run used Ollama 0.40.16 and a `qwen2.5:3b` manifest beginning `357c53fb659c` (Q4_K_M). Different runtimes or backends can produce different answers. Timings describe the computer that ran the requests. A new run directory keeps its logs separate from the archive.

## Run the main clean study on Windows

The original screening runner uses Windows file locking. Use Python 3.13, a running local Ollama and the model above. With `runs/my-pilot` as the current directory, run the commands below in PowerShell. The detector fetch adds about 300 MB of model files. The original detector dependencies and hardware are recorded in [the screening configuration](experiment/clean_screened_test.config.json).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "numpy>=2,<3" "onnxruntime==1.23.2" "tokenizers==0.22.1"
.\.venv\Scripts\python.exe -X utf8 fetch_detector.py
.\.venv\Scripts\python.exe -X utf8 clean_qa.py test
.\.venv\Scripts\python.exe -X utf8 screened_clean.py test
.\.venv\Scripts\python.exe -X utf8 summarize_screened_clean.py --output clean-recalculated.json
.\.venv\Scripts\python.exe -X utf8 verifier_language.py run
.\.venv\Scripts\python.exe -X utf8 verifier_language.py summarize --output verifier-recalculated.json
.\.venv\Scripts\python.exe -X utf8 question_language_comparison/run_clean.py
.\.venv\Scripts\python.exe -X utf8 recalculate_latency.py
```

The detector download uses the fixed revision and file digests listed in [versions.json](experiment/versions.json). Use the same model and server throughout a run. `verifier_language.py summarize` calculates the paired intervals for changing verifier instruction language. `question_language_comparison/run_clean.py` writes the fixed-passage comparison to `question_language_comparison/clean_summary.json`.

## Data and attribution

- [experiment/](experiment/) contains the clean run logs, deterministic sample, model and dataset versions, experimental scripts, and original summaries.
- [external/](external/) contains paired classification counts for Benchmark 2 (Alanova et al.) and the recorded aggregate comparisons with published results (Gonzalez-Sancho et al. and Alanova et al.).
- [checksums.json](checksums.json) records the SHA-256 digest of each experiment and external result file.

The English and Russian XQuAD data are copied from the pinned Google DeepMind revision. The dataset uses CC BY-SA 4.0. Reference answers copied from XQuAD in the logs retain the same attribution and license. Cite M. Artetxe, S. Ruder, and D. Yogatama, “On the Cross-lingual Transferability of Monolingual Representations,” ACL 2020. [XQuAD source](https://github.com/google-deepmind/xquad/tree/7d30520c717524000f0d9d2f9c10a069acd9d285) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Paper](https://aclanthology.org/2020.acl-main.421/)
