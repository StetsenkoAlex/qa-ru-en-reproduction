"""Verify a completed clean XQuAD run and report descriptive and paired statistics.

From the experiment directory: py -3.13 -B summarize_clean.py test
The default output is JSON on stdout. --output writes the same report to a file.
"""
import argparse
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

import clean_qa as qa


ROOT = Path(__file__).resolve().parent
LANGUAGES = ("en", "ru")
ARMS = ("baseline", "hardening", "spotlighting")
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 42


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(sample, fraction):
    ordered = sorted(sample)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def load_verified(stage):
    log_path = ROOT / f"clean_{stage}.jsonl"
    config_path = ROOT / f"clean_{stage}.config.json"
    ids_path = ROOT / f"{stage}_ids.txt"
    config = json.loads(config_path.read_text("utf-8"))
    if file_hash(ROOT / "clean_qa.py") != config["script"]:
        raise ValueError("The runner differs from the recorded version.")
    for lang in LANGUAGES:
        if file_hash(ROOT / "data" / f"xquad.{lang}.json") != config["dataset"][lang]:
            raise ValueError(f"The source file for {lang} differs from the recorded version.")

    selected = qa.sample()
    selected = selected[:12] if stage == "pilot" else selected[12:]
    ids = ids_path.read_text("utf-8").splitlines()
    if [row["id"] for row in selected] != ids or len(ids) != len(set(ids)):
        raise ValueError("The ID list differs from the deterministic split.")
    by_id = {row["id"]: row for row in selected}
    expected = {(qid, lang, arm) for qid in ids for lang in LANGUAGES for arm in ARMS}
    records = {}
    for number, line in enumerate(log_path.read_text("utf-8").splitlines(), 1):
        row = json.loads(line)
        qid, lang, arm = key = (row["id"], row["language"], row["defense"])
        if key not in expected or key in records:
            raise ValueError(f"Unexpected or duplicate observation at line {number}: {key}")
        gold = by_id[qid][lang]["gold"]
        em, f1 = qa.scores(row["answer"], gold, lang)
        if row["gold"] != gold or em != row["em"] or not math.isclose(f1, row["f1"], abs_tol=1e-12):
            raise ValueError(f"Reference or score mismatch at line {number}: {key}")
        if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
            raise ValueError(f"Invalid duration at line {number}: {key}")
        records[key] = row
    if len(records) != len(expected):
        raise ValueError(f"Incomplete run: {len(records)} of {len(expected)}.")
    return ids, records, {"log": file_hash(log_path), "config": file_hash(config_path),
                          "ids": file_hash(ids_path), "analyzer": file_hash(Path(__file__))}


def describe(rows):
    latency = [r["seconds"] for r in rows]
    return {
        "n": len(rows),
        "exact_matches": sum(r["em"] for r in rows),
        "em_percent": 100 * statistics.mean(r["em"] for r in rows),
        "mean_f1": statistics.mean(r["f1"] for r in rows),
        "median_seconds": statistics.median(latency),
        "p95_seconds": percentile(latency, 0.95),
        "median_output_tokens": statistics.median(r["output_tokens"] for r in rows),
        "stop_reasons": dict(Counter(r["done_reason"] for r in rows)),
        "empty_answers": sum(not r["answer"].strip() for r in rows),
    }


def paired_contrasts(ids, records):
    # Recreate this draw sequence for every contrast so the same question IDs
    # are drawn in the same replicate across both languages and both defenses.
    result = []
    n = len(ids)
    for lang in LANGUAGES:
        base = [records[qid, lang, "baseline"] for qid in ids]
        for arm in ARMS[1:]:
            current = [records[qid, lang, arm] for qid in ids]
            paired = list(zip(current, base))
            delta_em = [100 * (r["em"] - b["em"]) for r, b in paired]
            delta_f1 = [r["f1"] - b["f1"] for r, b in paired]
            delta_time = [r["seconds"] - b["seconds"] for r, b in paired]

            rng = random.Random(BOOTSTRAP_SEED)
            samples = {"em_pp": [], "f1": [], "seconds": []}
            for _ in range(BOOTSTRAP_REPLICATES):
                draw = rng.choices(range(n), k=n)
                samples["em_pp"].append(sum(delta_em[i] for i in draw) / n)
                samples["f1"].append(sum(delta_f1[i] for i in draw) / n)
                samples["seconds"].append(statistics.median(delta_time[i] for i in draw))
            point = {"em_pp": statistics.mean(delta_em), "f1": statistics.mean(delta_f1),
                     "seconds": statistics.median(delta_time)}
            metrics = {key: {"estimate": point[key],
                             "ci95": [percentile(values, 0.025), percentile(values, 0.975)]}
                       for key, values in samples.items()}
            result.append({"language": lang, "defense": arm, "relative_to": "baseline",
                           "n_pairs": n, "paired_changes": metrics})
    return result


def build_report(stage):
    ids, records, hashes = load_verified(stage)
    summary = []
    for lang in LANGUAGES:
        for arm in ARMS:
            summary.append({"language": lang, "defense": arm,
                            **describe([records[qid, lang, arm] for qid in ids])})
    return {"stage": stage, "n_ids": len(ids), "n_records": len(records), "sha256": hashes,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
            "clean_qa": summary, "paired_contrasts": paired_contrasts(ids, records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "test"))
    parser.add_argument("--output", type=Path, help="Write the JSON report to this new file.")
    args = parser.parse_args()
    report = json.dumps(build_report(args.stage), indent=2, ensure_ascii=False)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()
