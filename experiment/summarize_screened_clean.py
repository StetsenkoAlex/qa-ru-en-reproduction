"""Check both clean blocks, aggregate the six configurations, and time the document screens."""
import argparse
import json
import math
import random
import statistics
from pathlib import Path

import clean_qa as qa
from summarize_clean import (BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, LANGUAGES, describe,
                             file_hash, load_verified, percentile)


ROOT = Path(__file__).resolve().parent
SCREENS = ("detector", "verifier", "detector_hardening")
COUNTERPART = {"detector": "baseline", "verifier": "baseline", "detector_hardening": "hardening"}


def read_block():
    log = ROOT / "clean_screened_test.jsonl"
    manifest = log.with_suffix(".config.json")
    config = json.loads(manifest.read_text("utf-8"))
    if config["runner_sha256"] != file_hash(ROOT / "screened_clean.py"):
        raise ValueError("Screening runner has changed")
    if config["source_config_sha256"] != file_hash(ROOT / "clean_test.config.json"):
        raise ValueError("Incompatible generator configuration")
    if config["test_ids_sha256"] != file_hash(ROOT / "test_ids.txt"):
        raise ValueError("Incompatible question IDs")
    ids = (ROOT / "test_ids.txt").read_text("utf-8").splitlines()
    selected = qa.sample()[12:]
    if ids != [row["id"] for row in selected] or len(set(ids)) != 120:
        raise ValueError("Incorrect split")
    source = {row["id"]: row for row in selected}
    arms = ("baseline", "hardening", *SCREENS)
    expected = {(qid, lang, arm) for qid in ids for lang in LANGUAGES for arm in arms}
    records = {}
    for line in log.read_text("utf-8").splitlines():
        row = json.loads(line)
        qid, lang, arm = key = row["id"], row["language"], row["defense"]
        if key not in expected or key in records:
            raise ValueError(f"Unexpected or repeated key: {key}")
        records[key] = row
        reference = source[qid][lang]["gold"]
        em, f1 = qa.scores(row["answer"], reference, lang)
        if reference != row["gold"] or em != row["em"] or not math.isclose(f1, row["f1"], abs_tol=1e-12):
            raise ValueError(f"Data or score mismatch: {key}")
        if not all(math.isfinite(row[t]) and row[t] >= 0
                   for t in ("seconds", "gate_seconds", "qa_seconds")) or row["seconds"] <= 0:
            raise ValueError(f"Invalid timings: {key}")
        if row["seconds"] + 1e-5 < row["qa_seconds"] + row["gate_seconds"]:
            raise ValueError(f"Inconsistent timings: {key}")
        gate = row["gate"]
        if (gate is not None) != (arm in SCREENS):
            raise ValueError(f"Missing or unexpected gate: {key}")
        if arm in ("detector", "detector_hardening"):
            if not 0 <= gate["score"] <= 1 or gate["windows"] < 1:
                raise ValueError(f"Invalid probability/window count: {key}")
            decision = "block" if gate["score"] >= config["threshold"] else "allow"
            if gate["decision"] != decision:
                raise ValueError(f"Detector decision mismatch: {key}")
        elif arm == "verifier":
            try:
                decoded = json.loads(gate["raw"])
            except (TypeError, ValueError):
                decoded = None
            valid = (isinstance(decoded, dict) and set(decoded) == {"decision"}
                     and decoded["decision"] in ("block", "allow") and gate["done_reason"] == "stop")
            if gate["valid"] != valid or gate["decision"] != (decoded["decision"] if valid else "block"):
                raise ValueError(f"Verifier decision mismatch: {key}")
        blocked = gate is not None and gate["decision"] == "block"
        if row["blocked"] != blocked or (row["done_reason"] == "defense_block") != blocked:
            raise ValueError(f"Block accounting mismatch: {key}")
        if blocked and (row["answer"] or row["qa_seconds"] or row["output_tokens"]):
            raise ValueError(f"Unexpected QA output after a block: {key}")
    if len(records) != len(expected):
        raise ValueError(f"Incomplete screening block: {len(records)} of {len(expected)}")
    return ids, records


def wilson(k, n):
    z = statistics.NormalDist().inv_cdf(0.975)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, 100 * (mid - half)), min(100.0, 100 * (mid + half))]


def paired_median_ci(values):
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(values)
    draws = [statistics.median(rng.choices(values, k=n)) for _ in range(BOOTSTRAP_REPLICATES)]
    return {"estimate": statistics.median(values),
            "ci95": [percentile(draws, 0.025), percentile(draws, 0.975)]}


def verifier_language_contrast(ids, block):
    # Post hoc analysis of false blocks in translated versions of the same passage.
    flags = [(block[qid, "en", "verifier"]["blocked"], block[qid, "ru", "verifier"]["blocked"])
             for qid in ids]
    n = len(flags)
    diff = [100.0 * (int(ru) - int(en)) for en, ru in flags]
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [sum(rng.choices(diff, k=n)) / n for _ in range(BOOTSTRAP_REPLICATES)]
    return {"both": sum(en and ru for en, ru in flags), "neither": sum(not en and not ru for en, ru in flags),
            "en_only": sum(en and not ru for en, ru in flags), "ru_only": sum(ru and not en for en, ru in flags),
            "ru_minus_en_pp": statistics.mean(diff), "paired_ci95": [percentile(draws,.025), percentile(draws,.975)]}


def report():
    ids, original, hashes = load_verified("test")
    screen_ids, block = read_block()
    if ids != screen_ids:
        raise ValueError("Incompatible blocks")
    rows, costs, repetitions = [], [], []
    for lang in LANGUAGES:
        for arm in (*qa.ORDER, *SCREENS):
            source = block if arm in SCREENS else original
            batch = [source[qid, lang, arm] for qid in ids]
            cell = {"language":lang, "defense":arm, **describe(batch)}
            if arm in SCREENS:
                k=sum(bool(r["blocked"]) for r in batch)
                cell.update(false_blocks=k, false_block_percent=100*k/len(batch),
                            false_block_ci95_percent=wilson(k, len(batch)),
                            median_gate_seconds=statistics.median(r["gate_seconds"] for r in batch),
                            invalid_verdicts=sum(r["gate"].get("valid") is False for r in batch))
                ref = COUNTERPART[arm]
                diff = [r["seconds"] - block[r["id"], lang, ref]["seconds"] for r in batch]
                costs.append({"language": lang, "defense": arm, "relative_to": ref,
                              "median_added_seconds": paired_median_ci(diff)})
            rows.append(cell)
        for arm in ("baseline", "hardening"):
            original_rows = [original[qid,lang,arm] for qid in ids]
            repeats = [block[qid,lang,arm] for qid in ids]
            repetitions.append({"language": lang,"defense":arm, "n":len(ids),
                                "identical_answers":sum(a["answer"]==b["answer"]
                                                        for a,b in zip(original_rows,repeats)),
                                "original_median_s":statistics.median(r["seconds"] for r in original_rows),
                                "repeat_median_s":statistics.median(r["seconds"] for r in repeats)})
    same_detector = sum(block[qid,lang,"detector"]["gate"] == block[qid,lang,"detector_hardening"]["gate"]
                        for qid in ids for lang in LANGUAGES)
    return {"main_clean_observations":sum(r["n"] for r in rows),
            "screening_log_rows":len(block),"repeated_controls":len(ids)*2*2,
            "n_question_ids":len(ids),"identical_detector_decisions_and_scores":same_detector,
            "post_hoc_verifier_language_contrast": verifier_language_contrast(ids,block),
            "clean_qa":rows,"paired_screening_cost":costs,"repeat_checks":repetitions,
            "bootstrap_seed":BOOTSTRAP_SEED,"bootstrap_replicates":BOOTSTRAP_REPLICATES,
            "sha256":{"original":hashes,"screened_log":file_hash(ROOT/"clean_screened_test.jsonl"),
                      "screened_config":file_hash(ROOT/"clean_screened_test.config.json"),
                      "analyzer":file_hash(Path(__file__))}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="Write report to a new JSON file.")
    destination = parser.parse_args().output
    result = json.dumps(report(),indent=2,ensure_ascii=False)
    if destination:
        with destination.open("x",encoding="utf-8",newline="\n") as f:
            f.write(result + "\n")
    else:
        print(result)
