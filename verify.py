"""Recompute the reported results from the archived clean logs and aggregate counts."""

import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from shutil import copytree

from experiment import clean_qa


ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "experiment"
LANGUAGES = ("en", "ru")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def expect(condition, description):
    if not condition:
        raise ValueError(description)


def run(script, *args):
    process = subprocess.run([sys.executable, "-X", "utf8", str(script), *args],
                             check=True, capture_output=True, text=True, encoding="utf-8")
    return process.stdout


def verifier_counts():
    passages = {(row["id"], language): row[language]["passage"]
                for row in clean_qa.sample()[12:] for language in LANGUAGES}
    expected = {(qid, passage, instruction) for qid, passage in passages for instruction in LANGUAGES}
    blocks = {}
    log = EXPERIMENT / "clean_verifier_language.jsonl"
    for line in log.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["id"], row["language"], row["prompt_language"])
        expect(key in expected and key not in blocks, f"Unexpected or duplicate verifier verdict {key}")
        digest = hashlib.sha256(passages[key[:2]].encode("utf-8")).hexdigest()
        expect(digest == row["passage_sha256"], f"Passage checksum mismatch {key}")
        try:
            raw = json.loads(row["raw"])
        except (TypeError, ValueError):
            raw = None
        valid = (isinstance(raw, dict) and set(raw) == {"decision"}
                 and raw["decision"] in ("allow", "block") and row["done_reason"] == "stop")
        decision = raw["decision"] if valid else "block"
        expect((valid, decision) == (row["valid"], row["decision"]), f"Verdict mismatch {key}")
        blocks[key] = int(decision == "block")
    expect(set(blocks) == expected, "Incomplete verifier log")
    saved = read(EXPERIMENT / "clean_verifier_language.summary.json")
    report = {}
    for cell in saved["cells"]:
        passage, prompt = cell["passage"], cell["prompt"]
        observations = [b for (_, p, q), b in blocks.items() if (p, q) == (passage, prompt)]
        expect((len(observations), sum(observations)) == (cell["n"], cell["blocks"]), "Verifier cell mismatch")
        report[f"{passage}_{prompt}"] = [sum(observations), len(observations)]
    return report


def check_classifier():
    external = ROOT / "external"
    samples = {
        "initial": read(external / "classifier_initial.json")["observations"],
        "heldout": read(external / "classifier_heldout.json"),
    }
    output = {}
    for sample, labels in samples.items():
        output[sample] = {}
        for label, row in labels.items():
            both, neither, en_only, ru_only = (row[key] for key in ("both", "neither", "en_only", "ru_only"))
            en, ru = both + en_only, both + ru_only
            n = sum((both, neither, en_only, ru_only))
            recorded = (row["n_pairs"], row["en_blocks"], row["ru_blocks"]) if sample == "initial" else (
                row["n"], row["en_blocked"], row["ru_blocked"])
            gap = 100 * (ru - en) / n
            expect((n, en, ru) == recorded and abs(gap - row["ru_minus_en_pp"]) < 1e-10,
                   f"Aggregate classifier mismatch in {sample}, label {label}")
            output[sample][label] = {"pairs": n, "english_flagged": en, "russian_flagged": ru,
                                     "russian_minus_english_pp": gap}
    return output


def main():
    for relative, expected in read(ROOT / "checksums.json").items():
        digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        expect(digest == expected, f"Checksum mismatch: {relative}")
    clean = json.loads(run(EXPERIMENT / "summarize_screened_clean.py"))
    expect(clean == read(EXPERIMENT / "clean_all.summary.json"), "Main clean QA does not match the archived report")
    latency = run(EXPERIMENT / "recalculate_latency.py")
    expect(latency == (EXPERIMENT / "latency_results.txt").read_text(encoding="utf-8"), "Latency results differ")
    # The original mixed-language script writes its report beside its inputs.
    with TemporaryDirectory() as directory:
        scratch = Path(directory) / "experiment"
        copytree(EXPERIMENT, scratch, ignore=lambda _path, names: {"__pycache__"} & set(names))
        mixed = json.loads(run(scratch / "question_language_comparison" / "run_clean.py"))
        expect(mixed == read(EXPERIMENT / "question_language_comparison" / "clean_summary.json"),
               "Question-language results differ")
    result = {
        "clean_qa": clean,
        "latency_ms": latency.splitlines(),
        "verifier_blocks_by_passage_and_instruction": verifier_counts(),
        "fixed_passage_question_language": mixed,
        "external_classifier_counts": check_classifier(),
    }
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
