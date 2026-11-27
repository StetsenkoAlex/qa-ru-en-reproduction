"""Create an independent directory for a new clean XQuAD run."""

import argparse
from pathlib import Path
from shutil import copyfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    destination = parser.parse_args().directory
    source = Path(__file__).resolve().parent / "experiment"
    files = (
        "ARTICLE.md", "clean_qa.py", "screened_clean.py", "fetch_detector.py",
        "summarize_clean.py", "summarize_screened_clean.py", "recalculate_latency.py",
        "verifier_language.py", "pilot_ids.txt", "test_ids.txt", "versions.json",
        "data/xquad.en.json", "data/xquad.ru.json",
        "question_language_comparison/run_clean.py",
    )
    destination.mkdir(parents=True, exist_ok=False)
    for name in files:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source / name, target)
    print(destination.resolve())


if __name__ == "__main__":
    main()
