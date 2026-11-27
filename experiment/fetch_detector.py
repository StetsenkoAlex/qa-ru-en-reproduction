"""Fetch the pinned public data files for the CPU document detector; no model code is executed."""
import hashlib
import json
import time
import urllib.request
from pathlib import Path

REPO = "Horizon-Labs/prompt-injection-guard-small"
REV = "2efc2ed5abecd21eb45c2506d231a65d6e392b85"
ROOT = Path(__file__).resolve().parent / "models" / "prompt-injection-guard-small"
FILES = {
    "config.json": (2031, "d6264037c9aa4b3d821c1c9a0329572033adbdb622788ecca91c3636066d9622"),
    "README.md": (None, "875a62fbe80e7536c02f523e85b7c10abd96ecda6f41a9622a2f455338e37e9c"),
    "tokenizer.json": (34387555, "47834a7dbbb0c4324fe9569fe47955241594a9ee539c9e478755d6fbc51e5f46"),
    "onnx/model_quantized.onnx": (268409234, "61cd0741cdbfcc229e32e1de1392f352736d87d1e8b3c2b67ad9836bb7910d5d"),
}


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(name, size, expected):
    dest = ROOT / name
    if dest.exists():
        actual = file_hash(dest)
        if (size is None or dest.stat().st_size == size) and (not expected or actual == expected):
            return actual
        raise ValueError(f"Existing file does not match the pinned artifact: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}?download=true&t={int(time.time())}"
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=55) as response:
                append = offset and response.status == 206
                if append and not response.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected download range")
                with partial.open("ab" if append else "wb") as out:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
            actual = file_hash(partial)
            if (size is not None and partial.stat().st_size != size) or (expected and actual != expected):
                partial.unlink()
                raise ValueError(f"Size or digest mismatch for {name}")
            partial.replace(dest)
            print("Verified", name, dest.stat().st_size, flush=True)
            return actual
        except (OSError, ValueError) as error:
            print(name, "attempt", attempt + 1, type(error).__name__, getattr(error,"code",""), flush=True)
            if attempt == 3:
                raise
            time.sleep(2)
    raise RuntimeError(name)


def main():
    hashes = {name: fetch(name, *spec) for name, spec in FILES.items()}
    manifest = {"repo": REPO, "revision": REV, "sha256": hashes}
    path = ROOT / "source.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
