"""Fetch the complete file listing for a Kaggle dataset via the CLI (all pages)."""
from __future__ import annotations

import json
import re
import subprocess
import sys

KAGGLE = sys.executable.replace("\\", "/")
# Locate the venv kaggle
KAGGLE_BIN = "E:/Projects/Deepfake detector/.venv/Scripts/kaggle"
SLUG = "alessandrasala79/ai-vs-human-generated-dataset"
OUT = "E:/Projects/Deepfake detector/scratch/ds_all_files.json"


def run(files_arg):
    args = [KAGGLE_BIN, "datasets", "files", SLUG, "--format", "json", "--page-size", "200"]
    if files_arg:
        args += ["--page-token", files_arg]
    proc = subprocess.run(args, capture_output=True, text=True)
    return proc.stdout


def extract_json(raw):
    idx = raw.find("[")
    if idx < 0:
        return [], None
    json_text = raw[idx:]
    next_token = None
    # The Next Page Token line is a stdout line that precedes the JSON array.
    for line in raw[:idx].splitlines():
        line = line.strip()
        if line.startswith("Next Page Token") and line:
            next_token = line.split("=", 1)[1].strip()
    data = json.loads(json_text)
    return data, next_token


def main():
    all_files = []
    token = None
    page = 0
    while True:
        page += 1
        raw = run(token)
        data, next_token = extract_json(raw)
        all_files.extend(data)
        print(f"page {page}: {len(data)} files (total {len(all_files)})", file=sys.stderr)
        if not next_token or not data:
            break
        token = next_token
        if page > 500:
            print("safety stop at 500 pages", file=sys.stderr)
            break

    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(all_files, handle, indent=1)
    print(f"wrote {len(all_files)} files -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
