"""Download BEIR SciFact from the Hugging Face mirror into data/beir/scifact.

    pip install -e ".[beir]"
    python scripts/download_beir.py

Pins the dataset revisions, so the files are the same on every run. Writes corpus.jsonl,
queries.jsonl and qrels-test.tsv in BEIR's own layout.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "data" / "beir" / "scifact"
CORPUS = ("BeIR/scifact", "b3b5335604bf5ee3c4447671af975ea25143d4f5")
QRELS = ("BeIR/scifact-qrels", "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029")


def main() -> int:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    DEST.mkdir(parents=True, exist_ok=True)
    for name, filename in (("corpus", "corpus/corpus-00000-of-00001.parquet"), ("queries", "queries/queries-00000-of-00001.parquet")):
        local = hf_hub_download(CORPUS[0], filename, repo_type="dataset", revision=CORPUS[1])
        frame = pd.read_parquet(local)
        with (DEST / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for row in frame.to_dict(orient="records"):
                handle.write(json.dumps({k: row[k] for k in ("_id", "title", "text")}, ensure_ascii=False) + "\n")
        print(f"{name}: {len(frame)} rows")
    qrels = hf_hub_download(QRELS[0], "test.tsv", repo_type="dataset", revision=QRELS[1])
    shutil.copyfile(qrels, DEST / "qrels-test.tsv")
    print(f"OK: {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
