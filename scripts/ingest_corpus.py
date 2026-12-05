"""Upload every PDF in data/corpus/ through the API and wait until processing finishes.

Usage:  uv run python scripts/ingest_corpus.py [--api http://localhost:8000/api/v1]
Categories come from scripts/corpus.json (curated), so classification does not depend on rules.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
MANIFEST = ROOT / "scripts" / "corpus.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000/api/v1")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()

    categories = {d["filename"]: d["category"] for d in json.loads(MANIFEST.read_text())}
    pending: dict[str, str] = {}
    with httpx.Client(base_url=args.api, timeout=120) as client:
        for pdf in sorted(CORPUS_DIR.glob("*.pdf")):
            form = {"category": categories[pdf.name]} if pdf.name in categories else {}
            response = client.post(
                "/documents/upload",
                files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")},
                data=form,
            )
            if response.status_code == 409:
                print(f"[exists]   {pdf.name}")
                continue
            response.raise_for_status()
            pending[response.json()["document"]["id"]] = pdf.name
            print(f"[uploaded] {pdf.name}")

        deadline = time.monotonic() + args.timeout
        failed = 0
        while pending and time.monotonic() < deadline:
            for doc_id, name in list(pending.items()):
                doc = client.get(f"/documents/{doc_id}").json()
                if doc["status"] in ("ready", "failed"):
                    del pending[doc_id]
                    failed += doc["status"] == "failed"
                    detail = (
                        f"{doc['chunk_count']} chunks" if doc["status"] == "ready" else doc["error"]
                    )
                    print(f"[{doc['status']}]    {name}: {detail}")
            time.sleep(2)
    if pending:
        print(f"Timed out waiting for: {', '.join(pending.values())}")
    return 1 if (pending or failed) else 0


if __name__ == "__main__":
    sys.exit(main())
