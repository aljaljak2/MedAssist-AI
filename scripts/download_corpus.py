"""Download the open-access (CC BY) evaluation corpus into data/corpus/.

Usage:  uv run python scripts/download_corpus.py

PDF links come from Europe PMC metadata. Some hosts block automated downloads; for those the
script prints the article page so the PDF can be saved manually under the expected filename.
"""

import json
import sys
import urllib.parse
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "scripts" / "corpus.json"
OUT_DIR = ROOT / "data" / "corpus"
EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) medassist-corpus-downloader"}


def pdf_candidates(client: httpx.Client, pmcid: str) -> list[str]:
    params = {"query": f"PMCID:{pmcid}", "format": "json", "resultType": "core"}
    result = client.get(EPMC_SEARCH, params=params).json()["resultList"]["result"][0]
    urls = [
        u["url"]
        for u in result.get("fullTextUrlList", {}).get("fullTextUrl", [])
        if u.get("documentStyle") == "pdf"
    ]
    # Publisher links first: Europe PMC's own renderer often rejects scripted clients.
    return sorted(dict.fromkeys(urls), key=lambda u: "europepmc.org" in u)


def try_download(client: httpx.Client, url: str, target: Path) -> bool:
    try:
        response = client.get(url, follow_redirects=True)
    except httpx.HTTPError:
        return False
    if response.status_code != 200 or not response.content.startswith(b"%PDF"):
        return False
    target.write_bytes(response.content)
    return True


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    corpus = json.loads(MANIFEST.read_text())
    missing = []
    with httpx.Client(headers=HEADERS, timeout=60) as client:
        for doc in corpus:
            target = OUT_DIR / doc["filename"]
            if target.exists():
                print(f"[skip] {doc['filename']}")
                continue
            urls = pdf_candidates(client, doc["pmcid"])
            if any(try_download(client, url, target) for url in urls):
                print(f"[ok]   {doc['filename']}")
            else:
                missing.append(doc)
                print(f"[fail] {doc['filename']}")

    if missing:
        print("\nDownload these manually (open the page, click 'PDF', save as the filename):")
        for doc in missing:
            page = f"https://pmc.ncbi.nlm.nih.gov/articles/{urllib.parse.quote(doc['pmcid'])}/"
            print(f"  {OUT_DIR / doc['filename']}\n    <- {page}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
