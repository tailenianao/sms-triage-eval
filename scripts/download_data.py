#!/usr/bin/env python3
"""Download the UCI SMS Spam Collection into data/raw (never committed to git)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage.data import load_uci_sms  # noqa: E402

UCI_DATASET_PAGE = "https://archive.ics.uci.edu/dataset/228/sms+spam+collection"
UCI_DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
UCI_DOI = "https://doi.org/10.24432/C5CC84"
EXPECTED_RAW_ROWS = 5574
EXPECTED_HAM = 4827
EXPECTED_SPAM = 747


def download_and_extract(dest_dir: Path, url: str = UCI_DOWNLOAD_URL, timeout: int = 60) -> dict:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "SMSSpamCollection"
    if target.exists():
        df = load_uci_sms(target)
        if len(df) == EXPECTED_RAW_ROWS:
            return verify_and_describe(target, already_present=True)

    req = urllib.request.Request(url, headers={"User-Agent": "sms-triage-eval/1.0 (educational reproduction)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read()

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp.write(payload)
        tmp_path = Path(tmp.name)
    try:
        with zipfile.ZipFile(tmp_path) as zf:
            names = zf.namelist()
            member = next((n for n in names if Path(n).name == "SMSSpamCollection"), None)
            if member is None:
                raise RuntimeError(f"SMSSpamCollection not found in archive: {names}")
            target.write_bytes(zf.read(member))
    finally:
        tmp_path.unlink(missing_ok=True)

    return verify_and_describe(target, already_present=False)


def verify_and_describe(target: Path, already_present: bool) -> dict:
    df = load_uci_sms(target)
    n_ham = int((df["label"] == 0).sum())
    n_spam = int((df["label"] == 1).sum())
    manifest = {
        "source_name": "UCI Machine Learning Repository - SMS Spam Collection (Dataset 228)",
        "source_page": UCI_DATASET_PAGE,
        "download_url": UCI_DOWNLOAD_URL,
        "doi": UCI_DOI,
        "license": "CC BY 4.0 (Creative Commons Attribution 4.0 International)",
        "citation": "Almeida, T., & Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84",
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "rows": int(len(df)),
        "ham": n_ham,
        "spam": n_spam,
        "already_present": already_present,
    }
    if len(df) != EXPECTED_RAW_ROWS or n_ham != EXPECTED_HAM or n_spam != EXPECTED_SPAM:
        raise RuntimeError(
            f"Unexpected dataset shape: rows={len(df)}, ham={n_ham}, spam={n_spam}; "
            f"expected {EXPECTED_RAW_ROWS}/{EXPECTED_HAM}/{EXPECTED_SPAM}"
        )
    (target.parent / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT / "data" / "raw", help="Output directory")
    args = parser.parse_args()
    manifest = download_and_extract(args.dest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
