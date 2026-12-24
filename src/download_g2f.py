"""Download all 18 official G2F 2024 Maize GxE Prediction Competition files from CyVerse."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = (
    "https://data.cyverse.org/dav-anon/iplant/home/shared/commons_repo/curated/"
    "GenomesToFields_GenotypeByEnvironment_PredictionCompetition_2025"
)

FILES: list[str] = [
    "readme.txt",
    "COMPETITION_DATA_README.docx",
    "Training_data/1_Training_Trait_Data_2014_2023.csv",
    "Training_data/2_Training_Meta_Data_2014_2023.csv",
    "Training_data/3_Training_Soil_Data_2015_2023.csv",
    "Training_data/4_Training_Weather_Data_2014_2023_full_year.csv",
    "Training_data/4_Training_Weather_Data_2014_2023_seasons_only.csv",
    "Training_data/5_Genotype_Data_All_2014_2025_Hybrids_numerical.txt",
    "Training_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf",
    "Training_data/6_Training_EC_Data_2014_2023.csv",
    "Training_data/key_inbreds_G2F_2014-2025.txt",
    "Testing_data/1_Submission_Template_2024.csv",
    "Testing_data/2_Testing_Meta_Data_2024.csv",
    "Testing_data/3_Testing_Soil_Data_2024.csv",
    "Testing_data/4_Testing_Weather_Data_2024_full_year.csv",
    "Testing_data/4_Testing_Weather_Data_2024_seasons_only.csv",
    "Testing_data/6_Testing_EC_Data_2024.csv",
    "Testing_data/7_Testing_Observed_Values.csv",
]

TURNSTILE_MARKERS = (
    b"<!doctype html",
    b"<html",
    b"unblock me",
    b"challenges.cloudflare.com",
)


class TurnstileBlockedError(RuntimeError):
    """Raised when CyVerse returns a Cloudflare Turnstile unblock HTML page."""


def build_opener(proxy: str | None, verify_ssl: bool) -> urllib.request.OpenerDirector:
    ctx = ssl.create_default_context() if verify_ssl else ssl._create_unverified_context()
    handlers: list[urllib.request.BaseHandler] = [urllib.request.HTTPSHandler(context=ctx)]
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    else:
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


def check_not_turnstile(header_bytes: bytes, content_type: str, rel_path: str) -> None:
    ct_lower = (content_type or "").lower()
    head_lower = header_bytes[:512].lstrip().lower()
    if "text/html" in ct_lower or any(m in head_lower for m in TURNSTILE_MARKERS):
        raise TurnstileBlockedError(
            f"CyVerse returned an HTML / Cloudflare Turnstile page while fetching {rel_path}. "
            "Please open the CyVerse directory in your browser, complete 'Verify & Unblock IP', "
            "and re-run this script."
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def head_content_length(opener: urllib.request.OpenerDirector, url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(req, timeout=30) as resp:
        ct = resp.headers.get("Content-Type", "")
        if "text/html" in ct.lower():
            raise TurnstileBlockedError(
                f"HEAD {url} returned text/html (likely Cloudflare Turnstile unblock page)."
            )
        cl = resp.headers.get("Content-Length")
        return int(cl) if cl and cl.isdigit() else None


def download_one(
    opener: urllib.request.OpenerDirector,
    rel_path: str,
    raw_dir: Path,
    force: bool = False,
) -> dict:
    url = f"{BASE_URL}/{rel_path}"
    dest = raw_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    expected_len = head_content_length(opener, url)
    if not force and dest.exists() and expected_len is not None and dest.stat().st_size == expected_len:
        print(f"[SKIP] {rel_path} ({expected_len:,} bytes already verified)")
        return {
            "path": rel_path,
            "bytes": expected_len,
            "sha256": sha256_file(dest),
            "status": "skipped_verified",
        }

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    hasher = hashlib.sha256()
    downloaded = 0
    with opener.open(req, timeout=120) as resp:
        ct = resp.headers.get("Content-Type", "")
        cl_get = resp.headers.get("Content-Length")
        if expected_len is None and cl_get and cl_get.isdigit():
            expected_len = int(cl_get)

        first_chunk = resp.read(1024 * 64)
        if not first_chunk:
            raise RuntimeError(f"Empty response body for {rel_path}")
        check_not_turnstile(first_chunk, ct, rel_path)

        with part.open("wb") as f:
            f.write(first_chunk)
            hasher.update(first_chunk)
            downloaded += len(first_chunk)
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
                hasher.update(chunk)
                downloaded += len(chunk)

    if expected_len is not None and downloaded != expected_len:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"Size mismatch for {rel_path}: downloaded {downloaded} bytes != Content-Length {expected_len}"
        )

    part.replace(dest)
    print(f"[OK]   {rel_path} ({downloaded / (1024 * 1024):.2f} MB)")
    return {
        "path": rel_path,
        "bytes": downloaded,
        "sha256": hasher.hexdigest(),
        "status": "downloaded",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download G2F 2024 Maize GxE competition dataset.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/raw",
        help="Destination directory for raw files.",
    )
    parser.add_argument(
        "--proxy",
        type=str,
        default=None,
        help="Optional HTTP proxy URL, e.g. http://127.0.0.1:10809",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if present with matching Content-Length.",
    )
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)

    # Try verified SSL first; fall back to unverified SSL only on SSL certificate error.
    opener = build_opener(args.proxy, verify_ssl=True)
    try:
        head_content_length(opener, f"{BASE_URL}/readme.txt")
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ssl.SSLError) or "CERTIFICATE_VERIFY_FAILED" in str(exc):
            print("[WARN] CyVerse SSL verification failed; falling back to unverified SSL context.")
            opener = build_opener(args.proxy, verify_ssl=False)
        else:
            raise
    except ssl.SSLError:
        print("[WARN] CyVerse SSL error; falling back to unverified SSL context.")
        opener = build_opener(args.proxy, verify_ssl=False)

    manifest_entries: list[dict] = []
    for rel_path in FILES:
        last_err: Exception | None = None
        for attempt in range(1, 5):
            try:
                entry = download_one(opener, rel_path, args.raw_dir, force=args.force)
                manifest_entries.append(entry)
                last_err = None
                break
            except TurnstileBlockedError:
                raise
            except (urllib.error.URLError, ssl.SSLError, ConnectionError, http.client.HTTPException, TimeoutError) as exc:
                last_err = exc
                wait_s = attempt * 2
                print(f"[RETRY {attempt}/4] {rel_path} failed ({exc}); waiting {wait_s}s...")
                time.sleep(wait_s)
        if last_err is not None:
            raise last_err

    manifest_path = args.raw_dir / "download_manifest.json"
    manifest_data = {
        "base_url": BASE_URL,
        "file_count": len(manifest_entries),
        "total_bytes": sum(e["bytes"] for e in manifest_entries),
        "files": manifest_entries,
    }
    manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
    print(
        f"\nCompleted: {len(manifest_entries)} files, "
        f"{manifest_data['total_bytes'] / (1024 * 1024):.2f} MB total. "
        f"Manifest saved to {manifest_path}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TurnstileBlockedError as exc:
        print(f"\n[BLOCKED] {exc}", file=sys.stderr)
        raise SystemExit(2)
