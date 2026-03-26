"""
Download the three Kaggle datasets used in this dissertation.

Usage:
    python download_datasets.py

Requirements:
    - kaggle CLI configured (~/.kaggle/kaggle.json with API token)
    - pip install kaggle
"""
import os
import zipfile
import shutil
from pathlib import Path
from config import DATA_DIR, DATASETS
import subprocess
import sys


def check_kaggle_credentials():
    cred_path = Path.home() / ".kaggle" / "kaggle.json"
    if not cred_path.exists():
        print("ERROR: Kaggle credentials not found at ~/.kaggle/kaggle.json")
        print("Steps to fix:")
        print("  1. Log in to https://www.kaggle.com")
        print("  2. Go to Account > API > Create New API Token")
        print("  3. Save the downloaded kaggle.json to ~/.kaggle/kaggle.json")
        print("  4. Run: chmod 600 ~/.kaggle/kaggle.json")
        sys.exit(1)
    print("Kaggle credentials found.")


def download_and_extract(dataset_slug: str, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / ".downloaded"
    if marker.exists():
        print(f"  Dataset {dataset_slug} already downloaded, skipping.")
        return

    print(f"  Downloading {dataset_slug} ...")
    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", dataset_slug,
         "--unzip", "-p", str(dest_dir)],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"  ERROR downloading {dataset_slug}:\n{result.stderr}")
        return

    marker.touch()
    print(f"  Done. Files in {dest_dir}: {len(list(dest_dir.rglob('*')))}")


def main():
    check_kaggle_credentials()
    for name, slug in DATASETS.items():
        dest = DATA_DIR / name
        print(f"\n[{name}] {slug}")
        download_and_extract(slug, dest)
    print("\nAll datasets downloaded.")


if __name__ == "__main__":
    main()
