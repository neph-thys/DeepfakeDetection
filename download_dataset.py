"""
download_dataset.py — Run this ONCE to download the dataset.

Before running:
  Set these environment variables in PyCharm Run Configuration:
    KAGGLE_USERNAME = your_kaggle_username
    KAGGLE_KEY      = your_api_key_string

In PyCharm: Run → Edit Configurations → Environment Variables → add both above.
"""

import os
import sys
from pathlib import Path


def check_credentials():
    username = os.environ.get("KAGGLE_USERNAME")
    key      = os.environ.get("KAGGLE_KEY")

    if not username or not key:
        print("❌ Missing Kaggle credentials!")
        print()
        print("   In PyCharm: Run → Edit Configurations → Environment Variables")
        print("   Add these two variables:")
        print("     KAGGLE_USERNAME  →  your kaggle username")
        print("     KAGGLE_KEY       →  the key string from kaggle.json")
        print()
        print("   Get them from: kaggle.com → Settings → API → Create New Token")
        print("   Open the downloaded kaggle.json and copy username + key values.")
        sys.exit(1)

    print(f"✅ Credentials found for user: {username}")


def download():
    check_credentials()

    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)

    # Check if already downloaded
    check_path = out_dir / "real_vs_fake" / "real-vs-fake" / "train"
    if check_path.exists():
        real_count = len(list((check_path / "real").glob("*.jpg")))
        fake_count = len(list((check_path / "fake").glob("*.jpg")))
        if real_count > 100 and fake_count > 100:
            print(f"✅ Dataset already exists! ({real_count} real, {fake_count} fake in train/)")
            print("   Delete data/ and re-run if you want a fresh download.")
            return

    print("📥 Downloading dataset from Kaggle (~1.5GB)...")
    print("   This will take 3–10 minutes depending on your connection.")
    print()

    # Import here so env vars are already set before kaggle reads them
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
    except Exception as e:
        print(f"❌ Kaggle authentication failed: {e}")
        print("   Double-check KAGGLE_USERNAME and KAGGLE_KEY in your run config.")
        sys.exit(1)

    try:
        api.dataset_download_files(
            "xhlulu/140k-real-and-fake-faces",
            path=str(out_dir),
            unzip=True,
            quiet=False,
        )
    except Exception as e:
        print(f"❌ Download failed: {e}")
        sys.exit(1)

    # Verify
    real_count = len(list((check_path / "real").glob("*.jpg")))
    fake_count = len(list((check_path / "fake").glob("*.jpg")))
    print()
    print(f"✅ Download complete!")
    print(f"   Train real: {real_count:,} images")
    print(f"   Train fake: {fake_count:,} images")
    print()
    print("▶  Now run:  python model/train.py")


if __name__ == "__main__":
    download()