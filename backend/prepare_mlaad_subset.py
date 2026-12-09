"""Fetch a small, licensed and provenance-tracked MLAAD-tiny subset.

English source groups are divided into train/dev. German groups, from three
different TTS systems, are held out for a language/attack transfer check.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests

REPO = "mueller91/MLAAD-tiny"
REVISION = "9143e5ea709575ebab6bec52840a1043aada7bb1"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "MLAAD-tiny-subset"
EN_MODELS = ["Cartesia.ai (Sonic-3)", "Chatterbox", "DeepGram", "Edge-TTS",
             "FireRedTTS-2.0", "FishTTS", "Higgs-Audio-V2", "Index-TTS-1.5"]
DE_MODELS = ["CaroTTS", "Kartoffelbox", "RVC"]
SEED = 20261115
thread_local = threading.local()


def session():
    if not hasattr(thread_local, "session"):
        thread_local.session = requests.Session()
    return thread_local.session


def tree(path: str) -> list[dict]:
    url = API + quote(path, safe="/") + "?recursive=true&limit=1000"
    items = []
    while url:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        items.extend(response.json())
        match = re.search(r'<([^>]+)>; rel="next"', response.headers.get("Link", ""))
        url = match.group(1) if match else None
    return items


def wav_map(path: str) -> dict[str, dict]:
    return {Path(item["path"]).name: item for item in tree(path)
            if item.get("path", "").lower().endswith(".wav")}


def fetch_file(row: dict, dest_root: Path = DEST) -> dict:
    rel = row["repo_path"]
    dest = dest_root / "audio" / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = row.get("lfs_sha256")
    if dest.is_file() and expected:
        existing = hashlib.sha256(dest.read_bytes()).hexdigest()
        if existing == expected:
            return {"path": rel, "bytes": dest.stat().st_size, "sha256": existing, "cached": True}
    url = RESOLVE + quote(rel, safe="/")
    response = session().get(url, timeout=(30, 120), stream=True)
    response.raise_for_status()
    sha = hashlib.sha256()
    temp = dest.with_suffix(dest.suffix + ".part")
    with temp.open("wb") as f:
        for chunk in response.iter_content(1024 * 256):
            if chunk:
                f.write(chunk)
                sha.update(chunk)
    response.close()
    if expected and sha.hexdigest() != expected:
        temp.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for {rel}")
    temp.replace(dest)
    return {"path": rel, "bytes": dest.stat().st_size, "sha256": sha.hexdigest()}


def split_groups(ids: list[str]) -> set[str]:
    groups = sorted(set(ids))
    random.Random(SEED).shuffle(groups)
    n_dev = max(1, round(len(groups) * 0.20))
    return set(groups[:n_dev])


def main(dest: Path | None = None, workers: int = 10):
    target_dest = dest or DEST
    target_dest.mkdir(parents=True, exist_ok=True)
    originals_en = wav_map("original/en")
    english_fake = []
    for model in EN_MODELS:
        fakes = wav_map(f"fake/en/{model}")
        matched = sorted(set(fakes) & set(originals_en))
        if len(matched) < 80:
            raise RuntimeError(f"Only {len(matched)} matched English source files for {model}")
        for name in matched:
            english_fake.append((model, name, fakes[name]))
    english_sources = sorted({name for _, name, _ in english_fake})
    dev_groups = split_groups(english_sources)

    rows = []
    requested: dict[str, dict] = {}
    for name in english_sources:
        split = "dev" if name in dev_groups else "train"
        original = originals_en[name]
        requested[original["path"]] = original
        rows.append({"path": original["path"], "label": 1, "split": split,
                     "language": "en", "system": "M-AILABS", "source_group": name})
    for model, name, item in english_fake:
        requested[item["path"]] = item
        rows.append({"path": item["path"], "label": 0,
                     "split": "dev" if name in dev_groups else "train",
                     "language": "en", "system": model, "source_group": name})

    originals_de = wav_map("original/de")
    german_fake = []
    for model in DE_MODELS:
        fakes = wav_map(f"fake/de/{model}")
        matched = sorted(set(fakes) & set(originals_de))
        if len(matched) < 50:
            raise RuntimeError(f"Only {len(matched)} matched German source files for {model}")
        german_fake.extend((model, name, fakes[name]) for name in matched)
    english_ids = set(english_sources)
    german_sources = sorted({name for _, name, _ in german_fake} - english_ids)
    german_set = set(german_sources)
    german_fake = [(model, name, item) for model, name, item in german_fake if name in german_set]
    for name in german_sources:
        item = originals_de[name]
        requested[item["path"]] = item
        rows.append({"path": item["path"], "label": 1, "split": "test",
                     "language": "de", "system": "M-AILABS", "source_group": name})
    for model, name, item in german_fake:
        requested[item["path"]] = item
        rows.append({"path": item["path"], "label": 0, "split": "test",
                     "language": "de", "system": model, "source_group": name})

    for relative, item in requested.items():
        item["repo_path"] = relative
        item["lfs_sha256"] = item.get("lfs", {}).get("oid")
    print(f"Downloading {len(requested)} audio files ({len(english_sources)} English groups; "
          f"{len(german_sources)} German held-out groups).", flush=True)
    failures = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_file, item, target_dest) for item in requested.values()]
        for future in as_completed(futures):
            try:
                future.result()
                done += 1
                if done % 50 == 0:
                    print(f"downloaded {done}/{len(futures)}", flush=True)
            except Exception as exc:
                failures.append(str(exc))
    if failures:
        raise RuntimeError("Download failures: " + " | ".join(failures[:5]))

    with (target_dest / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "language", "system", "source_group"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "path": str(Path("audio") / row["path"])})

    for path in ("README.md", "LICENSE", "NOTICE_NO_COMMERCIAL_USE.txt", "original/LICENSE"):
        response = requests.get(RESOLVE + quote(path, safe="/"), timeout=60)
        response.raise_for_status()
        target = "MLAAD-original-LICENSE.txt" if path == "original/LICENSE" else path
        (target_dest / target).write_bytes(response.content)
    metadata_dir = target_dest / "metadata"
    metadata_dir.mkdir(exist_ok=True)
    for language, models in (("en", EN_MODELS), ("de", DE_MODELS)):
        for model in models:
            path = f"fake/{language}/{model}/meta.csv"
            response = requests.get(RESOLVE + quote(path, safe="/"), timeout=60)
            response.raise_for_status()
            slug = re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_").lower()
            (metadata_dir / f"{language}_{slug}.csv").write_bytes(response.content)

    from collections import Counter
    counts = Counter((r["split"], r["language"], r["label"]) for r in rows)
    summary = {"dataset": REPO, "revision": REVISION, "license": "CC BY-NC 4.0 for spoof; M-AILABS license for bona fide",
               "seed": SEED, "systems_train": EN_MODELS, "systems_external_test": DE_MODELS,
               "rows": len(rows), "unique_audio": len(requested),
               "counts": {"|".join(map(str, k)): v for k, v in sorted(counts.items())},
               "sha256": {p: item["lfs_sha256"] for p, item in requested.items()}}
    (target_dest / "subset_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "sha256"}, indent=2))


def parse_args():
    ap = argparse.ArgumentParser(description="Download and verify the curated MLAAD-tiny subset.")
    ap.add_argument("--dest", type=Path, default=DEST, help="Destination directory (default: data/MLAAD-tiny-subset).")
    ap.add_argument("--workers", type=int, default=10, help="Concurrent download worker count (default: 10).")
    return ap.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    main(dest=cli_args.dest, workers=max(1, cli_args.workers))
