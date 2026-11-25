"""Download and prepare the Construction-PPE dataset."""

import argparse
import csv
import json
import random
import shutil
import ssl
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import imagehash
import matplotlib
import numpy as np
import yaml
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATASET_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/" "construction-ppe.zip"
)
CLASS_NAMES = (
    "helmet",
    "gloves",
    "vest",
    "boots",
    "goggles",
    "Person",
    "no_helmet",
    "no_goggle",
    "no_gloves",
    "no_boots",
    "forklift",
    "no_vest",
)
RARE_CLASS_PRIORITY = (7, 10, 11, 4)
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png"}
CHUNK_SIZE = 1024 * 1024


def _ssl_context() -> ssl.SSLContext:
    """Use the host trust store on Windows while retaining TLS verification."""
    context = ssl.create_default_context()
    if sys.platform == "win32":
        certificates = ssl.enum_certificates("ROOT")
        trusted_roots = [
            ssl.DER_cert_to_PEM_cert(certificate)
            for certificate, encoding, trust in certificates
            if encoding == "x509_asn" and trust
        ]
        if trusted_roots:
            context.load_verify_locations(cadata="".join(trusted_roots))
    return context


def _show_progress(downloaded: int, total: int | None) -> None:
    """Display a simple byte-based download progress bar."""
    if total:
        width = 30
        complete = min(width, int(width * downloaded / total))
        bar = f"[{'=' * complete}{' ' * (width - complete)}]"
        message = f"\r{bar} {downloaded / total:.0%}"
    else:
        message = f"\rDownloaded {downloaded / (1024 * 1024):.1f} MB"
    print(message, end="", file=sys.stderr, flush=True)


def _dataset_is_present(dataset_dir: Path) -> bool:
    """Check that the extracted archive has its expected dataset structure."""
    return all(
        path.exists()
        for path in (
            dataset_dir / "data.yaml",
            dataset_dir / "images" / "train",
            dataset_dir / "images" / "val",
            dataset_dir / "labels" / "train",
            dataset_dir / "labels" / "val",
        )
    )


def download_dataset(out_dir: Path) -> Path:
    """Download and extract the source archive unless the dataset is present."""
    out_dir = out_dir.resolve()
    dataset_dir = out_dir / "construction-ppe"
    if _dataset_is_present(dataset_dir):
        print(f"Dataset already present: {dataset_dir}")
        return dataset_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / "construction-ppe.zip"
    partial_path = out_dir / "construction-ppe.zip.part"
    request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "PPE-Compliance-Detector"})
    try:
        with (
            urllib.request.urlopen(request, context=_ssl_context()) as response,
            partial_path.open("wb") as archive_file,
        ):
            total_header = response.headers.get("Content-Length")
            total = int(total_header) if total_header else None
            downloaded = 0
            while chunk := response.read(CHUNK_SIZE):
                archive_file.write(chunk)
                downloaded += len(chunk)
                _show_progress(downloaded, total)
        if downloaded == 0:
            raise RuntimeError("The dataset download returned an empty file")
        print(file=sys.stderr)
        partial_path.replace(archive_path)
    except Exception:
        partial_path.unlink(missing_ok=True)
        raise

    destination = out_dir.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            member_path = (out_dir / member.filename).resolve()
            if destination not in member_path.parents and member_path != destination:
                raise ValueError(f"Unsafe dataset archive path: {member.filename}")
        archive.extractall(out_dir)

    if not _dataset_is_present(dataset_dir):
        raise FileNotFoundError(
            f"Dataset archive did not contain the expected files: {dataset_dir}"
        )
    return dataset_dir


def _load_params(params_path: Path) -> dict[str, Any]:
    """Read data and rare-class settings from the project params file."""
    with params_path.open(encoding="utf-8") as file:
        params = yaml.safe_load(file)
    if not isinstance(params, dict) or not isinstance(params.get("data"), dict):
        raise ValueError(f"Missing data settings in {params_path}")
    return params


def _image_files(directory: Path) -> list[Path]:
    """Return supported image files in stable filename order."""
    return sorted(
        (path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.name.lower(),
    )


def _read_label(label_path: Path) -> list[int]:
    """Read class IDs from YOLO label rows and reject malformed annotations."""
    if not label_path.exists():
        return []
    class_ids = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        try:
            class_id = int(fields[0])
        except ValueError as error:
            raise ValueError(f"Invalid class ID in {label_path}:{line_number}") from error
        if not 0 <= class_id < len(CLASS_NAMES):
            raise ValueError(f"Class ID {class_id} outside expected range in {label_path}")
        class_ids.append(class_id)
    return class_ids


def _load_split(images_dir: Path, labels_dir: Path, split: str) -> list[dict[str, Any]]:
    """Load image-label pairs and annotation class IDs for one source split."""
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {split} images or labels under {images_dir.parent.parent}"
        )
    records = []
    for image_path in _image_files(images_dir):
        label_path = labels_dir / f"{image_path.stem}.txt"
        records.append(
            {
                "name": image_path.name,
                "image": image_path,
                "label": label_path,
                "split": split,
                "class_ids": _read_label(label_path),
            }
        )
    if not records:
        raise ValueError(f"No supported {split} images found in {images_dir}")
    return records


def _image_hash(image_path: Path) -> int:
    """Compute a perceptual hash for an image."""
    with Image.open(image_path) as image:
        return int(str(imagehash.phash(image)), 16)


def _find_near_duplicates(
    records: list[dict[str, Any]], threshold: int
) -> tuple[list[dict[str, Any]], set[str]]:
    """Report all close hash pairs and find train images that duplicate validation."""
    hashes = [_image_hash(record["image"]) for record in records]
    pairs = []
    train_duplicates = set()
    for left_index, left in enumerate(records):
        for right_index in range(left_index + 1, len(records)):
            right = records[right_index]
            distance = (hashes[left_index] ^ hashes[right_index]).bit_count()
            if distance <= threshold:
                pairs.append(
                    {
                        "image_a": left["image"].as_posix(),
                        "split_a": left["split"],
                        "image_b": right["image"].as_posix(),
                        "split_b": right["split"],
                        "hamming_distance": distance,
                    }
                )
                if left["split"] == "train" and right["split"] == "val":
                    train_duplicates.add(left["name"])
                elif left["split"] == "val" and right["split"] == "train":
                    train_duplicates.add(right["name"])
    return pairs, train_duplicates


def _test_split(
    train_records: list[dict[str, Any]], test_size: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Allocate an exact-size test split while approximately stratifying rare classes."""
    if test_size < 0 or test_size >= len(train_records):
        raise ValueError("test_size must be non-negative and smaller than the train split")

    strata: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in train_records:
        present = set(record["class_ids"])
        stratum = next((class_id for class_id in RARE_CLASS_PRIORITY if class_id in present), -1)
        strata[stratum].append(record)

    allocations = {}
    remainders = []
    for stratum, records in strata.items():
        exact = len(records) * test_size / len(train_records)
        allocations[stratum] = int(exact)
        remainders.append((exact - int(exact), stratum))

    unallocated = test_size - sum(allocations.values())
    for _, stratum in sorted(remainders, key=lambda item: (-item[0], item[1]))[:unallocated]:
        allocations[stratum] += 1

    rng = random.Random(seed)
    test_records = []
    remaining_train = []
    for stratum in sorted(strata):
        records = strata[stratum]
        rng.shuffle(records)
        amount = allocations[stratum]
        for record in records[:amount]:
            record["split"] = "test"
        test_records.extend(records[:amount])
        remaining_train.extend(records[amount:])
    return remaining_train, test_records


def _copy_processed_record(record: dict[str, Any], out_dir: Path, max_side: int) -> None:
    """Resize and copy an image and its matching YOLO label."""
    image = cv2.imdecode(np.fromfile(record["image"], dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {record['image']}")
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

    split = record["split"]
    image_out = out_dir / "images" / split / record["name"]
    label_out = out_dir / "labels" / split / f"{Path(record['name']).stem}.txt"
    image_out.parent.mkdir(parents=True, exist_ok=True)
    label_out.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(image_out.suffix, resized)
    if not success:
        raise ValueError(f"Could not encode resized image: {record['image']}")
    encoded.tofile(image_out)
    if record["label"].exists():
        shutil.copy2(record["label"], label_out)
    else:
        label_out.write_text("", encoding="utf-8")


def _write_dataset_yaml(
    out_dir: Path,
    file_name: str = "dataset.yaml",
    train_path: str = "images/train",
) -> None:
    """Write a relocatable Ultralytics dataset configuration."""
    config = {
        "path": "data/processed",
        "train": train_path,
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": list(CLASS_NAMES),
    }
    (out_dir / file_name).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def _write_distribution(
    records_by_split: dict[str, list[dict[str, Any]]], project_dir: Path
) -> dict[str, dict[str, int]]:
    """Write split-level class histograms and a grouped bar chart."""
    reports_dir = project_dir / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    totals: dict[str, dict[str, int]] = {}
    rows = []
    splits = ("train", "val", "test")
    for split in splits:
        records = records_by_split[split]
        counts: Counter[int] = Counter()
        image_counts: Counter[int] = Counter()
        for record in records:
            counts.update(record["class_ids"])
            image_counts.update(set(record["class_ids"]))
        totals[split] = {
            "images": len(records),
            "boxes": sum(counts.values()),
        }
        for class_id, class_name in enumerate(CLASS_NAMES):
            rows.append(
                {
                    "split": split,
                    "class_id": class_id,
                    "class_name": class_name,
                    "box_count": counts[class_id],
                    "image_count": image_counts[class_id],
                }
            )

    distribution_path = reports_dir / "class_distribution.csv"
    with distribution_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    figure, axis = plt.subplots(figsize=(14, 6))
    positions = np.arange(len(CLASS_NAMES))
    bar_width = 0.25
    for index, split in enumerate(splits):
        split_counts = [
            next(
                row["box_count"]
                for row in rows
                if row["split"] == split and row["class_id"] == class_id
            )
            for class_id in range(len(CLASS_NAMES))
        ]
        axis.bar(
            positions + (index - 1) * bar_width,
            split_counts,
            bar_width,
            label=split,
        )
    axis.set_xticks(positions, CLASS_NAMES, rotation=35, ha="right")
    axis.set_ylabel("Bounding boxes")
    axis.set_title("Class box counts by split")
    axis.legend()
    figure.tight_layout()
    figure.savefig(figures_dir / "class_distribution.png")
    plt.close(figure)
    return totals


def prepare_dataset(
    raw_dir: Path,
    out_dir: Path,
    params_path: Path = ROOT / "params.yaml",
) -> dict[str, Any]:
    """Prepare deduplicated and stratified data, reports, and dataset manifests."""
    raw_dir = raw_dir.resolve()
    out_dir = out_dir.resolve()
    params = _load_params(params_path)
    data_params = params["data"]
    seed = int(data_params["seed"])
    test_size = int(data_params["test_size"])
    max_side = int(data_params.get("max_side", 640))
    duplicate_threshold = int(data_params.get("phash_threshold", 4))
    if max_side <= 0 or duplicate_threshold < 0:
        raise ValueError("max_side must be positive and phash_threshold non-negative")

    dataset_dir = raw_dir / "construction-ppe"
    train_records = _load_split(
        dataset_dir / "images" / "train",
        dataset_dir / "labels" / "train",
        "train",
    )
    val_records = _load_split(
        dataset_dir / "images" / "val",
        dataset_dir / "labels" / "val",
        "val",
    )
    duplicates, train_duplicates = _find_near_duplicates(
        train_records + val_records, duplicate_threshold
    )
    train_records = [record for record in train_records if record["name"] not in train_duplicates]
    if test_size >= len(train_records):
        raise ValueError("test_size must be smaller than the deduplicated train split")
    train_records, test_records = _test_split(train_records, test_size, seed)
    records_by_split = {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }
    for record in train_records + val_records + test_records:
        _copy_processed_record(record, out_dir, max_side)

    _write_dataset_yaml(out_dir)
    rare_boost = params.get("rare_boost", {})
    oversample_factor = int(rare_boost.get("oversample_factor", 1))
    if oversample_factor < 1:
        raise ValueError("rare_boost.oversample_factor must be at least one")
    train_list = []
    for record in train_records:
        relative_image = Path("images") / "train" / record["name"]
        repeats = (
            oversample_factor if set(record["class_ids"]).intersection(RARE_CLASS_PRIORITY) else 1
        )
        train_list.extend([relative_image.as_posix()] * repeats)
    (out_dir / "train_oversampled.txt").write_text(
        "".join(f"{image_path}\n" for image_path in train_list),
        encoding="utf-8",
    )
    _write_dataset_yaml(
        out_dir,
        file_name="dataset_oversampled.yaml",
        train_path="train_oversampled.txt",
    )

    project_dir = raw_dir.parent.parent
    distribution = _write_distribution(records_by_split, project_dir)
    reports_dir = project_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    duplicate_report = {
        "threshold": duplicate_threshold,
        "pairs": duplicates,
        "train_images_removed": sorted(train_duplicates),
    }
    (reports_dir / "duplicates.json").write_text(
        json.dumps(duplicate_report, indent=2), encoding="utf-8"
    )
    summary = {
        "images_per_split": {split: values["images"] for split, values in distribution.items()},
        "boxes_per_split": {split: values["boxes"] for split, values in distribution.items()},
        "duplicates_removed": len(train_duplicates),
        "seed": seed,
    }
    (reports_dir / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build the dataset CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    download_parser = subparsers.add_parser("download", help="download and extract dataset")
    download_parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    prepare_parser = subparsers.add_parser("prepare", help="deduplicate and prepare dataset")
    prepare_parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    prepare_parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    prepare_parser.add_argument("--params", type=Path, default=ROOT / "params.yaml")
    return parser


def main() -> None:
    """Run the selected dataset command."""
    args = build_parser().parse_args()
    if args.command == "download":
        download_dataset(args.out)
        return
    summary = prepare_dataset(args.raw, args.out, args.params)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
