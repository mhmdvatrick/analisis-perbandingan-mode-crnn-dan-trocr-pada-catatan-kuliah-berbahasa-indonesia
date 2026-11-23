
"""
HTR Pilot Dataset Preparation
CRNN vs TrOCR
Dataset: 281 crop, menggunakan status verified.

Split dilakukan berdasarkan halaman sumber (source_page)
untuk mencegah data leakage.
"""

from pathlib import Path
import json
import re
import sys
import pandas as pd
from PIL import Image, UnidentifiedImageError


# =====================================================
# 1. KONFIGURASI
# =====================================================

ROOT = Path.cwd()

CSV_PATH = ROOT / "data" / "annotations" / "manual_lines_pilot.csv"

OUTPUT_DIR = ROOT / "data" / "splits"

MANIFEST_PATH = ROOT / "outputs" / "pilot_split_manifest.json"

IMAGE_DIR = ROOT / "data" / "processed" / "manual_lines"


# Pembagian berdasarkan halaman sumber.
# Jangan membagi baris dari halaman yang sama ke split berbeda.

PAGE_SPLIT = {
    "train": [
        "catatan_2.jpg",
        "catatan_4.jpg",
        "catatan_5.jpg",
        "catatan_7.jpg",
        "catatan_10.jpg",
        "catatan_11.jpg",
        "catatan_12.jpg",
    ],

    "validation": [
        "catatan_3.jpg",
        "catatan_9.jpg",
    ],

    "test": [
        "catatan_1.jpg",
        "catatan_6.jpg",
    ],
}


# =====================================================
# 2. FUNGSI RESOLUSI IMAGE PATH
# =====================================================

def resolve_image_path(image_path: str):
    """
    Mencari gambar berdasarkan image_path.
    Mendukung path relatif dan absolut.
    """

    raw = str(image_path).strip()

    if not raw:
        return None

    original = Path(raw)

    candidates = []

    # Path absolut jika masih tersedia.
    if original.is_absolute():
        candidates.append(original)

    # Path relatif terhadap root project.
    else:
        candidates.append(ROOT / original)

    # Fallback berdasarkan nama file.
    filename = original.name

    candidates.extend([
        IMAGE_DIR / filename,
        ROOT / "data" / "processed" / filename,
    ])

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None


# =====================================================
# 3. VALIDASI STRUKTUR DATASET
# =====================================================

def load_and_validate():

    print("\n" + "=" * 55)
    print("HTR PILOT DATASET PREPARATION")
    print("=" * 55)

    if not CSV_PATH.is_file():
        raise FileNotFoundError(
            f"CSV tidak ditemukan: {CSV_PATH}"
        )

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(
            f"Folder gambar tidak ditemukan: {IMAGE_DIR}"
        )

    df = pd.read_csv(
        CSV_PATH,
        encoding="utf-8-sig"
    )

    required_columns = [
        "line_id",
        "source_page",
        "image_path",
        "transcription",
        "status",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom CSV tidak ditemukan: {missing_columns}"
        )

    print(f"\nTotal data CSV: {len(df)}")

    # Normalisasi status.
    df["status"] = (
        df["status"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Pemeriksaan duplikasi ID.
    duplicated_ids = df["line_id"].duplicated().sum()

    if duplicated_ids:
        raise ValueError(
            f"Ditemukan {duplicated_ids} line_id duplikat."
        )

    # Pemeriksaan gambar.
    missing_images = []
    unreadable_images = []

    for index, row in df.iterrows():

        resolved = resolve_image_path(
            row["image_path"]
        )

        if resolved is None:
            missing_images.append(row["image_path"])
            continue

        # Pastikan file gambar benar-benar dapat dibaca.
        try:
            with Image.open(resolved) as image:
                image.verify()

        except (OSError, ValueError, UnidentifiedImageError):
            unreadable_images.append(row["image_path"])
            continue

        # Simpan path relatif agar proyek mudah dipindahkan.
        try:
            relative_path = resolved.relative_to(ROOT)
            df.at[index, "image_path"] = relative_path.as_posix()

        except ValueError:
            df.at[index, "image_path"] = str(resolved)

    if missing_images:
        print("\nGambar tidak ditemukan:")

        for path in missing_images[:10]:
            print("-", path)

        raise FileNotFoundError(
            f"Total {len(missing_images)} gambar hilang."
        )

    if unreadable_images:
        print("\nGambar tidak dapat dibaca:")

        for path in unreadable_images[:10]:
            print("-", path)

        raise ValueError(
            f"Total {len(unreadable_images)} gambar rusak/tidak terbaca."
        )

    print(f"Missing images: {len(missing_images)}")
    print(f"Unreadable images: {len(unreadable_images)}")

    return df


# =====================================================
# 4. FILTER VERIFIED
# =====================================================

def filter_verified(df):

    verified = df[
        df["status"] == "verified"
    ].copy()

    verified["transcription"] = (
        verified["transcription"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    empty_transcriptions = verified[
        verified["transcription"] == ""
    ]

    if len(empty_transcriptions):
        raise ValueError(
            f"Ditemukan {len(empty_transcriptions)} "
            "transkripsi kosong dengan status verified."
        )

    if verified.empty:
        raise ValueError(
            "Tidak ada data verified untuk eksperimen."
        )

    print("\n=== STATUS DATASET ===")

    print(df["status"].value_counts().to_string())

    print(f"\nTotal verified: {len(verified)}")
    print(f"Needs review: {(df['status'] == 'needs_review').sum()}")
    print(
        "Pending: "
        f"{(df['status'] == 'pending_transcription').sum()}"
    )

    return verified


# =====================================================
# 5. PEMBAGIAN BERDASARKAN HALAMAN
# =====================================================

def create_splits(verified):

    page_to_split = {}

    for split_name, pages in PAGE_SPLIT.items():

        for page in pages:

            if page in page_to_split:
                raise ValueError(
                    f"Halaman {page} masuk lebih dari satu split."
                )

            page_to_split[page] = split_name

    # Pastikan semua halaman verified terdaftar.
    actual_pages = set(
        verified["source_page"].astype(str)
    )

    configured_pages = set(page_to_split.keys())

    unknown_pages = actual_pages - configured_pages

    if unknown_pages:
        raise ValueError(
            "Ada halaman verified yang belum dimasukkan "
            f"ke konfigurasi split: {sorted(unknown_pages)}"
        )

    verified = verified.copy()

    verified["split"] = verified["source_page"].map(
        page_to_split
    )

    if verified["split"].isna().any():
        raise ValueError("Ada data yang belum mendapatkan split.")

    # Pastikan halaman tidak bocor antar-split.
    split_sets = {}

    for split_name in PAGE_SPLIT:
        split_sets[split_name] = set(
            verified.loc[
                verified["split"] == split_name,
                "source_page"
            ]
        )

    names = list(split_sets.keys())

    for i in range(len(names)):
        for j in range(i + 1, len(names)):

            overlap = (
                split_sets[names[i]]
                & split_sets[names[j]]
            )

            if overlap:
                raise ValueError(
                    f"Data leakage: {overlap}"
                )

    return verified


# =====================================================
# 6. SIMPAN CSV DAN MANIFEST
# =====================================================

def save_outputs(df, verified):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Membuat CSV masing-masing split.
    for split_name in ["train", "validation", "test"]:

        split_data = verified[
            verified["split"] == split_name
        ].copy()

        output_file = (
            OUTPUT_DIR / f"pilot_{split_name}.csv"
        )

        split_data.to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"{split_name.upper():12s}: "
            f"{len(split_data):3d} samples "
            f"-> {output_file}"
        )

    # CSV gabungan seluruh split.
    verified.to_csv(
        OUTPUT_DIR / "pilot_all_splits.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Statistik per halaman.
    page_counts = (
        verified.groupby(["split", "source_page"])
        .size()
        .to_dict()
    )

    page_summary = {
        f"{split}:{page}": int(count)
        for (split, page), count in page_counts.items()
    }

    manifest = {
        "experiment": "HTR Pilot CRNN vs TrOCR",
        "dataset_csv": str(
            CSV_PATH.relative_to(ROOT)
        ),
        "total_original_samples": int(len(df)),
        "verified_samples": int(len(verified)),
        "excluded_samples": int(len(df) - len(verified)),
        "split_method": "source_page_grouped",
        "page_split": PAGE_SPLIT,
        "sample_counts": {
            split: int(
                (verified["split"] == split).sum()
            )
            for split in PAGE_SPLIT
        },
        "page_summary": page_summary,
        "random_seed": None,
        "note": (
            "Fixed page-based pilot split. "
            "No random sample-level splitting."
        ),
    }

    with MANIFEST_PATH.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            manifest,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nManifest berhasil dibuat:")
    print(MANIFEST_PATH)


# =====================================================
# 7. MAIN
# =====================================================

def main():

    try:

        df = load_and_validate()

        verified = filter_verified(df)

        verified = create_splits(verified)

        print("\n=== HASIL PEMBAGIAN DATASET ===")

        save_outputs(df, verified)

        print("\n" + "=" * 55)
        print("DATASET PILOT BERHASIL DISIAPKAN!")
        print("=" * 55)

        print(
            f"Total verified: {len(verified)}"
        )

        print(
            f"Train: {(verified['split'] == 'train').sum()}"
        )

        print(
            f"Validation: {(verified['split'] == 'validation').sum()}"
        )

        print(
            f"Test: {(verified['split'] == 'test').sum()}"
        )

        print("\nTidak ditemukan data leakage antar-halaman.")

    except Exception as error:

        print("\n[ERROR]")
        print(error)

        sys.exit(1)


if __name__ == "__main__":
    main()
