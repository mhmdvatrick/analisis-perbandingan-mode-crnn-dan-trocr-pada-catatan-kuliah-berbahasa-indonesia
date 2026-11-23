
import sys
import json
import string
import unicodedata
from pathlib import Path

import pandas as pd

# =====================================================
# PROJECT CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import (
    CharacterEncoder,
    load_and_resize_image,
    resolve_image_path,
)

from src.utils.decoding import minimum_ctc_timesteps


SPLIT_DIR = ROOT / "data" / "splits"
OUTPUT_DIR = ROOT / "configs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": SPLIT_DIR / "pilot_train.csv",
    "validation": SPLIT_DIR / "pilot_validation.csv",
    "test": SPLIT_DIR / "pilot_test.csv",
}


# =====================================================
# FIXED CHARACTER VOCABULARY
# =====================================================


def create_fixed_encoder():

    import string

    # Alfabet Latin, angka, tanda baca ASCII,
    # spasi, dan superscript 2 yang ditemukan
    # dalam transkripsi dataset pilot.
    fixed_chars = set(
        string.ascii_letters
        + string.digits
        + string.punctuation
        + " ²"
    )

    encoder = CharacterEncoder(
        sorted(fixed_chars)
    )

    return encoder


# =====================================================
# LOAD AND VALIDATE SPLITS
# =====================================================

def load_splits():

    data = {}

    print("=" * 60)
    print("HTR PILOT - CTC PREFLIGHT CHECK")
    print("=" * 60)

    for split_name, csv_path in SPLITS.items():

        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Split tidak ditemukan: {csv_path}"
            )

        df = pd.read_csv(
            csv_path,
            encoding="utf-8-sig"
        )

        if df.empty:
            raise ValueError(
                f"Dataset {split_name} kosong."
            )

        required_columns = [
            "line_id",
            "source_page",
            "image_path",
            "transcription",
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Kolom hilang pada {split_name}: "
                f"{missing_columns}"
            )

        data[split_name] = df

        print(
            f"{split_name}: {len(df)} samples"
        )

    return data


# =====================================================
# VALIDATE CHARACTER VOCABULARY
# =====================================================

def validate_vocabulary(data, encoder):

    unsupported = set()

    all_texts = []

    for df in data.values():

        texts = (
            df["transcription"]
            .fillna("")
            .astype(str)
        )

        all_texts.extend(texts.tolist())

    for text in all_texts:

        normalized = unicodedata.normalize(
            "NFC",
            text
        ).strip()

        unknown = (
            set(normalized)
            - set(encoder.char_to_idx)
        )

        unsupported.update(unknown)

    if unsupported:

        raise ValueError(
            "Karakter belum didukung vocabulary: "
            + repr(sorted(unsupported))
        )

    print(
        "\nKarakter vocabulary:",
        len(encoder.characters)
    )

    print(
        "Jumlah kelas termasuk CTC blank:",
        encoder.num_classes
    )


# =====================================================
# SAVE CHARACTER MAPPING
# =====================================================

def save_character_mapping(encoder):

    charset_path = (
        OUTPUT_DIR / "pilot_charset.json"
    )

    charset = {
        "blank_index": 0,
        "num_classes": encoder.num_classes,
        "characters": encoder.characters,
        "char_to_idx": encoder.char_to_idx,
        "idx_to_char": {
            str(k): v
            for k, v in encoder.idx_to_char.items()
        },
        "unicode_normalization": "NFC",
        "case_sensitive": True,
        "vocabulary_source": "fixed_latin_character_set",
    }

    with charset_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            charset,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(
        "\nCharacter mapping:",
        charset_path
    )


# =====================================================
# CTC TIMESTEP VALIDATION
# =====================================================

def validate_ctc(data, encoder):

    violations = []

    print("\n=== CTC TIMESTEP VALIDATION ===")

    for split_name, df in data.items():

        checked = 0
        max_text_length = 0
        max_timesteps = 0

        for _, row in df.iterrows():

            text = unicodedata.normalize(
                "NFC",
                str(row["transcription"])
            ).strip()

            if not text:
                raise ValueError(
                    f"Transkripsi kosong: {row['line_id']}"
                )

            target = encoder.encode(text)

            required_steps = minimum_ctc_timesteps(
                target
            )

            image_path = resolve_image_path(
                row["image_path"],
                ROOT
            )

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            # Verifikasi gambar dan ukuran input.
            image, width = load_and_resize_image(
                image_path,
                image_height=64
            )

            available_steps = width // 4

            max_text_length = max(
                max_text_length,
                len(target)
            )

            max_timesteps = max(
                max_timesteps,
                available_steps
            )

            if available_steps < required_steps:

                violations.append({
                    "split": split_name,
                    "line_id": str(row["line_id"]),
                    "text_length": len(target),
                    "required_steps": required_steps,
                    "available_steps": available_steps,
                })

            checked += 1

        print(
            f"{split_name}: {checked} diperiksa | "
            f"max text length={max_text_length} | "
            f"max timesteps={max_timesteps}"
        )

    if violations:

        print("\nSampel yang tidak memenuhi CTC:")

        for item in violations[:20]:
            print(item)

        raise ValueError(
            f"Ditemukan {len(violations)} sampel "
            "yang tidak memenuhi panjang minimum CTC."
        )

    print(
        "\nSemua sampel memenuhi syarat panjang CTC."
    )


# =====================================================
# MAIN
# =====================================================

def main():

    # 1. Load splits.
    data = load_splits()

    # 2. Build fixed vocabulary.
    encoder = create_fixed_encoder()

    # 3. Verify all characters are supported.
    validate_vocabulary(
        data,
        encoder
    )

    # 4. Save character mapping.
    save_character_mapping(
        encoder
    )

    # 5. Validate CTC lengths.
    validate_ctc(
        data,
        encoder
    )

    print("\n" + "=" * 60)
    print("CTC PREFLIGHT BERHASIL!")
    print("=" * 60)


if __name__ == "__main__":
    main()