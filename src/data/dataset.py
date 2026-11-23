
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset


BLANK_IDX = 0
IMAGE_HEIGHT = 64


def normalize_text(text):
    """
    Normalisasi Unicode NFC.
    Kapitalisasi, tanda baca, dan ejaan tetap dipertahankan.
    """
    return unicodedata.normalize("NFC", str(text)).strip()


class CharacterEncoder:
    """
    Indeks 0 digunakan khusus untuk CTC blank.
    Karakter lainnya dimulai dari indeks 1.
    """

    def __init__(self, characters):
        characters = sorted(set(characters))

        if not characters:
            raise ValueError("Vocabulary karakter kosong.")

        self.characters = characters
        self.char_to_idx = {
            char: idx + 1
            for idx, char in enumerate(characters)
        }

        self.idx_to_char = {
            idx + 1: char
            for idx, char in enumerate(characters)
        }

        self.blank_idx = BLANK_IDX

    @property
    def num_classes(self):
        return len(self.characters) + 1

    @classmethod
    def from_texts(cls, texts):
        normalized = [normalize_text(t) for t in texts]
        characters = set("".join(normalized))
        return cls(characters)

    def encode(self, text):
        text = normalize_text(text)

        unknown = sorted(set(text) - set(self.char_to_idx))

        if unknown:
            raise ValueError(
                f"Karakter belum tersedia dalam vocabulary: {unknown}"
            )

        return [
            self.char_to_idx[char]
            for char in text
        ]

    def decode(self, indices):
        return "".join(
            self.idx_to_char[int(idx)]
            for idx in indices
            if int(idx) in self.idx_to_char
        )


def resolve_image_path(image_path, project_root=None):
    root = Path(project_root or Path.cwd())
    path = Path(str(image_path))

    if path.is_absolute():
        return path

    return root / path


def load_and_resize_image(image_path, image_height=IMAGE_HEIGHT):
    """
    Mengubah gambar menjadi grayscale dengan tinggi tetap.

    Rasio aspek dipertahankan.
    Lebar dibuat kelipatan 4 untuk CRNN.
    Latar belakang padding berwarna putih.
    """

    path = Path(image_path)

    with Image.open(path) as img:
        img = img.convert("L")

        original_width, original_height = img.size

        if original_height <= 0 or original_width <= 0:
            raise ValueError(f"Ukuran gambar tidak valid: {path}")

        resized_width = round(
            original_width * image_height / original_height
        )

        resized_width = max(4, resized_width)

        aligned_width = (
            (resized_width + 3) // 4
        ) * 4

        img = img.resize(
            (resized_width, image_height),
            Image.Resampling.LANCZOS
        )

        canvas = Image.new(
            "L",
            (aligned_width, image_height),
            color=255
        )

        canvas.paste(img, (0, 0))

        array = np.asarray(
            canvas,
            dtype=np.float32
        ) / 255.0

    tensor = torch.from_numpy(array).unsqueeze(0)

    return tensor, aligned_width


class HandwritingDataset(Dataset):

    def __init__(
        self,
        csv_path,
        encoder,
        project_root=None,
        image_height=IMAGE_HEIGHT
    ):

        self.csv_path = Path(csv_path)
        self.project_root = Path(project_root or Path.cwd())
        self.encoder = encoder
        self.image_height = image_height

        if not self.csv_path.is_file():
            raise FileNotFoundError(self.csv_path)

        self.df = pd.read_csv(
            self.csv_path,
            encoding="utf-8-sig"
        )

        required = [
            "image_path",
            "transcription",
            "line_id",
            "source_page"
        ]

        missing = [
            col for col in required
            if col not in self.df.columns
        ]

        if missing:
            raise ValueError(
                f"Kolom CSV tidak tersedia: {missing}"
            )

        if "status" in self.df.columns:
            invalid = self.df[
                self.df["status"] != "verified"
            ]

            if len(invalid):
                raise ValueError(
                    "Dataset hanya boleh berisi status verified."
                )

        self.df["transcription"] = (
            self.df["transcription"]
            .map(normalize_text)
        )

        if (self.df["transcription"] == "").any():
            raise ValueError(
                "Ditemukan transkripsi kosong."
            )

        # Validasi seluruh path sebelum training.
        for _, row in self.df.iterrows():

            image_path = resolve_image_path(
                row["image_path"],
                self.project_root
            )

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = resolve_image_path(
            row["image_path"],
            self.project_root
        )

        image, image_width = load_and_resize_image(
            image_path,
            self.image_height
        )

        text = row["transcription"]

        target = torch.tensor(
            self.encoder.encode(text),
            dtype=torch.long
        )

        return {
            "image": image,
            "width": image_width,
            "target": target,
            "text": text,
            "line_id": str(row["line_id"]),
            "source_page": str(row["source_page"]),
        }


def handwriting_collate(batch):

    batch_size = len(batch)

    height = batch[0]["image"].shape[1]

    max_width = max(
        item["width"] for item in batch
    )

    # White padding = 1.0
    images = torch.ones(
        (batch_size, 1, height, max_width),
        dtype=torch.float32
    )

    input_widths = []
    targets = []
    target_lengths = []

    texts = []
    line_ids = []
    source_pages = []

    for i, item in enumerate(batch):

        width = item["width"]

        images[i, :, :, :width] = item["image"]

        input_widths.append(width)

        targets.append(item["target"])

        target_lengths.append(
            len(item["target"])
        )

        texts.append(item["text"])
        line_ids.append(item["line_id"])
        source_pages.append(item["source_page"])

    return {
        "images": images,
        "targets": torch.cat(targets),
        "target_lengths": torch.tensor(
            target_lengths,
            dtype=torch.long
        ),
        "input_widths": torch.tensor(
            input_widths,
            dtype=torch.long
        ),
        "texts": texts,
        "line_ids": line_ids,
        "source_pages": source_pages,
    }
