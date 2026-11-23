from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
import unicodedata
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from transformers import Adafactor, TrOCRProcessor, VisionEncoderDecoderModel

ImageFile.LOAD_TRUNCATED_IMAGES = False

MODEL_NAME = "microsoft/trocr-base-handwritten"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_text(text: Any) -> str:
    return unicodedata.normalize("NFC", str(text)).strip()


def edit_distance(a: list | str, b: list | str) -> int:
    """Levenshtein distance with O(min(len(a), len(b))) memory."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + (item_a != item_b),
            ))
        previous = current
    return previous[-1]


def calculate_metrics(references: list[str], predictions: list[str]) -> tuple[float, float]:
    char_errors = 0
    char_total = 0
    word_errors = 0
    word_total = 0
    for ref, pred in zip(references, predictions):
        ref = normalize_text(ref)
        pred = normalize_text(pred)
        char_errors += edit_distance(ref, pred)
        char_total += len(ref)
        ref_words = ref.split()
        pred_words = pred.split()
        word_errors += edit_distance(ref_words, pred_words)
        word_total += len(ref_words)
    cer = char_errors / max(char_total, 1)
    wer = word_errors / max(word_total, 1)
    return cer, wer


def resolve_image_path(project_root: Path, raw_path: str) -> Path:
    normalized = str(raw_path).strip().replace("\\", os.sep).replace("/", os.sep)
    path = Path(normalized)
    if not path.is_absolute():
        path = project_root / path
    return path


def load_split(csv_path: Path, project_root: Path, split_name: str) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV {split_name} tidak ditemukan: {csv_path}\n"
            "Pastikan pilot split sudah dibuat dengan prepare_pilot_split.py."
        )

    df = pd.read_csv(csv_path)
    required = {"image_path", "transcription", "source_page"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"Kolom CSV {split_name} tidak lengkap: {sorted(missing_columns)}")

    if "status" in df.columns:
        statuses = set(df["status"].dropna().astype(str).str.strip())
        if statuses - {"verified"}:
            raise ValueError(
                f"CSV {split_name} berisi status selain verified: {statuses}. "
                "Pilot TrOCR hanya boleh memakai sampel verified."
            )

    df = df.copy()
    df["transcription"] = df["transcription"].apply(normalize_text)
    df["source_page"] = df["source_page"].astype(str).str.strip()
    if df["transcription"].eq("").any():
        bad = df.index[df["transcription"].eq("")].tolist()[:10]
        raise ValueError(f"Ada transkripsi kosong pada {split_name}, indeks: {bad}")

    if "line_id" not in df.columns:
        df["line_id"] = [f"{split_name}_{i}" for i in range(len(df))]

    resolved = []
    missing_images = []
    for _, row in df.iterrows():
        img_path = resolve_image_path(project_root, row["image_path"])
        resolved.append(str(img_path))
        if not img_path.is_file():
            missing_images.append(str(img_path))
    df["resolved_image_path"] = resolved

    if missing_images:
        preview = "\n".join(missing_images[:10])
        raise FileNotFoundError(
            f"Ditemukan {len(missing_images)} gambar yang tidak ada pada {split_name}.\n{preview}"
        )

    return df.reset_index(drop=True)


class HandwritingLineDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        path = Path(row["resolved_image_path"])
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.load()
        except Exception as exc:
            raise RuntimeError(f"Gagal membaca gambar: {path} ({exc})") from exc

        return {
            "image": image,
            "text": normalize_text(row["transcription"]),
            "line_id": str(row["line_id"]),
            "image_path": str(path),
        }


def make_collate_fn(processor: TrOCRProcessor):
    pad_token_id = processor.tokenizer.pad_token_id

    def collate_fn(items: list[dict[str, Any]]) -> dict[str, Any]:
        images = [item["image"] for item in items]
        texts = [item["text"] for item in items]
        pixel_values = processor(images=images, return_tensors="pt").pixel_values
        tokenized = processor.tokenizer(
            texts,
            padding=True,
            truncation=False,
            return_tensors="pt",
            add_special_tokens=True,
        )
        labels = tokenized.input_ids.clone()
        labels[labels == pad_token_id] = -100
        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "texts": texts,
            "line_ids": [item["line_id"] for item in items],
        }

    return collate_fn


def autocast_context(device: torch.device, use_amp: bool):
    enabled = bool(use_amp and device.type == "cuda")
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def train_one_epoch(
    model: VisionEncoderDecoderModel,
    loader: DataLoader,
    optimizer: Adafactor,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    accumulation_steps: int,
    trainable_params: list[torch.nn.Parameter],
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_batches = len(loader)

    for step, batch in enumerate(loader):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with autocast_context(device, use_amp):
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss

        if not torch.isfinite(loss):
            raise RuntimeError(f"Train loss tidak finite pada batch {step + 1}: {loss.item()}")

        # Normalize the final, possibly incomplete accumulation group correctly.
        group_start = (step // accumulation_steps) * accumulation_steps
        group_size = min(accumulation_steps, total_batches - group_start)
        scaler.scale(loss / group_size).backward()
        total_loss += float(loss.detach().item())

        is_update_step = ((step + 1) % accumulation_steps == 0) or (step + 1 == total_batches)
        if is_update_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if (step + 1) % 25 == 0 or step + 1 == total_batches:
            print(f"  Train batch {step + 1}/{total_batches} | loss {loss.item():.4f}", flush=True)

    return total_loss / max(total_batches, 1)


@torch.inference_mode()
def evaluate(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    max_new_tokens: int,
) -> tuple[float, float, float, list[dict[str, str]]]:
    model.eval()
    total_loss = 0.0
    references: list[str] = []
    predictions: list[str] = []
    prediction_rows: list[dict[str, str]] = []

    for batch_index, batch in enumerate(loader, start=1):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with autocast_context(device, use_amp):
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss
            generated_ids = model.generate(
                pixel_values=pixel_values,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
                use_cache=True,
            )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Validation loss tidak finite pada batch {batch_index}: {loss.item()}")

        decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)
        total_loss += float(loss.item())

        for line_id, ref, pred in zip(batch["line_ids"], batch["texts"], decoded):
            ref = normalize_text(ref)
            pred = normalize_text(pred)
            references.append(ref)
            predictions.append(pred)
            prediction_rows.append({"line_id": line_id, "reference": ref, "prediction": pred})

    cer, wer = calculate_metrics(references, predictions)
    return total_loss / max(len(loader), 1), cer, wer, prediction_rows


def save_plots(history_df: pd.DataFrame, output_dir: Path) -> None:
    if history_df.empty:
        return

    plt.figure(figsize=(10, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("TrOCR Training and Validation Loss")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "trocr_loss.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(history_df["epoch"], history_df["val_cer"] * 100, label="Validation CER (%)")
    plt.plot(history_df["epoch"], history_df["val_wer"] * 100, label="Validation WER (%)")
    plt.xlabel("Epoch")
    plt.ylabel("Error Rate (%)")
    plt.title("TrOCR Validation Error Metrics")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "trocr_validation_metrics.png", dpi=160)
    plt.close()


def save_best_model(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    output_dir: Path,
    metadata: dict[str, Any],
) -> None:
    best_dir = output_dir / "trocr_best"
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir, safe_serialization=True)
    processor.save_pretrained(best_dir)
    with (best_dir / "pilot_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning TrOCR untuk pilot HTR catatan kuliah Indonesia.")
    parser.add_argument("--train-csv", default="data/splits/pilot_train.csv")
    parser.add_argument("--val-csv", default="data/splits/pilot_validation.csv")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--freeze-encoder", action="store_true", help="Fallback jika full fine-tuning kehabisan VRAM.")
    parser.add_argument("--dry-run", action="store_true", help="Tes forward, backward, dan generate tanpa update bobot.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    train_csv = (project_root / args.train_csv).resolve()
    val_csv = (project_root / args.val_csv).resolve()
    output_models = project_root / "outputs" / "models"
    output_metrics = project_root / "outputs" / "metrics"
    output_models.mkdir(parents=True, exist_ok=True)
    output_metrics.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(device.type == "cuda" and not args.no_amp)

    print("=" * 64)
    print("TrOCR PILOT FINE-TUNING")
    print("=" * 64)
    print(f"Device       : {device}")
    print(f"Model        : {args.model_name}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"AMP FP16     : {use_amp}")
    print(f"Batch size   : {args.batch_size}")
    print(f"Accumulation : {args.grad_accumulation}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Freeze encoder: {args.freeze_encoder}")

    if device.type == "cuda":
        print(f"GPU          : {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()

    print("\nMemuat processor dan pretrained model...", flush=True)
    processor = TrOCRProcessor.from_pretrained(args.model_name)
    model = VisionEncoderDecoderModel.from_pretrained(args.model_name)

    # TrOCR uses the tokenizer's EOS token as decoder start for this checkpoint.
    model.config.decoder_start_token_id = processor.tokenizer.eos_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.eos_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.config.decoder.use_cache = False

    # Verify that no target is silently truncated by the tokenizer.
    train_df = load_split(train_csv, project_root, "train")
    val_df = load_split(val_csv, project_root, "validation")
    for split_name, df in (("train", train_df), ("validation", val_df)):
        too_long = []
        for _, row in df.iterrows():
            token_ids = processor.tokenizer(
                row["transcription"], add_special_tokens=True, truncation=False
            )["input_ids"]
            if len(token_ids) > args.max_target_length:
                too_long.append((row["line_id"], len(token_ids)))
        if too_long:
            raise ValueError(
                f"Ada target {split_name} melebihi max-target-length={args.max_target_length}: "
                f"{too_long[:10]}. Naikkan --max-target-length; jangan memotong transkripsi."
            )

    train_pages = set(train_df["source_page"])
    val_pages = set(val_df["source_page"])
    overlap = train_pages & val_pages
    if overlap:
        raise ValueError(f"Page leakage ditemukan antara train dan validation: {sorted(overlap)}")

    print("\nSPLIT INTEGRITY")
    print(f"Train      : {len(train_df)} sampel dari {len(train_pages)} halaman")
    print(f"Validation : {len(val_df)} sampel dari {len(val_pages)} halaman")
    print(f"Page overlap: {len(overlap)}")
    print("Test set tidak dibuka atau digunakan oleh script ini.")

    train_dataset = HandwritingLineDataset(train_df)
    val_dataset = HandwritingLineDataset(val_df)
    collate_fn = make_collate_fn(processor)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    if args.freeze_encoder:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False

    # Activation checkpointing reduces activation memory during full fine-tuning.
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()

    model.to(device)
    trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_count = sum(parameter.numel() for parameter in trainable_params)

    # Adafactor is chosen to reduce optimizer-state memory on a 6 GB GPU.
    optimizer = Adafactor(
        trainable_params,
        lr=args.learning_rate,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=1e-4,
        clip_threshold=1.0,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, threshold=1e-4, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"\nTotal parameters    : {total_params:,}")
    print(f"Trainable parameters: {trainable_count:,}")
    print(f"Train batches       : {len(train_loader)}")
    print(f"Validation batches  : {len(val_loader)}")
    print(f"Tokenizer vocab     : {len(processor.tokenizer):,}")

    if args.dry_run:
        print("\nTROCR DRY RUN")
        model.train()
        train_batch = next(iter(train_loader))
        pixel_values = train_batch["pixel_values"].to(device)
        labels = train_batch["labels"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, use_amp):
            output = model(pixel_values=pixel_values, labels=labels)
        print(f"Train pixel_values : {tuple(pixel_values.shape)}")
        print(f"Train labels       : {tuple(labels.shape)}")
        print(f"Train loss         : {output.loss.item():.6f}")
        scaler.scale(output.loss).backward()
        has_grad = any(p.grad is not None for p in trainable_params)
        optimizer.zero_grad(set_to_none=True)
        print(f"Backward gradient  : {'OK' if has_grad else 'TIDAK ADA'}")

        model.eval()
        val_batch = next(iter(val_loader))
        val_pixels = val_batch["pixel_values"].to(device)
        with torch.inference_mode(), autocast_context(device, use_amp):
            generated = model.generate(
                pixel_values=val_pixels,
                max_new_tokens=args.max_target_length,
                num_beams=1,
                do_sample=False,
                use_cache=True,
            )
        prediction = processor.batch_decode(generated, skip_special_tokens=True)[0]
        print(f"Validation reference: {val_batch['texts'][0]}")
        print(f"Validation predict : {normalize_text(prediction)}")
        print("DRY RUN BERHASIL. Belum ada optimizer.step(); bobot model tidak diperbarui.")
        return

    history: list[dict[str, Any]] = []
    best_cer = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history_path = output_metrics / "trocr_history.csv"
    best_predictions_path = output_metrics / "trocr_best_validation_predictions.csv"

    for epoch in range(1, args.epochs + 1):
        print("\n" + "-" * 64)
        print(f"EPOCH {epoch}/{args.epochs}")
        print("-" * 64)
        start_time = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            accumulation_steps=args.grad_accumulation,
            trainable_params=trainable_params,
        )
        val_loss, val_cer, val_wer, val_predictions = evaluate(
            model=model,
            processor=processor,
            loader=val_loader,
            device=device,
            use_amp=use_amp,
            max_new_tokens=args.max_target_length,
        )
        scheduler.step(val_cer)
        learning_rate = optimizer.param_groups[0]["lr"]
        epoch_seconds = time.time() - start_time
        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_cer": val_cer,
            "val_wer": val_wer,
            "learning_rate": learning_rate,
            "epoch_seconds": epoch_seconds,
            "peak_vram_mb": peak_vram_mb,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)

        print("\nHASIL EPOCH")
        print(f"Train Loss : {train_loss:.6f}")
        print(f"Val Loss   : {val_loss:.6f}")
        print(f"Val CER    : {val_cer * 100:.4f}%")
        print(f"Val WER    : {val_wer * 100:.4f}%")
        print(f"LR         : {learning_rate:.8f}")
        print(f"Waktu      : {epoch_seconds:.2f} detik")
        print(f"Peak VRAM  : {peak_vram_mb:.2f} MB")
        print("\nContoh prediksi validation:")
        for item in val_predictions[:3]:
            print(f"ID  : {item['line_id']}")
            print(f"REF : {item['reference']}")
            print(f"PRED: {item['prediction']}\n")

        if val_cer < best_cer:
            best_cer = val_cer
            best_epoch = epoch
            epochs_without_improvement = 0
            metadata = {
                "model_name": args.model_name,
                "best_epoch": best_epoch,
                "best_validation_cer": best_cer,
                "validation_wer_at_best_cer": val_wer,
                "train_samples": len(train_df),
                "validation_samples": len(val_df),
                "train_pages": sorted(train_pages),
                "validation_pages": sorted(val_pages),
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "gradient_accumulation": args.grad_accumulation,
                "optimizer": "Adafactor",
                "mixed_precision_fp16": use_amp,
                "encoder_frozen": args.freeze_encoder,
                "seed": args.seed,
                "test_used_during_training": False,
            }
            print(f"Validation CER membaik. Menyimpan checkpoint terbaik (epoch {epoch})...")
            save_best_model(model, processor, output_models, metadata)
            pd.DataFrame(val_predictions).to_csv(best_predictions_path, index=False)
        else:
            epochs_without_improvement += 1
            print(f"Tidak ada peningkatan: {epochs_without_improvement}/{args.patience}")

        if epochs_without_improvement >= args.patience:
            print("\nEARLY STOPPING.")
            break

    history_df = pd.DataFrame(history)
    save_plots(history_df, output_metrics)

    print("\n" + "=" * 64)
    print("TROCR PILOT TRAINING FINISHED")
    print("=" * 64)
    print(f"Best validation CER : {best_cer * 100:.4f}% (epoch {best_epoch})")
    print(f"Best model          : {output_models / 'trocr_best'}")
    print(f"History             : {history_path}")
    print(f"Best val predictions: {best_predictions_path}")
    print(f"Loss plot           : {output_metrics / 'trocr_loss.png'}")
    print(f"Metrics plot        : {output_metrics / 'trocr_validation_metrics.png'}")
    print("Test set tidak digunakan untuk training atau pemilihan checkpoint.")


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        print("\nCUDA OUT OF MEMORY: GPU kehabisan VRAM.")
        print("Coba jalankan ulang dengan --freeze-encoder atau tutup aplikasi GPU lain.")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise
