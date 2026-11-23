
"""
CRNN Training Pipeline
CNN + BiLSTM + CTC

Dataset:
    155 training
    44 validation
    44 test (tidak digunakan dalam training)

GPU:
    NVIDIA RTX 3050 6GB

Features:
    - CUDA
    - FP16 Mixed Precision
    - Gradient Accumulation
    - Gradient Clipping
    - CTC Loss
    - Validation CER / WER
    - ReduceLROnPlateau
    - Early Stopping
    - Best and Last Checkpoint
    - Training History
"""

import sys
import json
import time
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

# =====================================================
# PROJECT PATH
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.crnn import CRNN

from src.data.dataset import (
    CharacterEncoder,
    HandwritingDataset,
    handwriting_collate,
    normalize_text,
)

from src.utils.decoding import ctc_greedy_decode


# =====================================================
# CONFIGURATION
# =====================================================

TRAIN_CSV = ROOT / "data/splits/pilot_train.csv"
VAL_CSV = ROOT / "data/splits/pilot_validation.csv"
TEST_CSV = ROOT / "data/splits/pilot_test.csv"

CHARSET_PATH = ROOT / "configs/pilot_charset.json"

MODEL_DIR = ROOT / "outputs/models"
METRIC_DIR = ROOT / "outputs/metrics"

CHECKPOINT_BEST = MODEL_DIR / "crnn_best.pth"
CHECKPOINT_LAST = MODEL_DIR / "crnn_last.pth"

HISTORY_CSV = METRIC_DIR / "crnn_history.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_HEIGHT = 64
HIDDEN_SIZE = 256
LSTM_LAYERS = 2
DROPOUT = 0.2

SEED = 42


# =====================================================
# REPRODUCIBILITY
# =====================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False


# =====================================================
# EDIT DISTANCE
# =====================================================

def edit_distance(reference, hypothesis):

    previous = list(range(len(hypothesis) + 1))

    for i, ref_char in enumerate(reference, start=1):

        current = [i]

        for j, hyp_char in enumerate(hypothesis, start=1):

            substitution = (
                previous[j - 1]
                + (ref_char != hyp_char)
            )

            insertion = current[j - 1] + 1
            deletion = previous[j] + 1

            current.append(
                min(substitution, insertion, deletion)
            )

        previous = current

    return previous[-1]


def calculate_error_metrics(references, predictions):

    char_errors = 0
    total_characters = 0

    word_errors = 0
    total_words = 0

    for reference, prediction in zip(
        references,
        predictions
    ):

        reference = normalize_text(reference)
        prediction = normalize_text(prediction)

        char_errors += edit_distance(
            list(reference),
            list(prediction)
        )

        total_characters += len(reference)

        reference_words = reference.split()
        prediction_words = prediction.split()

        word_errors += edit_distance(
            reference_words,
            prediction_words
        )

        total_words += len(reference_words)

    cer = char_errors / max(total_characters, 1)
    wer = word_errors / max(total_words, 1)

    return {
        "cer": cer,
        "wer": wer,
        "char_errors": char_errors,
        "total_characters": total_characters,
        "word_errors": word_errors,
        "total_words": total_words,
    }


# =====================================================
# VALIDATE SPLIT AND PREVENT DATA LEAKAGE
# =====================================================

def validate_split_integrity():

    paths = {
        "train": TRAIN_CSV,
        "validation": VAL_CSV,
        "test": TEST_CSV,
    }

    frames = {}

    for name, path in paths.items():

        if not path.is_file():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        if df.empty:
            raise ValueError(f"{name} dataset kosong.")

        if "source_page" not in df.columns:
            raise ValueError(
                f"source_page tidak ditemukan pada {name}."
            )

        if "status" in df.columns:
            if not (df["status"] == "verified").all():
                raise ValueError(
                    f"Dataset {name} berisi data non-verified."
                )

        frames[name] = df

    train_pages = set(frames["train"]["source_page"])
    val_pages = set(frames["validation"]["source_page"])
    test_pages = set(frames["test"]["source_page"])

    if train_pages & val_pages:
        raise ValueError("Data leakage train-validation.")

    if train_pages & test_pages:
        raise ValueError("Data leakage train-test.")

    if val_pages & test_pages:
        raise ValueError("Data leakage validation-test.")

    print("\n=== SPLIT INTEGRITY ===")

    for name, df in frames.items():

        print(
            f"{name}: {len(df)} samples | "
            f"{df['source_page'].nunique()} halaman"
        )

    print("Tidak ditemukan page leakage.")

    return frames


# =====================================================
# LOAD CHARACTER ENCODER
# =====================================================

def load_encoder(frames):

    if not CHARSET_PATH.is_file():
        raise FileNotFoundError(CHARSET_PATH)

    with CHARSET_PATH.open(
        "r",
        encoding="utf-8"
    ) as f:
        charset = json.load(f)

    encoder = CharacterEncoder(
        charset["characters"]
    )

    if encoder.num_classes != charset["num_classes"]:
        raise ValueError(
            "Jumlah kelas character mapping tidak konsisten."
        )

    # Semua teks diperiksa terhadap vocabulary tetap.
    # Tidak ada karakter baru yang dipelajari dari test.
    for split_name, df in frames.items():

        for text in df["transcription"].tolist():

            encoder.encode(normalize_text(text))

    print("\n=== CHARACTER VOCABULARY ===")
    print("Characters:", len(encoder.characters))
    print("Classes:", encoder.num_classes)
    print("CTC blank index:", encoder.blank_idx)

    return encoder


# =====================================================
# CREATE DATASETS
# =====================================================

def create_datasets(encoder):

    train_dataset = HandwritingDataset(
        csv_path=TRAIN_CSV,
        encoder=encoder,
        project_root=ROOT,
        image_height=IMAGE_HEIGHT,
    )

    val_dataset = HandwritingDataset(
        csv_path=VAL_CSV,
        encoder=encoder,
        project_root=ROOT,
        image_height=IMAGE_HEIGHT,
    )

    return train_dataset, val_dataset


# =====================================================
# DATA LOADERS
# =====================================================

def create_loaders(
    train_dataset,
    val_dataset,
    batch_size
):

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=handwriting_collate,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=handwriting_collate,
        drop_last=False,
    )

    return train_loader, val_loader


# =====================================================
# CTC LOSS
# =====================================================

def calculate_ctc_loss(
    logits,
    targets,
    target_lengths,
    input_widths,
    criterion,
):

    # CNN reduces image width 4 times.
    input_lengths = torch.div(
        input_widths,
        4,
        rounding_mode="floor"
    )

    input_lengths = input_lengths.clamp(
        min=1,
        max=logits.size(1)
    )

    # CTC uses [T, B, C].
    # Force FP32 for numerical stability.
    log_probs = F.log_softmax(
        logits.float(),
        dim=-1
    ).transpose(0, 1).contiguous()

    loss = criterion(
        log_probs,
        targets,
        input_lengths,
        target_lengths
    )

    return loss, input_lengths


# =====================================================
# PREFLIGHT ONE BATCH
# =====================================================

def dry_run(
    model,
    train_loader,
    val_loader,
    criterion,
    use_amp,
):

    print("\n" + "=" * 60)
    print("CRNN DRY RUN")
    print("=" * 60)

    model.eval()

    loaders = {
        "train": train_loader,
        "validation": val_loader,
    }

    with torch.no_grad():

        for name, loader in loaders.items():

            batch = next(iter(loader))

            images = batch["images"].to(
                DEVICE,
                non_blocking=True
            )

            targets = batch["targets"].to(
                DEVICE,
                non_blocking=True
            )

            target_lengths = batch["target_lengths"]
            input_widths = batch["input_widths"]

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp,
            ):

                logits = model(
                    images,
                    input_widths
                )

            loss, input_lengths = calculate_ctc_loss(
                logits,
                targets,
                target_lengths,
                input_widths,
                criterion,
            )

            if not torch.isfinite(loss):
                raise ValueError(
                    f"CTC loss tidak valid pada {name}."
                )

            print(f"\n{name.upper()}")
            print("Images:", tuple(images.shape))
            print("Logits:", tuple(logits.shape))
            print("Targets:", tuple(targets.shape))
            print("Input lengths:", input_lengths.tolist())
            print("Target lengths:", target_lengths.tolist())
            print("CTC loss:", round(loss.item(), 6))

    print("\nDRY RUN BERHASIL.")
    print("Belum ada bobot model yang diperbarui.")


# =====================================================
# TRAIN ONE EPOCH
# =====================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    use_amp,
    accumulation_steps,
    epoch,
    total_epochs,
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    optimizer.zero_grad(set_to_none=True)

    total_batches = len(loader)

    for batch_idx, batch in enumerate(loader):

        images = batch["images"].to(
            DEVICE,
            non_blocking=True
        )

        targets = batch["targets"].to(
            DEVICE,
            non_blocking=True
        )

        target_lengths = batch["target_lengths"]
        input_widths = batch["input_widths"]

        # Determine effective accumulation group size.
        group_start = (
            batch_idx // accumulation_steps
        ) * accumulation_steps

        group_size = min(
            accumulation_steps,
            total_batches - group_start
        )

        # Mixed precision forward.
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp,
        ):

            logits = model(
                images,
                input_widths
            )

        # CTC loss in FP32.
        loss, _ = calculate_ctc_loss(
            logits,
            targets,
            target_lengths,
            input_widths,
            criterion,
        )

        if not torch.isfinite(loss):
            raise ValueError(
                f"Non-finite training loss pada epoch {epoch}."
            )

        scaler.scale(
            loss / group_size
        ).backward()

        # Optimizer step.
        should_step = (
            (batch_idx + 1) % accumulation_steps == 0
            or batch_idx + 1 == total_batches
        )

        if should_step:

            scaler.unscale_(optimizer)

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        batch_size_actual = images.size(0)

        total_loss += loss.item() * batch_size_actual
        total_samples += batch_size_actual

        if (
            batch_idx == 0
            or (batch_idx + 1) % 5 == 0
            or batch_idx + 1 == total_batches
        ):

            print(
                f"\rEpoch [{epoch}/{total_epochs}] "
                f"Batch [{batch_idx + 1}/{total_batches}] "
                f"Loss: {loss.item():.4f}",
                end="",
                flush=True
            )

    print()

    return total_loss / max(total_samples, 1)


# =====================================================
# VALIDATION
# =====================================================

@torch.no_grad()
def validate_one_epoch(
    model,
    loader,
    criterion,
    encoder,
    use_amp,
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    references = []
    predictions = []

    examples = []

    for batch in loader:

        images = batch["images"].to(
            DEVICE,
            non_blocking=True
        )

        targets = batch["targets"].to(
            DEVICE,
            non_blocking=True
        )

        target_lengths = batch["target_lengths"]
        input_widths = batch["input_widths"]

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp,
        ):

            logits = model(
                images,
                input_widths
            )

        loss, input_lengths = calculate_ctc_loss(
            logits,
            targets,
            target_lengths,
            input_widths,
            criterion,
        )

        if not torch.isfinite(loss):
            raise ValueError(
                "Validation loss tidak valid."
            )

        batch_size_actual = images.size(0)

        total_loss += loss.item() * batch_size_actual
        total_samples += batch_size_actual

        decoded = ctc_greedy_decode(
            logits.float(),
            input_lengths,
            encoder
        )

        references.extend(batch["texts"])
        predictions.extend(decoded)

        for ref, pred in zip(
            batch["texts"],
            decoded
        ):

            if len(examples) < 5:
                examples.append({
                    "reference": ref,
                    "prediction": pred,
                })

    metrics = calculate_error_metrics(
        references,
        predictions
    )

    average_loss = (
        total_loss / max(total_samples, 1)
    )

    return average_loss, metrics, examples


# =====================================================
# SAVE CHECKPOINT
# =====================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    encoder,
    epoch,
    best_cer,
    config,
):

    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_cer": best_cer,
        "characters": encoder.characters,
        "num_classes": encoder.num_classes,
        "model_config": {
            "hidden_size": HIDDEN_SIZE,
            "lstm_layers": LSTM_LAYERS,
            "dropout": DROPOUT,
            "image_height": IMAGE_HEIGHT,
        },
        "training_config": config,
    }

    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(
        payload,
        temp_path
    )

    temp_path.replace(path)


# =====================================================
# SAVE HISTORY AND PLOTS
# =====================================================

def save_training_history(history):

    df = pd.DataFrame(history)

    df.to_csv(
        HISTORY_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    if df.empty:
        return

    # Loss plot.
    plt.figure(figsize=(9, 5))

    plt.plot(
        df["epoch"],
        df["train_loss"],
        label="Train CTC Loss"
    )

    plt.plot(
        df["epoch"],
        df["val_loss"],
        label="Validation CTC Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("CTC Loss")
    plt.title("CRNN Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        METRIC_DIR / "crnn_loss.png",
        dpi=150
    )

    plt.close()

    # CER and WER plot.
    plt.figure(figsize=(9, 5))

    plt.plot(
        df["epoch"],
        df["val_cer"] * 100,
        label="Validation CER (%)"
    )

    plt.plot(
        df["epoch"],
        df["val_wer"] * 100,
        label="Validation WER (%)"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Error Rate (%)")
    plt.title("CRNN Validation Error Metrics")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        METRIC_DIR / "crnn_validation_metrics.png",
        dpi=150
    )

    plt.close()

    print("\nHistory saved:", HISTORY_CSV)


# =====================================================
# MAIN TRAINING
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description="CRNN Pilot Training"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--grad-accumulation",
        type=int,
        default=2
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=15
    )

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    parser.add_argument(
        "--no-amp",
        action="store_true"
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA tidak tersedia. Training dihentikan."
        )

    if args.batch_size < 1:
        raise ValueError("Batch size harus minimal 1.")

    if args.grad_accumulation < 1:
        raise ValueError(
            "Gradient accumulation harus minimal 1."
        )

    if args.epochs < 1 or args.patience < 1:
        raise ValueError("Konfigurasi epoch tidak valid.")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    METRIC_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    set_seed(SEED)

    use_amp = not args.no_amp

    print("=" * 60)
    print("CRNN PILOT TRAINING")
    print("=" * 60)

    print("Device:", DEVICE)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Batch size:", args.batch_size)
    print("Gradient accumulation:", args.grad_accumulation)
    print("Mixed precision:", use_amp)

    # 1. Verify splits.
    frames = validate_split_integrity()

    # 2. Load fixed character mapping.
    encoder = load_encoder(frames)

    # 3. Build datasets.
    train_dataset, val_dataset = create_datasets(
        encoder
    )

    # 4. Build data loaders.
    train_loader, val_loader = create_loaders(
        train_dataset,
        val_dataset,
        args.batch_size
    )

    print("\n=== DATALOADER ===")
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # 5. Create CRNN.
    model = CRNN(
        num_classes=encoder.num_classes,
        hidden_size=HIDDEN_SIZE,
        lstm_layers=LSTM_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    print("\n=== MODEL ===")
    print("Total parameters:", model.count_parameters())

    # 6. CTC Loss.
    criterion = nn.CTCLoss(
        blank=0,
        reduction="mean",
        zero_infinity=True
    )

    # 7. Test one batch before training.
    dry_run(
        model,
        train_loader,
        val_loader,
        criterion,
        use_amp
    )

    if args.dry_run:
        print("\nDry run selesai. Tidak ada training dilakukan.")
        return

    # 8. Optimizer.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4
    )

    # 9. Scheduler.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
        min_lr=1e-5
    )

    # 10. Mixed precision scaler.
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    config = {
        "seed": SEED,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.grad_accumulation,
        "learning_rate": args.learning_rate,
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "scheduler": "ReduceLROnPlateau",
        "loss": "CTCLoss",
        "blank_index": 0,
        "mixed_precision": use_amp,
        "image_height": IMAGE_HEIGHT,
        "hidden_size": HIDDEN_SIZE,
        "lstm_layers": LSTM_LAYERS,
        "dropout": DROPOUT,
        "device": torch.cuda.get_device_name(0),
        "test_used_during_training": False,
    }

    with (
        METRIC_DIR / "crnn_config.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False
        )

    # 11. Training loop.
    history = []

    best_val_cer = float("inf")
    epochs_without_improvement = 0

    print("\n" + "=" * 60)
    print("START TRAINING")
    print("=" * 60)

    for epoch in range(1, args.epochs + 1):

        start_time = time.perf_counter()

        torch.cuda.reset_peak_memory_stats()

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            accumulation_steps=args.grad_accumulation,
            epoch=epoch,
            total_epochs=args.epochs,
        )

        val_loss, val_metrics, examples = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            encoder=encoder,
            use_amp=use_amp,
        )

        scheduler.step(
            val_metrics["cer"]
        )

        learning_rate = optimizer.param_groups[0]["lr"]

        epoch_seconds = (
            time.perf_counter() - start_time
        )

        peak_vram = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        current_cer = val_metrics["cer"]

        print("\n" + "-" * 60)
        print(f"EPOCH {epoch}/{args.epochs}")
        print("-" * 60)

        print(f"Train Loss : {train_loss:.6f}")
        print(f"Val Loss   : {val_loss:.6f}")
        print(f"Val CER    : {current_cer:.4%}")
        print(f"Val WER    : {val_metrics['wer']:.4%}")
        print(f"Learning rate: {learning_rate:.7f}")
        print(f"Epoch time : {epoch_seconds:.2f} seconds")
        print(f"Peak VRAM  : {peak_vram:.2f} MB")

        print("\nContoh prediksi validation:")

        for example in examples[:3]:
            print("REF :", example["reference"])
            print("PRED:", example["prediction"])
            print()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_cer": current_cer,
            "val_wer": val_metrics["wer"],
            "learning_rate": learning_rate,
            "epoch_seconds": epoch_seconds,
            "peak_vram_mb": peak_vram,
        })

        # Save history after every epoch.
        save_training_history(history)

        # Save latest checkpoint.
        save_checkpoint(
            CHECKPOINT_LAST,
            model,
            optimizer,
            scheduler,
            scaler,
            encoder,
            epoch,
            best_val_cer,
            config,
        )

        # Save best checkpoint based on validation CER.
        if current_cer < best_val_cer - 1e-8:

            best_val_cer = current_cer

            epochs_without_improvement = 0

            save_checkpoint(
                CHECKPOINT_BEST,
                model,
                optimizer,
                scheduler,
                scaler,
                encoder,
                epoch,
                best_val_cer,
                config,
            )

            print(
                "\nBEST MODEL UPDATED!"
                f" Validation CER: {best_val_cer:.4%}"
            )

        else:

            epochs_without_improvement += 1

            print(
                "\nNo improvement:",
                epochs_without_improvement,
                "/",
                args.patience
            )

        # Early stopping.
        if epochs_without_improvement >= args.patience:

            print("\nEARLY STOPPING.")
            break

    print("\n" + "=" * 60)
    print("CRNN TRAINING FINISHED")
    print("=" * 60)

    print("Best validation CER:", f"{best_val_cer:.4%}")
    print("Best checkpoint:", CHECKPOINT_BEST)
    print("Last checkpoint:", CHECKPOINT_LAST)
    print("Training history:", HISTORY_CSV)

    print(
        "\nTest set tidak digunakan untuk training "
        "atau pemilihan checkpoint."
    )


if __name__ == "__main__":
    main()