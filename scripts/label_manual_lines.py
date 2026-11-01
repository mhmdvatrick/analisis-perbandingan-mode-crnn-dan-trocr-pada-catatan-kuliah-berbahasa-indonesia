#!/usr/bin/env python3
"""Lightweight GUI annotator for line-level handwritten text CSVs.

Expected CSV columns: line_id, source_page, image_path, transcription, status.
Uses Python standard library + Pillow (already used by the project).
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tempfile
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from typing import Dict, List

try:
    from PIL import Image, ImageTk, ImageOps
except ImportError:
    print("Pillow belum terpasang. Jalankan: python -m pip install pillow")
    raise

REQUIRED = ["line_id", "source_page", "image_path", "transcription", "status"]
STATUSES = ["pending_transcription", "verified", "needs_review", "exclude"]


def read_rows(csv_path: Path) -> List[Dict[str, str]]:
    # utf-8-sig handles CSV files saved by Excel with a BOM.
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV kosong atau tidak memiliki header.")
        missing = [c for c in REQUIRED if c not in reader.fieldnames]
        if missing:
            raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(missing))
        rows = list(reader)
    for row in rows:
        for col in REQUIRED:
            row[col] = (row.get(col) or "").strip() if col != "transcription" else (row.get(col) or "")
        if not row["status"]:
            row["status"] = "pending_transcription"
    # Natural page/line order based on numeric suffixes, independent of CSV sort order.
    def natural_key(row):
        import re
        nums = [int(x) for x in re.findall(r"\d+", row.get("line_id", ""))]
        return (row.get("source_page", ""), nums)
    # source page natural order: catatan_2 before catatan_10
    import re
    def page_num(row):
        m = re.search(r"(\d+)", row.get("source_page", ""))
        return int(m.group(1)) if m else 10**9
    def line_num(row):
        nums = re.findall(r"\d+", row.get("line_id", ""))
        return int(nums[-1]) if nums else 10**9
    rows.sort(key=lambda r: (page_num(r), line_num(r), r.get("line_id", "")))
    return rows


class Annotator:
    def __init__(self, root: tk.Tk, csv_path: Path, rows: List[Dict[str, str]]):
        self.root = root
        self.csv_path = csv_path
        self.rows = rows
        self.idx = 0
        self.photo = None
        self.dirty = False
        self.original_fieldnames = list(rows[0].keys()) if rows else REQUIRED[:]
        # Preserve any extra fields from original header.
        with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
            self.fieldnames = next(csv.reader(f), REQUIRED[:])

        root.title("HTR — Manual Transcription / Ground Truth")
        root.geometry("1120x820")
        root.minsize(850, 620)

        top = ttk.Frame(root, padding=(12, 10))
        top.pack(fill="x")
        self.progress_var = tk.StringVar()
        self.info_var = tk.StringVar()
        ttk.Label(top, textvariable=self.progress_var, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        ttk.Label(top, textvariable=self.info_var).pack(anchor="w", pady=(4, 0))

        self.image_frame = ttk.LabelFrame(root, text="Gambar crop — periksa seluruh tulisan sebelum mengetik", padding=8)
        self.image_frame.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.image_label = ttk.Label(self.image_frame, anchor="center", text="Gambar akan ditampilkan di sini")
        self.image_label.pack(fill="both", expand=True)

        form = ttk.Frame(root, padding=(12, 0, 12, 8))
        form.pack(fill="x")
        ttk.Label(form, text="Transkripsi acuan (ketik sesuai tulisan yang terlihat):").pack(anchor="w")
        self.transcription_var = tk.StringVar()
        self.entry = ttk.Entry(form, textvariable=self.transcription_var, font=("Segoe UI", 12))
        self.entry.pack(fill="x", pady=(5, 9))
        self.entry.bind("<KeyRelease>", self.mark_dirty)

        status_row = ttk.Frame(form)
        status_row.pack(fill="x")
        ttk.Label(status_row, text="Status:").pack(side="left")
        self.status_var = tk.StringVar(value="pending_transcription")
        self.status_box = ttk.Combobox(status_row, textvariable=self.status_var, values=STATUSES, state="readonly", width=24)
        self.status_box.pack(side="left", padx=(8, 14))
        self.status_box.bind("<<ComboboxSelected>>", self.mark_dirty)
        ttk.Label(status_row, text="verified = sudah dicek | needs_review = perlu diperiksa | exclude = jangan dipakai").pack(side="left")

        buttons = ttk.Frame(root, padding=12)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="◀ Sebelumnya", command=self.previous).pack(side="left")
        ttk.Button(buttons, text="Simpan", command=self.save_current).pack(side="left", padx=8)
        ttk.Button(buttons, text="Berikutnya ▶", command=self.next).pack(side="left")
        ttk.Button(buttons, text="Simpan & Tutup", command=self.close).pack(side="right")

        footer = ttk.Label(root, text=f"CSV: {csv_path}    |    Autosave saat berpindah baris", padding=(12, 0, 12, 10), foreground="#555")
        footer.pack(fill="x")

        root.bind("<Control-s>", lambda _e: self.save_current())
        root.bind("<Right>", lambda _e: self.next())
        root.bind("<Left>", lambda _e: self.previous())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.load_current()

    def mark_dirty(self, _event=None):
        self.dirty = True

    def save_csv(self):
        # One-time backup before first overwrite.
        backup = self.csv_path.with_suffix(self.csv_path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(self.csv_path, backup)
        fd, tmp_name = tempfile.mkstemp(prefix=self.csv_path.stem + "_", suffix=".tmp", dir=str(self.csv_path.parent))
        os.close(fd)
        try:
            with open(tmp_name, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
                writer.writeheader()
                for row in self.rows:
                    writer.writerow({k: row.get(k, "") for k in self.fieldnames})
            os.replace(tmp_name, self.csv_path)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)

    def persist_current(self):
        if not self.rows:
            return
        row = self.rows[self.idx]
        row["transcription"] = self.transcription_var.get()
        row["status"] = self.status_var.get()
        if row["status"] == "verified" and not row["transcription"].strip():
            if not messagebox.askyesno("Transkripsi kosong", "Status verified tetapi transkripsi kosong. Tetap simpan?"):
                row["status"] = "needs_review"
        self.save_csv()
        self.dirty = False

    def save_current(self):
        self.persist_current()
        self.update_progress()
        return "break"

    def previous(self):
        self.persist_current()
        if self.idx > 0:
            self.idx -= 1
            self.load_current()
        return "break"

    def next(self):
        self.persist_current()
        if self.idx < len(self.rows) - 1:
            self.idx += 1
            self.load_current()
        else:
            messagebox.showinfo("Selesai", "Ini adalah crop terakhir dalam CSV.")
        return "break"

    def update_progress(self):
        row = self.rows[self.idx]
        done = sum(1 for r in self.rows if r.get("status") == "verified")
        self.progress_var.set(f"Crop {self.idx + 1} / {len(self.rows)}    |    Verified: {done} / {len(self.rows)}")
        self.info_var.set(f"{row.get('line_id', '')}    •    Halaman: {row.get('source_page', '')}    •    Status: {row.get('status', '')}")

    def load_current(self):
        row = self.rows[self.idx]
        self.transcription_var.set(row.get("transcription", ""))
        self.status_var.set(row.get("status") or "pending_transcription")
        self.dirty = False
        self.update_progress()

        image_path = Path(row.get("image_path", ""))
        if not image_path.is_file():
            self.photo = None
            self.image_label.configure(image="", text=(f"GAMBAR TIDAK DITEMUKAN\n{image_path}\n\nPeriksa apakah folder crop masih berada di lokasi yang tercantum pada CSV."), justify="center")
            return
        try:
            with Image.open(image_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                # Fit to available display area, preserving aspect ratio; never modifies source crop.
                max_w, max_h = 1040, 500
                im.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
                self.photo = ImageTk.PhotoImage(im.copy())
            self.image_label.configure(image=self.photo, text="")
        except Exception as exc:
            self.photo = None
            self.image_label.configure(image="", text=f"Gagal membuka gambar:\n{exc}")
        self.entry.focus_set()

    def close(self):
        try:
            self.persist_current()
        except Exception as exc:
            messagebox.showerror("Gagal menyimpan", f"CSV tidak berhasil disimpan:\n{exc}")
            return
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="GUI transkripsi manual untuk CSV line-level HTR")
    parser.add_argument("--csv", default="data/annotations/manual_lines.csv", help="Lokasi CSV anotasi")
    args = parser.parse_args()
    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.is_file():
        print(f"CSV tidak ditemukan: {csv_path}")
        print("Contoh: python scripts\\label_manual_lines.py --csv data/annotations/manual_lines.csv")
        sys.exit(1)
    try:
        rows = read_rows(csv_path)
    except Exception as exc:
        print(f"Gagal membaca CSV: {exc}")
        sys.exit(1)
    if not rows:
        print("CSV tidak memiliki baris data.")
        sys.exit(1)
    root = tk.Tk()
    Annotator(root, csv_path, rows)
    root.mainloop()


if __name__ == "__main__":
    main()
