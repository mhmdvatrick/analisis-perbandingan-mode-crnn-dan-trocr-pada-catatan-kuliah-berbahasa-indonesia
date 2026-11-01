"""Simple local GUI to manually transcribe and review segmented line images.
Uses Python's Tkinter and Pillow. No GPU required.
"""
from __future__ import annotations
import argparse
import csv
import tkinter as tk
from pathlib import Path
from tkinter import messagebox
from PIL import Image, ImageTk

DEFAULT_CSV_PATH = Path("data/annotations/line_annotations.csv")

class LabelApp:
    def __init__(self, root: tk.Tk, csv_path: Path):
        self.root = root
        self.root.title("HTR Line Labeling - Catatan Kuliah")
        self.root.geometry("1150x760")
        self.csv_path = csv_path
        if not self.csv_path.exists():
            messagebox.showerror("CSV belum ditemukan", f"Jalankan segmentasi terlebih dahulu. File tidak ditemukan:\n{self.csv_path.resolve()}")
            root.destroy()
            return
        with self.csv_path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            self.fields = list(reader.fieldnames or [])
            self.rows = list(reader)
        if not self.rows:
            messagebox.showinfo("Tidak ada baris", "CSV tidak berisi kandidat baris. Jalankan segmentasi terlebih dahulu.")
            root.destroy()
            return
        for field in ["transcription", "review_status", "split"]:
            if field not in self.fields:
                self.fields.append(field)
                for row in self.rows:
                    row[field] = "" if field != "review_status" else "pending"
        self.index = 0
        self.photo = None
        self._build_ui()
        self.show_current()

    def _build_ui(self):
        top = tk.Frame(self.root, padx=12, pady=8)
        top.pack(fill="x")
        self.info = tk.Label(top, text="", anchor="w", font=("Segoe UI", 11, "bold"))
        self.info.pack(fill="x")
        self.path_info = tk.Label(top, text="", anchor="w", fg="#555")
        self.path_info.pack(fill="x")

        self.image_panel = tk.Label(self.root, text="Pratinjau gambar baris", bg="#eeeeee", relief="groove")
        self.image_panel.pack(fill="both", expand=True, padx=12, pady=8)

        form = tk.Frame(self.root, padx=12, pady=6)
        form.pack(fill="x")
        tk.Label(form, text="Transkripsi sesuai tulisan pada gambar:", anchor="w").pack(fill="x")
        self.text_var = tk.StringVar()
        self.entry = tk.Entry(form, textvariable=self.text_var, font=("Segoe UI", 14))
        self.entry.pack(fill="x", pady=(4, 8))
        self.entry.bind("<Return>", lambda _event: self.save_next("reviewed"))

        buttons = tk.Frame(self.root, padx=12, pady=8)
        buttons.pack(fill="x")
        tk.Button(buttons, text="← Sebelumnya", command=self.previous).pack(side="left", padx=4)
        tk.Button(buttons, text="Simpan", command=lambda: self.save_current(None)).pack(side="left", padx=4)
        tk.Button(buttons, text="Tandai OK & Berikutnya →", command=lambda: self.save_next("reviewed"),
                  bg="#d9ead3").pack(side="left", padx=4)
        tk.Button(buttons, text="Perlu diperiksa →", command=lambda: self.save_next("needs_review")).pack(side="left", padx=4)
        tk.Button(buttons, text="Bukan baris teks / abaikan →", command=lambda: self.save_next("exclude")).pack(side="left", padx=4)
        tk.Button(buttons, text="Selesai", command=self.close).pack(side="right", padx=4)
        tk.Label(self.root, text="Perubahan disimpan ke CSV saat tombol simpan/navigasi digunakan.",
                 fg="#555").pack(anchor="w", padx=14, pady=(0, 8))

    def _write_csv(self):
        with self.csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows)

    def show_current(self):
        row = self.rows[self.index]
        status = row.get("review_status", "pending")
        reviewed = sum(1 for item in self.rows if item.get("review_status") in {"reviewed", "needs_review", "exclude"})
        self.info.config(text=f"Baris {self.index + 1} dari {len(self.rows)} | Ditinjau: {reviewed} | Status: {status} | {row.get('line_id', '')}")
        self.path_info.config(text=f"Halaman asal: {row.get('source_page', '')}    |    Gambar: {row.get('image_path', '')}")
        self.text_var.set(row.get("transcription", ""))
        image_path = Path(row.get("image_path", ""))
        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        try:
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((1080, 330))
            self.photo = ImageTk.PhotoImage(image)
            self.image_panel.config(image=self.photo, text="", height=330)
        except Exception as exc:
            self.photo = None
            self.image_panel.config(image="", text=f"Gambar gagal dibuka:\n{image_path}\n{exc}")
        self.entry.focus_set()

    def save_current(self, status: str | None):
        self.rows[self.index]["transcription"] = self.text_var.get()
        if status is not None:
            self.rows[self.index]["review_status"] = status
        self._write_csv()

    def save_next(self, status: str):
        self.save_current(status)
        if self.index < len(self.rows) - 1:
            self.index += 1
            self.show_current()
        else:
            messagebox.showinfo("Selesai", "Kamu sudah berada di baris terakhir. Semua perubahan sudah disimpan.")
            self.show_current()

    def previous(self):
        self.save_current(None)
        if self.index > 0:
            self.index -= 1
            self.show_current()

    def close(self):
        self.save_current(None)
        self.root.destroy()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Anotasi transkripsi baris tulisan tangan.")
    parser.add_argument("--csv", default=str(DEFAULT_CSV_PATH), help="Lokasi CSV yang akan diberi transkripsi")
    args = parser.parse_args()
    root = tk.Tk()
    app = LabelApp(root, Path(args.csv))
    if root.winfo_exists():
        root.mainloop()
