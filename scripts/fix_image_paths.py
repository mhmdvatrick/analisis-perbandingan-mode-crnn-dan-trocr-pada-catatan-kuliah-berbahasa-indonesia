
from pathlib import Path
import csv
import shutil
import sys

PROJECT = Path.cwd()
CSV_FILE = PROJECT / "data" / "annotations" / "manual_lines.csv"
IMAGE_DIR = PROJECT / "data" / "processed" / "manual_lines"

if not CSV_FILE.exists():
    sys.exit(f"CSV tidak ditemukan: {CSV_FILE}")

if not IMAGE_DIR.exists():
    sys.exit(f"Folder gambar tidak ditemukan: {IMAGE_DIR}")

with CSV_FILE.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)

if not fields or "image_path" not in fields:
    sys.exit("Kolom image_path tidak ditemukan.")

# Gunakan nama file untuk mencari gambar di folder manual_lines.
missing = []

for row in rows:
    old_path = str(row["image_path"]).replace("\\", "/")
    filename = Path(old_path).name
    target = IMAGE_DIR / filename

    if not target.is_file():
        missing.append(filename)

if missing:
    print(f"Gagal: {len(missing)} gambar tidak ditemukan.")
    for filename in missing[:20]:
        print("-", filename)

    sys.exit("CSV tidak diubah. Periksa gambar yang hilang.")

# Buat backup agar transkripsi sebelumnya aman.
backup = CSV_FILE.with_name("manual_lines_before_path_fix.csv")

if backup.exists():
    sys.exit(f"Backup sudah ada, tidak ditimpa: {backup}")

shutil.copy2(CSV_FILE, backup)

# Ubah semua image_path menjadi alamat relatif.
for row in rows:
    old_path = str(row["image_path"]).replace("\\", "/")
    filename = Path(old_path).name
    target = IMAGE_DIR / filename

    row["image_path"] = target.relative_to(PROJECT).as_posix()

with CSV_FILE.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("Berhasil memperbaiki image_path!")
print(f"Jumlah data: {len(rows)}")
print(f"Backup CSV: {backup}")
print(f"Contoh path: {rows[0]['image_path']}")
