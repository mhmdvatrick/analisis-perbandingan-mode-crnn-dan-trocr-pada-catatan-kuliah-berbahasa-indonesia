# Eksperimen HTR Indonesia V1

Gunakan [notebook CRNN dan TrOCR](HTR_V1_CRNN_TrOCR.ipynb) untuk eksperimen V1. Notebook membaca 1.155 crop dari 48 halaman melalui [CSV master](data/annotations/dataset_v1_master.csv). Skrip training lama memakai konfigurasi pilot.

## Setup Windows dengan GPU NVIDIA

1. Clone repo dan buka folder utama di VS Code dengan ekstensi Python dan Jupyter. Gunakan terminal PowerShell di folder tersebut.
2. Buat environment Python 3.12 dan aktifkan.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

3. Pasang PyTorch 2.6 atau lebih baru dengan build CUDA yang sesuai melalui [pemilih instalasi PyTorch](https://pytorch.org/get-started/locally/). Jalankan perintah instalasi di environment tadi, lalu jalankan pemeriksaan berikut.

```powershell
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; assert torch.cuda.is_available(), 'CUDA belum terbaca'; print(torch.cuda.get_device_name(0))"
```

4. Jika pemeriksaan GPU gagal, periksa driver dan build PyTorch sebelum training. Pilih kernel .venv di notebook. Jalankan **Run All**. Pertahankan koneksi internet untuk unduhan pertama microsoft/trocr-base-handwritten. Jika VRAM tidak cukup untuk TrOCR, ubah FREEZE_ENCODER menjadi True di konfigurasi dan catat perubahan tersebut.

## Data dan hasil

Kedua model memakai split halaman yang sama dengan seed 42. Jumlah crop train, validation, dan test berturut-turut 924, 115, dan 116. Notebook mengaudit gambar, menyimpan split, dan menampilkan grafik per epoch. Patience early stopping untuk CRNN adalah 10 epoch dan untuk TrOCR 5 epoch.

Klik **Run All** untuk melatih kedua model dan mengevaluasinya. Setelah bagian 11.3 selesai, hasil baru menggantikan isi `outputs/training/`. Run All secara default memulai kedua model dari epoch 1. Jika terputus, atur `LANJUTKAN=True` lalu klik **Run All** lagi untuk melanjutkan dari checkpoint di `outputs/training_progress/`. Untuk melihat hasil saja, atur `MULAI_TRAINING=False`.

Pertahankan folder `outputs/htr_v1/20261213_212557_999840/` karena notebook membaca konfigurasi dan pembagian data dari sana. Notebook memakai cache lokal TrOCR dalam mode offline.
