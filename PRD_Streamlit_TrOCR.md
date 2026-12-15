# PRD Aplikasi Transkripsi Catatan Kuliah

Versi 1.0 · 15 Desember 2026 · Draf untuk implementasi dan demonstrasi penelitian

## 1. Keputusan produk

Mahasiswa mengunggah potongan gambar berisi satu baris tulisan tangan berbahasa Indonesia, memeriksa hasil transkripsi sambil melihat gambar asli, mengoreksi teks, lalu mengunduhnya sebagai TXT. Aplikasi berjalan secara lokal melalui Streamlit di komputer demonstrasi.

**Keputusan yang sudah ditetapkan** — Aplikasi hanya memanggil satu model terbaik. TrOCR dipilih berdasarkan CER dan WER terendah pada data uji penelitian. Pengguna tidak perlu memilih model.

**Asumsi yang perlu dikonfirmasi dengan pembimbing** — Input satu baris cukup untuk demonstrasi awal. Selama keputusan ini belum berubah, pengguna memotong foto sebelum mengunggah. Jika satu halaman wajib diterima, tambahkan tahap segmentasi dan pengujian urutan baca pada bagian 12 sebelum menyatakan aplikasi selesai.

**Target satu malam** — Prioritaskan kemampuan menghasilkan transkripsi dari checkpoint penelitian di komputer tujuan. Estimasi waktu mengasumsikan perangkat, jaringan, dan akses ke berkas model tersedia. Batas unggahan dan target kinerja di bawah merupakan usulan produk.

## 2. Dasar pemilihan model

Hasil uji pada 116 potongan baris dari 5 halaman, berdasarkan [perbandingan model](outputs/training/comparison.csv) dan [ringkasan analisis](outputs/analisis_kesalahan/ringkasan.csv).

| Model | CER | WER | Rerata inferensi per baris | Epoch terbaik |
|---|---:|---:|---:|---:|
| TrOCR | 5,96% | 24,92% | 326,74 ms | 14 |
| CRNN | 8,36% | 36,50% | 2,90 ms | 49 |

TrOCR menurunkan tingkat kesalahan karakter sebesar 2,40 poin persentase dan tingkat kesalahan kata sebesar 11,58 poin persentase dibanding CRNN. CRNN lebih cepat. Penelitian ini mengutamakan ketepatan transkripsi untuk aplikasi. Angka waktu berasal dari lingkungan penelitian dengan RTX 3050. Waktu aplikasi di komputer tujuan diukur terpisah.

CER dan WER adalah tingkat kesalahan karakter dan kata terhadap teks acuan. Tampilkan keduanya sebagai hasil penelitian dengan jumlah sampel. Jangan menyajikannya sebagai skor keyakinan untuk gambar yang diunggah. Hindari klaim kinerja pada semua gaya tulisan atau satu halaman penuh.

## 3. Pengguna dan ukuran keberhasilan

| Pengguna | Kebutuhan | Bukti keberhasilan |
|---|---|---|
| Mahasiswa | Mengubah tulisan tangan menjadi teks yang bisa digunakan kembali | Dapat mengunggah, mengoreksi, dan membuka TXT tanpa membuka notebook |
| Peneliti | Menunjukkan model yang sama dengan eksperimen | Identitas checkpoint terverifikasi dan prediksi sampel dibandingkan dengan hasil tersimpan |
| Dosen penguji | Memahami alasan pemilihan model dan batas aplikasi | Informasi model memuat lingkup uji, metrik dan panduan input |

Rilis lokal dinyatakan siap setelah seluruh uji wajib pada bagian 10 lulus di komputer tujuan. Keberhasilan menjalankan aplikasi dan ketepatan isi transkripsi dilaporkan terpisah.

## 4. Ruang lingkup

| Prioritas | Fitur |
|---|---|
| P0 — wajib untuk demo | Pemuatan TrOCR, panduan input, validasi, pratinjau, transkripsi, waktu proses, koreksi, unduhan TXT, reset, informasi model, penanganan gagal |
| P1 — setelah P0 lulus | Contoh gambar berizin, pemotongan manual di aplikasi, pengukuran tambahan pada tulisan baru |
| P2 — versi berikutnya | Segmentasi halaman, urutan baca, koreksi per baris, penggabungan paragraf, ekspor dokumen |

Di luar versi awal termasuk pemilihan model, training dari antarmuka, perhitungan CER/WER langsung, koreksi ejaan otomatis, PDF, unggahan massal, akun, basis data, riwayat permanen, dan hosting publik.

## 5. Alur dan rancangan layar

Gunakan satu halaman berbahasa Indonesia. Di desktop letakkan gambar dan teks berdampingan. Di layar sempit susun gambar di atas editor. Gunakan label teks, fokus keyboard yang jelas, serta pesan status yang tetap terbaca tanpa mengandalkan warna.

```text
Transkripsi Catatan Kuliah                         [Tentang model]
Unggah satu baris tulisan tangan. Potong foto halaman terlebih dahulu.

[ Pilih gambar ]   JPG, JPEG, PNG · maksimal 10 MB

Gambar asli                         Hasil transkripsi
┌──────────────────────────┐        ┌──────────────────────────┐
│                          │        │ Teks dapat disunting    │
│   Pratinjau satu baris   │        │                          │
└──────────────────────────┘        └──────────────────────────┘
[ Transkripsikan ]                 Waktu proses · perangkat
                                   [ Lihat teks asli model ]
                                   [ Unduh TXT ]
[ Mulai ulang ]
```

1. Saat dibuka, tampilkan panduan untuk memakai gambar tajam, mendatar, dengan seluruh baris terlihat. Tampilkan status kesiapan model.
2. Setelah validasi, tampilkan gambar dengan proporsi asli. Pengguna dapat mengganti gambar sebelum memproses.
3. Saat pengguna menekan **Transkripsikan**, tampilkan indikator proses dan cegah permintaan ganda.
4. Tampilkan teks di editor dengan pesan “Periksa kembali singkatan, angka, dan istilah kuliah.” Simpan prediksi awal terpisah untuk pemeriksaan.
5. Pengguna dapat menyunting berulang kali. **Unduh TXT** mengekspor isi editor terkini. **Mulai ulang** membersihkan pekerjaan sesi.

## 6. Persyaratan fungsional

| ID | Perilaku wajib | Kriteria penerimaan |
|---|---|---|
| F01 | Muat satu model dan processor per perangkat melalui cache sumber daya | Perubahan editor dan unduhan tidak memuat ulang bobot atau memanggil inferensi |
| F02 | Terima satu JPEG atau PNG hingga 10 MB dan 20 megapiksel | Periksa ukuran, format hasil dekode dan dimensi sebelum memuat seluruh piksel. Tolak berkas rusak, kosong, beranimasi atau menyamar dengan ekstensi gambar |
| F03 | Tampilkan pratinjau dari gambar yang akan diproses | Tombol proses aktif hanya ketika model siap dan gambar valid. Tidak ada klaim deteksi otomatis jumlah baris |
| F04 | Jalankan satu inferensi per permintaan | Hasil dan waktu hanya milik gambar aktif. Saat berhasil, nonaktifkan proses ulang untuk gambar yang sama sampai reset |
| F05 | Pisahkan prediksi asli dan hasil suntingan | Mengedit teks tidak mengubah prediksi asli. Teks kosong atau hanya spasi menonaktifkan unduhan |
| F06 | Ekspor sebagai transkripsi.txt berformat UTF-8 | Isi identik dengan editor, termasuk aksen, tanda baca dan baris baru. Tidak ada metadata yang disisipkan |
| F07 | Kelola pergantian gambar dan reset | Mengganti atau menghapus unggahan menghapus hasil, waktu, pesan, dan editor sebelumnya. Tampilkan pengingat untuk mengunduh suntingan sebelum mengganti gambar |
| F08 | Informasi model dapat dibuka tanpa inferensi | Tampilkan TrOCR, epoch 14, CER, WER, lingkup data uji dan keterbatasan satu baris |
| F09 | Tangani kegagalan tanpa memunculkan hasil lama | Pengguna mendapat tindakan pemulihan dan dapat mencoba lagi setelah masalah diperbaiki |

## 7. Status, data, dan penanganan kegagalan

Gunakan status sesi Streamlit untuk menyimpan sidik jari SHA-256 isi gambar, status proses, teks asli, teks suntingan, durasi, perangkat, dan pesan. Nama file tidak cukup untuk mengidentifikasi gambar. Saat reset, perbarui kunci widget unggahan dan editor. Hanya model dan processor yang dibagikan antarsesi. Jika beberapa sesi memakai perangkat yang sama, serialkan akses inferensi untuk membatasi pemakaian memori.

| Kondisi | Pesan dan tindakan |
|---|---|
| Gambar tidak valid | “Pilih gambar JPG atau PNG yang dapat dibuka, maksimal 10 MB dan 20 megapiksel.” |
| Foto satu halaman | Panduan tetap terlihat. “Potong foto menjadi satu baris sebelum mengunggah.” Pengguna bertanggung jawab memilih potongan |
| Bobot hilang atau berupa pointer LFS | “Model penelitian belum tersedia. Lengkapi unduhan model.” Nonaktifkan proses dan tampilkan panduan lokal |
| Arsitektur, bobot, atau processor tidak cocok | “Versi model tidak sesuai. Periksa paket model penelitian.” Hentikan inferensi |
| Memori GPU habis | Beri opsi memuat ulang di CPU dan jelaskan dampak waktunya |
| Prediksi kosong | “Teks belum terbaca. Coba potongan yang lebih jelas.” Izinkan gambar baru |
| Batas token tercapai tanpa akhir urutan | Tandai kemungkinan hasil terpotong dan sarankan memecah baris |
| Proses gagal | Hapus hasil yang tidak valid. Tampilkan opsi coba lagi dan simpan jenis galat teknis tanpa isi catatan |

## 8. Spesifikasi teknis dan reproduksibilitas

### Artefak yang dibutuhkan pada komputer tujuan

| Berkas | Fungsi |
|---|---|
| [TrOCR/best.pt](outputs/training/TrOCR/best.pt) | Bobot hasil fine-tuning epoch 14, sekitar 1,34 GB |
| [processor/](outputs/training/processor/) | Lima berkas processor dan tokenizer termasuk vocab.json dan merges.txt |
| [config.json](outputs/training/config.json) | Identitas model dasar, revisi, dan parameter eksperimen |
| Konfigurasi arsitektur Transformers | Siapkan dari microsoft/trocr-base-handwritten pada revisi eaacaf452b06415df8f10bb6fad3a4c11e609406 dan simpan lokal |
| [predictions.csv](outputs/training/TrOCR/predictions.csv) dan gambar uji terkait | Pembanding saat verifikasi, tidak diperlukan untuk pengguna akhir |

Konfigurasi eksperimen berbeda dari konfigurasi arsitektur Transformers. Pada penyiapan awal, ambil konfigurasi arsitektur dan konfigurasi generasi yang sesuai atau siapkan cache model dasar sesuai notebook. Uji pemuatan tanpa internet setelah penyiapan. Aplikasi tidak memerlukan CRNN, last.pt, optimizer atau checkpoint percobaan.

### Kontrak inferensi

Ikuti [notebook penelitian](HTR_V1_CRNN_TrOCR.ipynb) untuk menjaga kesetaraan hasil.

1. Muat TrOCRProcessor lokal dengan use_fast=False. Bangun VisionEncoderDecoderModel dari konfigurasi arsitektur revisi yang sesuai.
2. Verifikasi SHA-256 bobot terhadap OID Git LFS pada commit yang dipakai. Muat state_dict menggunakan torch.load dengan map_location="cpu" dan weights_only=True. Terapkan strict=True. Jika gagal, jangan mengganti checkpoint secara diam-diam dengan bobot dasar.
3. Atur decoder_start_token_id dan eos_token_id ke 2 serta pad_token_id ke 1 pada konfigurasi model dan generasi. Verifikasi ID terhadap tokenizer. Gunakan eval() dan torch.inference_mode(). Pilih CUDA jika tersedia, dengan CPU sebagai alternatif.
4. Buka gambar memakai Pillow, konversi RGB, lalu gunakan processor(images=[image], return_tensors="pt").pixel_values. Hindari binarisasi, grayscale dan resize manual tambahan.
5. Jalankan generate dengan max_new_tokens=128, num_beams=1, do_sample=False dan use_cache=True. Dekode dengan skip_special_tokens=True serta clean_up_tokenization_spaces=False. Pertahankan ejaan dan tanda baca.
6. Ukur durasi dari preprocessing sampai dekode memakai penghitung waktu monoton. Sinkronkan CUDA saat mengukur. Kecualikan unduhan, pemuatan model awal, dan penyuntingan. Labeli sebagai waktu proses aplikasi.

### Struktur implementasi yang diusulkan

```text
app.py                       antarmuka dan status sesi
src/inference/trocr.py       pemuatan, pemeriksaan bobot dan prediksi
src/inference/images.py      validasi dan dekode gambar
scripts/prepare_app.py       persiapan konfigurasi lokal dan validasi artefak
tests/test_inference.py      regresi prediksi
tests/test_app.py            alur unggah, sunting, unduh dan reset
requirements-app.txt         dependensi yang telah diuji
README.md                    cara instalasi, menjalankan dan pemulihan
```

Gunakan Python 3.11 sebagai acuan, Transformers 4.56.2, PyTorch yang sesuai dengan perangkat, Pillow dan Streamlit. Catat versi yang lulus pengujian. Streamlit perlu ditambahkan sebagai dependensi aplikasi. Perintah berikut adalah target setelah implementasi.

```powershell
python -m pip install -r requirements-app.txt
python scripts/prepare_app.py
python -m streamlit run app.py --server.address 127.0.0.1
```

Untuk menyiapkan salinan baru di PowerShell tanpa mengunduh seluruh arsip eksperimen, gunakan langkah berikut di direktori induk yang belum memiliki folder tujuan.

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/mhmdvatrick/analisis-perbandingan-mode-crnn-dan-trocr-pada-catatan-kuliah-berbahasa-indonesia.git catatan-trocr
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location catatan-trocr
git lfs pull --include="outputs/training/TrOCR/best.pt" --exclude=""
Get-FileHash outputs/training/TrOCR/best.pt -Algorithm SHA256
git show HEAD:outputs/training/TrOCR/best.pt
```

Cocokkan hash dengan nilai oid sha256 pada pointer Git. Jika repositori sudah tersedia, cukup jalankan tiga perintah terakhir dari akar proyek.

## 9. Kinerja dan privasi

- Target awal setelah pemanasan untuk satu baris adalah median waktu proses maksimal 3 detik di GPU atau 15 detik di CPU. Ukur 10 gambar pada komputer tujuan, catat median, maksimum, waktu muat awal dan spesifikasi perangkat. Target belum divalidasi.
- Aplikasi harus dapat menyelesaikan 10 transkripsi berturut-turut tanpa berhenti atau memuat ulang model setiap kali. Jika lambat, laporkan hasil pengukuran dan pertahankan konfigurasi penelitian.
- Jalankan di localhost. Setelah model disiapkan, pemrosesan dilakukan lokal. Jangan mengirim isi catatan ke layanan eksternal, menyimpan gambar ke repositori, atau mencatat teks di log.
- Gunakan data demonstrasi berizin. Bersihkan data kerja saat reset. Beri tahu pengguna bahwa suntingan dapat hilang ketika sesi berakhir dan salinan unduhan tetap berada di perangkatnya.

## 10. Pengujian penerimaan

| ID | Skenario | Hasil yang diharapkan |
|---|---|---|
| U01 | Jalankan aplikasi di komputer tujuan setelah penyiapan, tanpa internet | Model siap, hash cocok, tanpa unduhan saat inferensi |
| U02 | Jalankan 5 gambar uji, satu dari tiap halaman | Bandingkan dengan kolom prediction menurut line_id. Selidiki setiap selisih sebelum demo, termasuk versi pustaka, perangkat dan preprocessing |
| U03 | Unggah JPEG dan PNG valid, lalu jalankan satu kali | Gambar, teks dan waktu tampil. Tidak ada pemanggilan CRNN |
| U04 | Unggah file rusak, ekstensi palsu, gambar terlalu besar atau kosong | Ditolak tanpa crash atau inferensi |
| U05 | Edit teks menjadi “Kuliah ke-2 — naïf”, tambah baris, lalu unduh | TXT UTF-8 identik dengan hasil edit, prediksi awal tetap tersedia, inferensi tidak berulang |
| U06 | Ganti gambar dengan nama sama tetapi isi berbeda, lalu reset | Tidak ada hasil lama tertinggal dan unggahan kosong setelah reset |
| U07 | Simulasikan pointer LFS, processor hilang dan bobot tidak cocok | Setiap kasus memblokir transkripsi dengan pesan pemulihan |
| U08 | Jalankan 10 input berturut-turut dan buka dua sesi terpisah | Tidak ada crash atau kebocoran hasil antarsesi. Catat waktu sesuai bagian 9 |
| U09 | Simulasikan keluaran kosong dan batas token | Pesan sesuai kondisi dan pengguna dapat melanjutkan |
| U10 | Uji minimal 3 potongan tulisan baru dengan izin | Catat hasil mentah, koreksi dan kendala secara terpisah dari metrik penelitian |

Simpan bukti uji berupa tanggal, commit, hash model, perangkat, versi dependensi, ID kasus, hasil aktual dan status lulus/gagal. Untuk validasi penelitian lengkap, jalankan kembali 116 gambar dengan prosedur evaluasi notebook dan bandingkan CER/WER agregat sebelum mengklaim reproduksi penuh.

## 11. Rencana pengerjaan satu malam

| Urutan | Estimasi | Hasil yang harus terlihat |
|---|---:|---|
| 1 | 30–60 menit | Dependensi, checkpoint, processor dan konfigurasi siap |
| 2 | 45–75 menit | Satu prediksi sesuai referensi melalui Python |
| 3 | 60–90 menit | Alur Streamlit dari unggahan sampai unduhan berjalan |
| 4 | 45–75 menit | Validasi, penanganan galat, uji penerimaan dan panduan demo |

Total perkiraan 3–5 jam jika tidak ada hambatan unduhan atau kompatibilitas. Jika prediksi awal belum sesuai, dahulukan pemeriksaan model sebelum mempercantik tampilan. Tunda fitur P1 dan P2 bila waktu terbatas. Catat uji yang belum lulus secara eksplisit.

## 12. Keputusan lanjutan dan batas rilis

Jika pembimbing mengharuskan input satu halaman, perluas alur menjadi koreksi orientasi, segmentasi baris, pemeriksaan kotak dan urutan baca, inferensi TrOCR per baris, lalu penggabungan hasil. Sediakan koreksi ketika satu baris terpecah atau dua baris tergabung. Uji halaman baru dengan acuan urutan baca, jumlah baris terlewat dan ganda, CER/WER akhir, serta waktu per halaman. Tentukan batas penerimaan sebelum pengujian.

Rilis satu baris selesai ketika pengguna dapat menjalankan aplikasi dari petunjuk instalasi di komputer tujuan, memproses gambar baru, memeriksa teks, menyunting, mengunduh dan mengulang tanpa membuka notebook. Sertakan bukti uji dan keterbatasan dalam dokumentasi demonstrasi.
