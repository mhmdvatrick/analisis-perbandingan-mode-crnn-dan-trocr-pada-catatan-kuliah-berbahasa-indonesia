# Audit TrOCR dan studi a01

## A. Diagnosis

|Masalah ditemukan|Bukti|Dampak|Perbaikan|Status|
|---|---|---|---|---|
|Target bergeser dua kali|[Delapan pengukuran](alignment.csv) pada empat baris validasi, dua model. Loss bawaan sama dengan CE terhadap y[t+1] hingga toleransi 1e-5. Untuk catatan_6_line_002 V1 menghasilkan 0,304 vs 12,210 terhadap y[t].|Decoder diberi token sebelumnya tetapi dilatih melompati satu target. Saat generate, token keluaran langsung menjadi konteks langkah berikutnya.|Siapkan decoder dengan prepare_decoder_input_ids_from_labels sekali. Hitung cross-entropy logit t terhadap label t, abaikan -100.|Terbukti pada lingkungan lokal. Kontrol subset mendukung dampak kausal.|
|Generasi V1 pendek dan repetitif|[115 validasi](baseline.csv) rata-rata 30,07 karakter vs 40,35. Ada 37 kasus karakter identik minimal empat kali atau kata berulang, 4 kasus tiga titik atau lebih, 2 keluaran kurang dari separuh referensi. Tidak ada keluaran kosong.|Contoh “1. Apakah gempa bumi itu?” menjadi “1 APah gem b it it”.|Pertahankan greedy dan perbaiki target.|Semua mencapai EOS dalam maksimal 33 langkah. Tidak ada bukti terpotong oleh batas 128.|
|Generalisasi lemah|[Riwayat V1](../../htr_v1/20261213_212557_999840/TrOCR/history.csv) loss train 4,404 ke 0,036 sedangkan validasi 3,430 ke 2,590. CER sempat 99,16% pada epoch 5, terbaik 53,69% sesudah LR turun, lalu 57,50% pada epoch 11.|Ada indikasi overfitting pada sasaran yang keliru.|Pantau CER generatif dan simpan prediksi tiap epoch.|Overfitting sebagai penyebab tunggal tidak didukung.|
|Distorsi pada baris panjang|Galeri A/B/C di bawah.|A meregang, B mengecilkan tinggi efektif.|Pertahankan A sesuai penyaringan.|Distorsi nyata. Manfaat mengganti A belum terbukti.|
|AMP dapat melewati update|Kontrol dan A_3_8 sama-sama melewati 2 dari 16 grup pada dua epoch. Riwayat V1 tidak merekam scaler per langkah.|Lebih sedikit update efektif.|Catat penurunan skala dan update setiap epoch.|Terukur pada run baru. Frekuensi historis tidak diketahui.|
|Tokenisasi, input dan split|[Audit lengkap](audit.csv) dengan 1.155 baris. Round-trip identik, tanpa UNK, maksimum 44 token. ID, halaman, hash RGB serta piksel tidak lintas split V1.|Tidak ditemukan kegagalan pada pemeriksaan ini.|Pertahankan split dan tokenizer.|Identitas penulis tidak tersedia. Kemiripan near-duplicate belum diuji.|

Pada instalasi .venv, transformers/models/vision_encoder_decoder/modeling_vision_encoder_decoder.py menggeser decoder_input_ids (baris 547) lalu memanggil self.loss_function (baris 572). Fallback ForCausalLMLoss di transformers/loss/loss_utils.py memakai labels[..., 1:]. Ini menjelaskan mengapa loss rendah tidak menjamin decoding baik. Nilai loss lama dan baru tidak sebanding langsung. Uji posisi memakai logits float32 yang sama dan memeriksa hasil forward eksplisit. Peringatan pooler ViT baru muncul saat inisialisasi. Decoder menggunakan last_hidden_state, seed awal tetap.

read_rgb mengonversi ke RGB, seluruh orientasi EXIF normal. inputs memakai satu rescale 1/255 dan normalisasi mean/std 0,5. Hasil tensor processor tersimpan dan resmi identik pada 20 contoh. collate memasking hanya attention_mask nol. ID awal decoder/EOS/pad 2/2/1 sesuai decoder dan generation_config. predict memakai satu beam, tanpa sampling, cache aktif dan tanpa pembersihan spasi. Metrik memakai NFC, strip, jarak edit korpus karakter dan kata split spasi tanpa pembatasan persentase. V1 sudah menghitung ukuran grup terakhir dengan benar, unscale sebelum clip 1, membersihkan gradien, kembali ke train setelah eval, memeriksa loss, dan memuat best.pt. Scheduler ReduceLROnPlateau memantau CER. Skor validasi V1 terulang dari best.pt.

## B. Geometri dan audit data

![Contoh 481 x 26 dan transkripsi](g02.png)

Rasio 18,50 memberi peregangan relatif vertikal 18,5 kali pada A. B menampilkan seluruh baris dalam 384 x 21 di tengah kanvas putih. C memakai 384 x 96, masih meregang sekitar 4,6 kali. Pada 533 x 42, tinggi B sekitar 30 piksel. C tidak membuang margin karena risiko memangkas tinta. Ketiga tensor berukuran 3 x 384 x 384. Keterbacaan manusia dan kecocokan dengan representasi encoder dapat berbeda.

[Daftar 20 contoh](gallery.csv) · [lembar asli](sheet.png) · [1](g01.png) [2](g02.png) [3](g03.png) [4](g04.png) [5](g05.png) [6](g06.png) [7](g07.png) [8](g08.png) [9](g09.png) [10](g10.png) [11](g11.png) [12](g12.png) [13](g13.png) [14](g14.png) [15](g15.png) [16](g16.png) [17](g17.png) [18](g18.png) [19](g19.png) [20](g20.png).

[Distribusi split](split.csv) dan [per halaman](source_page.csv). Median train/validasi/test berturut-turut 50,5/42/56 karakter, 22/17/23,5 token, tinggi 35/41/33 piksel, rasio 16,61/15,67/19,42, simpangan baku intensitas 38,61/33,84/39,75. Validasi relatif pendek dan kurang kontras. Kemiringan garis regresi piksel gelap dan kepadatan tinta hanya proksi gaya, dipengaruhi garis buku, latar dan margin. [Catatan visual](visual_notes.csv) memuat ID dan path. [Antrean tinjauan](review.csv) bersifat sensitif, misalnya garis buku dapat memicu 886 tanda tepi. Verifikasi manual terbatas pada sampel. Galeri pasangan lengkap tersedia untuk [train](train.html), [validasi](validation.html), [test](test.html). Tidak ada relabel atau penghapusan.

## C. Konfigurasi dan validitas

|Aspek|Pilot|V1|a01 penuh|
|---|---|---|---|
|Train / validasi|155 / 44|924 / 115|924 / 115|
|LR awal, batch, akumulasi|1e-5, 1, 4|3e-5, 1, 8|1e-5, 1, 4|
|Maksimum epoch / patience|20 / 5 default skrip, log sampai 14|15 / 5|15 / 5|
|Transformers|5.22.1 pada config checkpoint|4.56.2|4.56.2|
|Loss|API labels pilot, perilaku runtime belum direplikasi|API labels dengan shift kedua|CE eksplisit sejajar|
|Validasi|autocast, decode default|FP32, cleanup false|FP32, cleanup false|
|Scheduler factor / patience / threshold / min|0,5 / 2 / 1e-4 / 1e-6|0,5 / 2 / 0 / LR awal dibagi 100|sama dengan V1|

Sumber pilot [metadata](../../models/trocr_best/pilot_metadata.json), [log](../../metrics/trocr_history.csv), [skrip](../../../scripts/train_trocr.py). Log konsisten dengan patience 5, argumen maksimum epoch belum terkonfirmasi. Pilot menyimpan format pretrained, V1 dan a01 state_dict. Seed 42, Adafactor, AMP FP16, encoder dilatih, resize standar. Pilot memasking pad berdasarkan ID, V1 berdasarkan attention_mask. Versi pada config pilot saja tidak membuktikan perilaku loss saat training.

Dari pencocokan path, 44 validasi pilot kini masuk train V1, 17 train pilot masuk test V1, 44 test pilot terbagi 20 train dan 24 validasi V1. Model baru dimulai dari pretrained resmi. Test V1 pernah dilihat dan tidak independen dari seluruh riwayat penelitian. Tidak ada holdout tambahan terverifikasi. Jangan menafsirkan perubahan pilot ke V1 sebagai efek jumlah data saja.

## D. Eksperimen

Sanity empat train, A, LR 1e-5, batch dan akumulasi 1. CER awal 84,44%. Terbaik dengan loss lama 40,00% pada epoch 8, dengan perbaikan 0% CER dan WER pada epoch 7. Ini menguji hafalan. [Penyaringan](../../trocr_retraining/a01/screen.csv) memakai 64 train dan 24 validasi tetap selama dua epoch. Seleksi menurut CER, kemudian WER antar konfigurasi. Checkpoint per run memakai CER kemudian loss. Semua angka error dalam persen.

|Eksperimen|Metode|LR awal|Akumulasi|Epoch terbaik|CER validasi|WER validasi|
|---|---|---|---|---|---|---|
|Kontrol loss lama|A|3e-5|8|2|155,865|159,509|
|CE sejajar|A|3e-5|8|1|29,904|80,982|
|CE sejajar|B|3e-5|8|2|94,327|100,613|
|CE sejajar|C|3e-5|8|2|43,654|94,479|
|CE sejajar|A|1e-5|8|2|24,231|66,871|
|CE sejajar|A|1e-5|4|2|19,135|67,485|
|CE sejajar|A|3e-5|4|2|29,519|82,822|

Akumulasi 4 memberi lebih banyak kesempatan update per epoch. Efek ukuran batch tidak dapat dipisahkan sepenuhnya dari jumlah update pada anggaran epoch tetap. Satu seed dan dua epoch tidak membuktikan keunggulan universal. Perbandingan penuh berikut memakai cakupan validasi berbeda dari penyaringan.

|Eksperimen|Metode|LR awal|Akumulasi|Epoch terbaik|CER validasi|WER validasi|
|---|---|---|---|---|---|---|
|Pilot 44 baris|A|1e-5|4|9|14,470|53,512|
|V1 115 baris|A|3e-5|8|6|53,685|105,447|
|a01 sementara 115 baris|A|1e-5|4|2|11,121|45,391|

## E. Status

Training dihentikan atas permintaan pengguna setelah lima epoch lengkap. Tidak ada evaluasi test baru. [Log sementara](../../trocr_retraining/a01/final/history.csv). Angka ini bukan hasil final dan tidak boleh dibandingkan langsung dengan CRNN test.

## F. Notebook

Backup original.ipynb.bak. Bagian 6 memperbaiki forward_loss TrOCR, bagian 10 mencegah resume lama. Bagian 13 sampai 17 memuat audit, galeri, reproduksi, uji posisi dan fungsi training. Bagian 18 dan 19 opsional. Bagian 20 memakai RUN baru untuk training manual. Bagian 21 dan 22 untuk evaluasi dan grafik setelah seleksi. Bobot sementara a01/final/best.pt dan last.pt tidak dipakai untuk inisialisasi eksperimen baru.

## G. Kesimpulan

Ketidaksesuaian antara target optimisasi dan generasi terkonfirmasi di V1. Pada subset tetap, memperbaiki target saja meningkatkan kualitas generasi. LR lebih rendah dan akumulasi 4 juga menjanjikan setelah koreksi. Dampak setiap faktor pada seluruh dataset belum terisolasi. Perbedaan halaman, distribusi dan versi implementasi membatasi perbandingan historis. Tidak ada bukti bahwa bertambahnya jumlah data sendiri menyebabkan penurunan.

