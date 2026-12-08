# PCV Project 2: Pengukuran Subjek dan Objek dengan Stereo Camera

Program stereo vision dengan **Python + OpenCV + NumPy** yang mengukur:

1. **tinggi orang** (subjek) dalam cm, dan
2. **panjang, lebar, dan tebal objek** yang dipegang subjek, dalam cm,

dari **video stereo** yang direkam sendiri, memakai kamera stereo yang
**dikalibrasi sendiri** dengan chessboard.

Seluruh keluaran pengukuran berakhir pada tabel evaluasi terhadap hasil ukur
manual (meteran), supaya galat program bisa dibuktikan, bukan hanya diklaim.

| Item | Keterangan |
|---|---|
| Nama / NIM | Muhammad Abdullah / 5024241002 |
| Dosen | Ir. Arta Kusuma Hernanda, S.T., M.T. |
| Mata kuliah | Pengolahan Citra dan Visi Komputer (PCV) |
| Repo | <https://github.com/honsda/pcv-proj-2> |
| Video demo | _(isi link/berkas: `docs/video_demo.mp4`)_ |

> **Cara membaca README ini.** Bagian 1–11 adalah panduan operasional, lengkap
> dan sudah siap dijalankan begitu kamera terpasang. Bagian 12 adalah laporan
> hasil, tempat yang bertanda `_(isi)_` atau `…` diisi setelah perekaman video
> sendiri, karena angkanya bergantung pada kamera dan objek yang dipakai.

---

## 1. Ketentuan tugas dan pemenuhannya

| Ketentuan | Dipenuhi oleh |
|---|---|
| Hanya OpenCV + NumPy | `requirements.txt`: `opencv-python`, `numpy` (`pygrabber` opsional, hanya untuk nama kamera di Windows) |
| Masukan berupa **video** | `tools/rekam_video.py` → `tools/ukur_video.py` |
| Kalibrasi dilakukan sendiri, **tanpa kalibrasi contoh** | `tools/capture_pairs.py` + `tools/calibrate_stereo.py`, folder `calib/` kosong sampai Anda mengalibrasi |
| Rektifikasi dibuktikan | `tools/rectify_check.py` (selisih baris epipolar fitur ORB) |
| Jarak dari disparity | `stereo/depth.py` (SGBM → `Z = f B' / (d + δ)`) |
| Peta disparity & kedalaman | `main.py` (dashboard 2x2), contoh animasi `docs/dashboard_kedalaman.gif` (bagian 12.3) |
| Ukuran subjek (tinggi) | `stereo/measure.py: measure_subject` |
| Ukuran objek (p/l/t) | `stereo/measure.py: measure_object` |
| Satuan cm | `stereo/calibration.py` (`to_meters`), semua keluaran dalam cm |
| Evaluasi terhadap ukur manual | `ground_truth.json` + `tools/evaluasi.py` |

---

## 2. Alat dan bahan

**Peralatan yang dipakai**

| Bagian | Spesifikasi |
|---|---|
| Kamera | 2 x webcam **EMEET SmartCam C960 4K**, dipasang pada **dual mount + tripod** (jarak lensa 10 cm, kaku) |
| Resolusi perekaman | 640 x 480 (sesuai resolusi kalibrasi) |
| Baseline | **10 cm** (diukur meteran antar pusat lensa, dipakai sebagai pembanding hasil kalibrasi) |
| Chessboard | **9 x 7 kotak = 8 x 6 sudut dalam**, sisi kotak **2,5 cm (25 mm)** |
| Komputer | **ASUS ROG Strix G513RC**, AMD Ryzen 7 6800H (8 core / 16 thread), RAM 24 GB, NVIDIA GeForce RTX 3050 Laptop GPU, Windows 11 64-bit |
| Lingkungan program | Python **3.13.0**, **OpenCV 5.1.0**, **NumPy 2.1.3** |
| Subjek | **Abdullah**, tinggi badan **169-171 cm** (dipakai 170 cm sebagai ground truth) |
| Objek | **kardus 21 x 12 x 21 cm** |
| Alat ukur manual | meteran (ground truth tinggi badan, dimensi kardus, jarak kamera) |

Catatan teknis:

- Kedua webcam harus **kaku** di dual mount, baseline yang bergeser setelah
  kalibrasi membatalkan seluruh hasil.
- Dua webcam USB berbagi bandwidth pada satu bus, kalau frame drop, turunkan
  FPS (`--fps 15`) atau resolusi, dan hubungkan kedua kamera ke port USB
  berbeda (hindari hub pasif).
- Fokus harus **tetap** dari kalibrasi sampai perekaman. Autofokus boleh
  dipakai untuk mencari fokus, lalu dikunci (`--fokus lock`), lihat bagian
  5.0.1. Ini sama dengan cara repo pembanding mematikan autofokus lewat
  EMEETLINK. Auto-exposure juga sebaiknya dimatikan lewat app kamera.
- CPU (Ryzen 7 6800H) dipakai untuk SGBM, GPU tidak diperlukan, program
  murni CPU dengan OpenCV.
- Chessboard yang dipakai adalah 8 x 6 **sudut dalam**, jadi perintah memakai
  `--pattern 8 6` (default program sudah disetel ke angka ini). Sisi kotak
  2,5 cm = `--square-mm 25`.
- Ruangan dengan cahaya rata, latar polos (untuk background subtraction), dan
  objek berwarna jelas (kardus cokelat terang sudah memadai untuk HSV).

---

## 3. Instalasi

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt          # numpy>=1.24, opencv-python>=4.8
pip install -r requirements-dev.txt      # pytest, untuk uji otomatis
```

Dijalankan dan diuji pada **Windows 11 64-bit + Python 3.13.0 + OpenCV 5.1.0
+ NumPy 2.1.3**. Program tidak memakai API yang dihapus di OpenCV 5, jadi
`opencv-python>=4.8` tetap sah, versi **4.10.0** juga sudah diuji dan seluruh
88 tes lulus.

**Mengapa OpenCV 5.1 (bukan 4.10).** Pada uji adegan sintetis yang sama
(Ryzen 7 6800H, 640x480, SGBM 128 disparitas), jalur pengukuran memberi:

| OpenCV | Waktu SGBM / frame | Tinggi subjek (asli 120 cm) | Objek 24x18 cm terbaca |
|---|---|---|---|
| 4.10.0 | 173,4 ms | 121,70 cm (+1,4%) | 23,77 x 15,62 cm |
| **5.1.0** | **150,1 ms** (−13%) | 122,07 cm (+1,7%) | 24,52 x **17,50** cm |

Hasil disparity median identik (16,88 px) dan rasio piksel valid sama
(0,57), tetapi SGBM 5.1 lebih rapi pada sisi pendek objek (15,6 → 17,5 cm
terhadap asli 18 cm), penting karena tebal kardus hanya mencakup beberapa
puluh piksel. Kesimpulan: pakai 5.1.0 (default `pip install` sekarang
memang mengambil 5.1), dan tetap catat versi di laporan.

- **Izin kamera (Windows 11)**: *Settings > Privacy & security > Camera* →
  aktifkan "Camera access" dan "Let desktop apps access your camera".
- `pygrabber` (Windows) dipakai opsional untuk menampilkan **nama** kamera di
  `python main.py --list`, tanpa itu kamera tetap bisa dipakai lewat index
  (`--left 0 --right 1`).
- Perintah di README ini memakai `python` dan garis miring `/` (jalan di
  Windows maupun macOS/Linux). Di macOS/Linux ganti aktivasi venv menjadi
  `source .venv/bin/activate` dan `python` menjadi `python3`.

---

## 4. Alur lengkap

```
[0] cek_fokus.py            cari nilai fokus yang tajam di jarak kerja
        |
[1] capture_pairs.py        ambil 20-40 pasangan gambar chessboard
        |
[2] calibrate_stereo.py     intrinsik + stereo -> calib/stereo_calibration_<nama>.yaml
        |
[3] main.py --check         validasi parameter + selisih baris epipolar
[4] rectify_check.py        bukti visual + angka dy (sebelum/sesudah rektifikasi)
        |
[5] kalibrasi_jarak.py      koreksi bias jarak -> calib/range_<nama>.json
        |
[6] rekam_video.py          rekam video: latar kosong -> subjek + objek
[7] pilih_warna.py          rentang HSV objek -> calib/warna_objek.json
[8] ukur_video.py           ukur tinggi subjek + dimensi objek per segmen
        |
[9] evaluasi.py             bandingkan dengan ground_truth.json -> MAE/MAPE
```

---

## 5. Kalibrasi dari nol

### 5.0 Sebelum mulai

- Kamera dipasang kaku, setelah kalibrasi **jangan digeser**. Kedua lensa harus
  satu garis lurus dan satu bidang, kamera yang maju 5 cm saja membuat
  rektifikasi miring dan disparity nyaris kosong.
- Fokus dan exposure harus tetap agar intrinsik tidak berubah. Saat mengambil
  gambar, program memakai mode `--fokus lock` secara default: autofokus
  dibiarkan mencari fokus, lalu lensa dikunci. Bila driver menolak (muncul
  `[info] autofokus ... tidak bisa dimatikan`), patok nilainya dengan
  `--fokus N` yang **sama** untuk kedua kamera, cara memilih `N` ada di
  bagian 5.0.1.
- **Papan idealnya mengisi 30-60% lebar frame.** Papan yang terlalu kecil
  membuat fokus dan distorsi tidak terikat, `fx` bisa meleset puluhan persen,
  dan `stereoCalibrate` menerjemahkan selisih `fx` itu menjadi translasi palsu
  (baseline miring). Program menolak menyimpan gambar bila papan < 20% lebar
  frame dan menampilkan persentasenya di layar. Papan 25 mm di jarak 1,5 m
  berada di sekitar batas 20% itu, di 2 m biasanya sudah di bawahnya.
- **Kalau dulu bisa di 1,5-2 m:** versi lama belum punya penjaga cakupan 20%.
  Untuk mengulang perilaku itu, tambahkan `--no-check` (tetap simpan walau
  papan kecil/tidak terdeteksi), lalu periksa `rms_left`, `rms_right`, dan
  `rms_stereo` di YAML. Kalau RMS membesar atau baseline miring, dekatkan
  papan / pakai kotak lebih besar, jangan dipaksa.
- `--pattern` adalah jumlah **sudut dalam** (titik pertemuan kotak), bukan
  jumlah kotak: chessboard 9 x 7 kotak → `--pattern 8 6` (default program).

### 5.0.1 Fokus: autofokus atau dikunci?

Repo pembanding (Yuke) memakai `DISABLE_AUTOFOCUS = True` dan
`FOCUS_VALUE = None`: autofokus dimatikan lewat **EMEETLINK**, tetapi tidak
dipatok ke angka tertentu. Jadi lensa berhenti di posisi fokus terakhir yang
dipilih autofokus, **bukan** autofokus yang terus hidup. Itu pendekatan yang
paling aman, dan sekarang menjadi default di program ini:

| Mode | Perilaku | Kapan dipakai |
|---|---|---|
| `--fokus lock` (default) | Autofokus mencari fokus, lalu dibekukan, nilainya dicatat | Kalibrasi & rekaman (cara EMEETLINK) |
| `--fokus N` | Fokus manual di angka `N` | Driver tidak bisa membaca nilai autofokus, atau ingin mengulang fokus yang sama |
| `--fokus auto` | Autofokus terus hidup | **Hanya pratinjau**, jangan untuk kalibrasi/rekaman |

Kenapa autofokus tidak boleh dibiarkan hidup: fokus yang berubah mengubah
panjang fokus efektif, sehingga matriks `K` hasil kalibrasi tidak berlaku lagi.
Dua kamera juga bisa memilih fokus berbeda, `fx` kiri/kanan berbeda >2% lalu
`stereoCalibrate` menerjemahkannya menjadi baseline miring.

Kalau gambar terasa lebih tajam saat autofokus hidup, itu tanda nilai fokus
manual belum tepat untuk jarak kerja. Ukur dulu dengan papan/subjek di posisi
aslinya:

```bash
python tools/cek_fokus.py --left 0 --right 1
```

Alat ini menyapu fokus 0-1000, mengukur ketajaman kedua kamera, lalu mencetak
satu nilai yang seimbang. Contoh:

```
[hasil] nilai fokus yang seimbang untuk semua kamera: 410
[saran] python tools/capture_pairs.py --fokus 410 ...
```

Hasil uji di mesin ini (EMEET SmartCam C960 4K, Windows 11, DirectShow):
`CAP_PROP_FOCUS` terbaca dan bisa ditulis (rentang 0-1000). Pada adegan uji,
autofokus berhenti di 379 (kiri) dan 388 (kanan), sedangkan sapuan 0-1000
menyarankan 380, jadi `--fokus lock` mengunci di sekitar angka yang sama.
Angka ini bisa berbeda saat papan/subjek berada di jarak kerja lain.

Dengan papan 9 x 7 kotak berukuran 25 mm (lebar 22,5 cm), papan mengisi
sekitar 30-50% lebar frame pada jarak 35-50 cm, di jarak 1,5 m papan hanya
sekitar 12% lebar frame. Deteksi masih mungkin pada ukuran itu, tetapi
akurasi kalibrasi lebih rendah, untuk kalibrasi yang baik papan sebaiknya
30-60% lebar frame. Nilai fokus yang tajam untuk papan di 1,5-2 m (mis. 421
pada uji ini) berbeda dari nilai untuk adegan dekat (380). Ukur di jarak
yang akan dipakai, jangan menebak dari jarak lain. Kalau jarak rekam jauh,
pakai papan lebih besar (atau tampilkan chessboard di TV/monitor) dan
kalibrasi di jarak rekam supaya fokusnya sama.

Pakai nilai itu untuk kalibrasi **dan** rekaman. Fokus yang dipakai saat
capture disimpan di `data/focus.json`, disalin ke YAML oleh
`tools/calibrate_stereo.py`, lalu dipakai otomatis oleh `main.py` dan
`tools/rekam_video.py`, tidak perlu diingat manual. Bila driver tidak
melaporkan nilai fokus (`[info] ... driver tidak melaporkan nilai fokusnya`),
mode `lock` tetap membekukan lensa, tetapi nilainya tidak bisa dipakai ulang:
pilih angka dengan `cek_fokus.py` lalu pakai `--fokus N`.

Catatan jarak: papan 25 mm idealnya diambil dari 35-90 cm agar mengisi
30-60% lebar frame, tetapi pada rig ini papan masih terdeteksi di sekitar
1,5 m (di batas 20%). Di 2 m biasanya sudah terlalu kecil. Satu nilai fokus
tidak bisa paling tajam di dua jarak sekaligus. **Prioritaskan jarak
rekaman**, papan yang sedikit lebih lembut masih bisa dideteksi, dan kalau
perlu cetak kotak lebih besar (30-40 mm) supaya bisa diambil dari 0,8-1,2 m.
Jalankan `cek_fokus.py` sekali dengan papan di jarak kalibrasi dan sekali
dengan subjek di jarak rekaman, lalu pilih nilai yang masih tinggi di
keduanya.

### 5.1 Ambil 20-40 pasangan gambar

```bash
python tools/capture_pairs.py --left 0 --right 1 --pattern 8 6 --out data
# satu kamera stereo (kiri|kanan dalam satu frame):
python tools/capture_pairs.py --sbs 0 --pattern 8 6 --out data
```

`--fokus` default-nya `lock` (autofokus mencari fokus lalu dikunci). Kalau
sudah tahu nilai yang bagus dari `tools/cek_fokus.py`, tulis nilainya eksplisit:
`--fokus 410`. Jangan pakai `--fokus auto` untuk kalibrasi.

Kalau papan 25 mm diambil dari sekitar 1,5 m dan statusnya "TERLALU KECIL"
(kuning), turunkan ambang cakupan: `--min-coverage 0.15` (default 0.20).
Contoh nilai fokus yang bisa dicoba untuk jarak itu: `--fokus 421`. Kalau
papan tetap terdeteksi tetapi kamu yakin hasilnya cukup, `--no-check`
melewati cek cakupan sekaligus cek deteksi. Tetap periksa RMS kalibrasi
setelahnya, kalau membesar, dekatkan papan.

Gerakkan papan ke berbagai posisi, jarak, dan kemiringan sampai seluruh bidang
citra terwakili (terutama pojok). Tekan `spasi` saat papan terdeteksi di
**kedua** kamera dan statusnya hijau (papan >= 20% lebar frame), `q` keluar.
Jarak ideal untuk papan 25 mm adalah **35-90 cm**, untuk kotak 40-50 mm sekitar
**60-120 cm**. Kalau status kuning "TERLALU KECIL", dekatkan papan, pakai
kotak yang lebih besar, atau paksa dengan `--no-check`. Hasilnya `data/left/pair_0001.png` dan
`data/right/pair_0001.png` yang berpasangan.

### 5.2 Jalankan kalibrasi

```bash
python tools/calibrate_stereo.py --left-dir data/left --right-dir data/right \
    --pattern 8 6 --square-mm 25 --name kamera --alpha 1 --max-reproj 1.0
```

| Opsi | Arti |
|---|---|
| `--square-mm` | panjang sisi satu kotak (mm). **Wajib benar**, salah di sini membuat baseline dan semua kedalaman salah. |
| `--alpha` | `1` = citra rektifikasi tampak penuh (tidak ada tepi hitam yang memotong kepala/kaki). Default sekarang `1`. Bila nilai itu membuat rektifikasi rusak (fokus negatif / area isi < 60 %), alpha diturunkan otomatis dan dicatat di baris `[info] alpha`. |
| `--fix-k3` / `--no-fix-k3` | Patok `k3 = 0` saat kalibrasi intrinsik (default **aktif**). Tanpa ini, `k3` bisa overfit (≈1) sehingga `stereoRectify` memperkecil citra 2–3× dan disparity nyaris kosong. |
| `--max-reproj` | Pasangan gambar dengan galat reproyeksi di atas nilai ini (px) dibuang otomatis, selama jumlah pasangan masih ≥ `--min-pairs`. |
| `--min-pairs` | Jumlah pasangan minimal yang dipertahankan. |
| `--focus-file` | Lokasi `focus.json` (default: `<folder induk left-dir>/focus.json`). Nilai fokusnya ikut disimpan ke YAML. |

Keluaran: `calib/stereo_calibration_kamera.yaml` (+ `out/kalibrasi/`, pratinjau
rektifikasi). Perhatikan baris `baseline` dan `f`, baseline harus masuk akal
(sesuai jarak fisik kedua lensa).

Fokus yang dipakai saat capture (`data/focus.json`) disalin ke YAML sebagai
`focus_value`, lalu dipakai otomatis saat merekam. Kalau fokus kedua kamera
berbeda, `fx` kiri dan kanan bisa berbeda >2%, `stereoCalibrate` lalu
menerjemahkannya menjadi offset maju-mundur antar kamera sehingga rektifikasi
miring. Cek `fx` kedua kamera di keluaran kalibrasi dan pastikan dudukan kamera
sejajar. Jangan mengubah fokus setelah langkah ini, kalau terpaksa, ulangi
kalibrasi.

### 5.3 Cek parameter

```bash
python main.py --check --calib kamera
```

Contoh keluaran yang sehat:

```
=== Kalibrasi 'kamera' (...) ===
    citra 640x480, baseline 0.1049 m, f 611.83 px, satuan kedalaman: m
    [OK]   ukuran citra: 640x480
    [OK]   baseline: 0.1049 (m)
    [OK]   area valid rektifikasi ≥ 70%: 96.4% piksel
    [OK]   fx rektifikasi / fx mentah: 611.8 / 604.2 = 1.01
    [OK]   det(R) = 1: 1.000000
    [OK]   R1 ortogonal: error 1.11e-16
    [OK]   R2 ortogonal: error 1.11e-16
    [OK]   Q konsisten dengan baseline: 0.1049 vs 0.1049
    [OK]   Q fokus = fx rektifikasi: 611.826 vs 611.826
    [OK]   epipolar rata-rata < 0.5 px: 0.365 px
    [OK]   epipolar maksimum < 2 px: 1.340 px

=== Kalibrasi 'kamera' dengan koreksi jarak (bagian 6) ===
    [OK]   koreksi jarak aktif: B' 0.1102 m, delta +3.208 px
```

Jika ada `[FAIL]`, ulangi kalibrasi. Jangan memakai hasil yang gagal.

### 5.4 Buktikan rektifikasi

```bash
python tools/rectify_check.py --calib kamera --left data/left/pair_0001.png \
    --right data/right/pair_0001.png
# atau dari video:
python tools/rectify_check.py --calib kamera --sbs video/rekaman.mp4 --frame 30
```

Yang diharapkan:

```
dy median   : 0.xxx px
dy rata-rata: < 1 px
```

Bukti tersimpan di `out/rectify_check.png`: citra **mentah** (atas) dan citra
**rektifikasi** (bawah) dengan garis bantu horizontal. Pada citra rektifikasi,
titik pasangan harus berada pada baris yang hampir sama, pada citra mentah
tidak. Selisih `dy` sebelum vs sesudah rektifikasi dicatat di laporan
(bagian 12.2).

---

## 6. Koreksi bias jarak (`Z = f B' / (d + δ)`)

Rumus `Z = f B / d` dari kalibrasi chessboard (jarak dekat) masih punya bias
sistematis di jarak pengukuran: disparitas SGBM punya offset beberapa piksel
dan baseline efektif bergeser sedikit. Bias itu membuat jarak terbaca meleset
5-10% di 2 m. Program mengoreksinya dengan regresi pada beberapa jarak yang
diukur manual:

```
1/Z = a·d + b        =>     B' = 1/(a·f),    δ = b/a
Z   = f · B' / (d + δ)
```

### 6.1 Ambil sampel

```bash
python tools/kalibrasi_jarak.py --calib kamera --sbs 0 --jarak 100,150,200,250
```

Untuk setiap jarak: taruh papan/objek datar tegak lurus kamera pada jarak itu
(ukur dengan meteran), arahkan ke kotak tengah, tekan `spasi`. `q` membatalkan.

Alternatif tanpa GUI: isi CSV `jarak_cm,disparity_px` lalu

```bash
python tools/kalibrasi_jarak.py --calib kamera --csv data/jarak.csv
```

### 6.2 Keluaran

```
[hasil] f = 594.42 px, baseline awal 0.1054 m
[hasil] B' = 0.1102 m, delta = +3.208 px
[hasil] galat rata-rata: tanpa koreksi 4.69%, dengan koreksi 0.00%

jarak asli   d (px)     tanpa   galat    dengan   galat
                         (cm)              (cm)
     100.0    62.31     100.6    0.6%     100.0   -0.0%
     150.0    40.47     154.8    3.2%     150.0    0.0%
     200.0    29.55     212.0    6.0%     200.0    0.0%
     250.0    23.00     272.4    9.0%     250.0   -0.0%
```

(Contoh di atas dari `--csv` buatan: makin jauh, bias tanpa koreksi makin
besar, 0,6% di 1 m menjadi 9% di 2,5 m. Angka Anda sendiri akan berbeda.)

Tersimpan di `calib/range_kamera.json` dan **otomatis dipakai** oleh
`main.py` maupun `tools/ukur_video.py` saat kalibrasi dimuat, serta
ditampilkan di `main.py --check`.

---

## 7. Rekam video pengukuran

Satu video berisi **kiri|kanan** (side by side), supaya cukup satu berkas.

```bash
# mulai merekam manual (tombol r), keluar dengan q
python tools/rekam_video.py --sbs 0 --out video/rekaman.mp4

# otomatis merekam 90 detik
python tools/rekam_video.py --sbs 0 --auto --duration 90 --out video/rekaman.mp4

# dua kamera terpisah
python tools/rekam_video.py --left 0 --right 1 --out video/rekaman.mp4
```

Fokus tidak perlu ditulis lagi: `rekam_video.py` memakai `focus_value` dari
kalibrasi terbaru (kalau ada). Kalau ingin memaksa, pakai `--fokus N`, dan
nilainya **harus sama** dengan saat kalibrasi. Jangan pakai `--fokus auto`:
fokus yang bergerak di tengah rekaman membuat disparity dan ukuran kacau.

**Susunan adegan yang harus direkam** (penting, karena dipakai sebagai segmen
waktu di bagian 9):

| Waktu | Isi |
|---|---|
| 0-3 detik | **ruangan kosong** (latar, tanpa orang), dipakai MOG2 |
| 3-25 detik | subjek berdiri tegak menghadap kamera, memegang objek di depan dada, jarak 1,5-2,5 m, bergerak pelan ke kiri/kanan |
| 25-30 detik | subjek memutar objek: sisi depan, lalu sisi samping (untuk tebal) |

Saran: sebut tinggi dan dimensi objek secara manual di luar video, dan catat
angka meteran pada `ground_truth.json`.

---

## 8. Pilih warna objek

Threshold HSV dipakai untuk memisahkan objek. Ambil rentangnya dari frame
video yang sudah direkam:

```bash
python tools/pilih_warna.py --sbs video/rekaman.mp4 --frame 600
```

- **Klik** objek → rentang HSV otomatis terisi di sekitar warna itu.
- Geser trackbar bila ada bagian yang terlewat atau latar ikut terambil.
- `s` simpan ke `calib/warna_objek.json`, `q` keluar.

Berkas ini otomatis dipakai `tools/ukur_video.py` dan `main.py --ukur`.

---

## 9. Ukur subjek dan objek

```bash
python tools/ukur_video.py --calib kamera --sbs video/rekaman.mp4 \
    --bg-seconds 3 --warna calib/warna_objek.json \
    --segmen "berdiri:8.3-23.5,depan:31.9-35.1,samping:35.5-37.6" \
    --out hasil
```

| Opsi | Arti |
|---|---|
| `--bg-seconds N` | N detik pertama dianggap latar kosong. Model MOG2 dipelajari lalu **dibekukan**, sehingga orang yang berdiri diam tidak ikut dianggap latar. |
| `--segmen "nama:a-b"` | Pembagian waktu (detik) untuk perhitungan terpisah, mis. muka depan vs muka samping. Tanpa ini, seluruh video dihitung sebagai satu segmen `semua`. |
| `--warna` | Berkas HSV dari bagian 8. Tanpa berkas ini objek tidak diukur. |
| `--tanpa-objek` / `--tanpa-subjek` | Matikan salah satu pengukuran. |
| `--stride N` | Proses setiap N frame (mempercepat, latar tetap dipelajari pada semua frame). |
| `--no-video` | Jangan tulis video hasil (mempercepat). |

Contoh keluaran (angka Anda akan berbeda):

```
=== HASIL ===
segmen        frame    tinggi    jarak   panjang   pendek  jarak obj
---------------------------------------------------------------------
berdiri          456     171.2      188.4         -        -          -
depan            120         -          -      21.9     20.6      141.7
samping           63         -          -      21.5     11.8      143.2

(satuan cm, angka dalam kurung = simpangan baku antar frame)
```

Semua ukuran piksel diubah ke cm memakai kedalaman pada titik itu:

```
s_cm = s_px · Z / f        (Z dari disparity, f dari matriks P1)
```

dengan `Z` = median kedalaman di dalam kotak subjek/objek, sehingga satu
angka cm mewakili seluruh area, bukan satu piksel.

**Cara membaca hasil:**

- `berdiri` → tinggi subjek (cm) dan jarak subjek dari kamera.
- `depan` → dua sisi objek yang terlihat saat menghadap kamera
  (`objek_panjang_cm`, `objek_pendek_cm`).
- `samping` → dua sisi objek saat diputar, sisi pendek di segmen ini adalah
  **tebal** objek.

---

## 10. Evaluasi terhadap pengukuran manual

`ground_truth.json` di repo ini sudah terisi dengan angka ukur manual
(tinggi subjek 170 cm, kardus 21 x 12 x 21 cm):

```json
{
  "subjek": { "nama": "Abdullah", "tinggi_cm": 170.0 },
  "objek":  { "nama": "kardus", "panjang_cm": 22.0, "pendek_cm": 21.0, "tebal_cm": 12.0 },
  "pembanding": [
    { "nama": "Tinggi subjek",           "asli_cm": 170.0, "segmen": "berdiri", "ukuran": "tinggi_cm" },
    { "nama": "Objek - panjang (depan)", "asli_cm": 22.0,  "segmen": "depan",   "ukuran": "objek_panjang_cm" },
    { "nama": "Objek - pendek (depan)",  "asli_cm": 21.0,  "segmen": "depan",   "ukuran": "objek_pendek_cm" },
    { "nama": "Objek - tebal (samping)", "asli_cm": 12.0,  "segmen": "samping", "ukuran": "objek_pendek_cm" }
  ]
}
```

Sesuaikan `segmen` bila pembagian waktu video Anda berbeda.

lalu:

```bash
python tools/evaluasi.py --ringkasan hasil/rekaman_ringkasan.json
```

```
besaran                               asli   program    galat  galat %
----------------------------------------------------------------------
Tinggi subjek                        170.0     168.4     -1.6     -0.9
Objek - panjang (muka depan)          22.0      21.9     -0.1     -0.5
Objek - pendek (muka depan)           21.0      20.6     -0.4     -1.9
Objek - tebal (muka samping)          12.0      11.8     -0.2     -1.7

MAE  : 0.57 cm
MAPE : 1.24%
```

(tabel di atas contoh dengan ringkasan buatan, angka Anda diisi dari hasil
ukur sebenarnya). Laporan Markdown otomatis ditulis ke `hasil/evaluasi.md`
(siap ditempel ke bagian 12.5). `ukuran` yang bisa dipakai: `tinggi_cm`, `objek_panjang_cm`,
`objek_pendek_cm`.

---

## 11. Mode langsung (tanpa rekam dulu)

Pengukuran juga bisa dilakukan *live* di GUI:

```bash
python main.py --calib kamera --sbs 0 --ukur --bg-seconds 3 --warna calib/warna_objek.json
```

- 3 detik pertama: **kosongkan ruangan** (model latar dipelajari).
- Setelah itu kotak hijau = subjek (`tinggi cm @ jarak`), kotak kuning = objek
  (`panjang x pendek cm @ jarak`), teks ringkas di bawah panel kiri.
- Tombol `b`: pelajari ulang latar (kosongkan ruangan dulu).

Untuk menyimpan bukti disparity/kedalaman tanpa GUI:

```bash
python main.py --calib kamera --left 0 --right 1 --frames 60 --no-gui --out out
```

Setelah 60 frame program berhenti dan menyimpan `out/disparity.png`,
`out/depth.png`, `out/dashboard.png`, `out/data.npz`, dan `out/cloud.ply`.

Tombol GUI lengkap:

| Tombol | Fungsi |
|--------|--------|
| `q` / `Esc` | keluar |
| klik kiri | ukur jarak titik tersebut (mode depth) |
| `s` | simpan snapshot ke `out/snapshots/` |
| `spasi` | bekukan / lanjutkan frame |
| `b` | pelajari ulang latar (mode `--ukur`) |
| `r` | hapus titik ukur |
| `g` | tampil/sembunyikan garis bantu |
| `c` | ganti colormap |
| `m` | filter median on/off |
| `a` | ganti algoritma SGBM ↔ StereoBM |

---

## 12. Laporan hasil

### 12.1 Parameter kalibrasi

Diisi dari `python main.py --check --calib kamera` (**hasil kalibrasi sendiri**):

| Parameter | Nilai |
|---|---|
| Kamera / baseline fisik | 2 x EMEET SmartCam C960 4K, dual mount + tripod, 10 cm |
| Resolusi | 640 x 480 |
| Chessboard (sudut dalam) | 8 x 6 (papan 9 x 7 kotak) |
| Sisi kotak | 25 mm |
| Jumlah pasangan dipakai / diambil | 24 / 25 |
| RMS reproyeksi | kiri 0.190, kanan 0.182, stereo 0.223 px |
| Baseline `B` (hasil kalibrasi) | 10.31 cm (0.1031 m), dekat 10 cm |
| `f` kiri / `f` rektifikasi | 500.6 / 473.9 px |
| `alpha` stereoRectify | 1 (tampak penuh), area valid 83.8% |
| `B'` (koreksi jarak) | tidak dipakai, `B' = B` |
| `δ` / `delta_px` (koreksi jarak) | 0 (tanpa `calib/range_*.json`) |
| Fokus kamera (`focus_value`) | 421, dipakai lagi otomatis saat merekam |
| Komputer | ASUS ROG Strix G513RC, Ryzen 7 6800H, RAM 24 GB, RTX 3050, Windows 11 64-bit |
| Versi program | Python 3.13.0, OpenCV 5.1.0, NumPy 2.1.3 |
| Uji versi alternatif | OpenCV 4.10.0, seluruh tes lulus, SGBM 173 ms/frame (5.1: 150 ms) |

### 12.2 Bukti rektifikasi

Pasangan gambar kalibrasi `data/left|right/pair_0005.png` (papan 8x6 sudut
dalam, 25 mm, terdeteksi di kedua kamera), lalu diukur selisih baris `dy`
48 sudut papan sebelum dan sesudah rektifikasi:

| | Sebelum rektifikasi | Sesudah rektifikasi |
|---|---|---|
| `dy` median | 6.79 px | 0.15 px |
| `dy` rata-rata | 6.77 px | 0.15 px |
| `dy` p95 | 7.71 px | 0.31 px |
| `dy` maks | 8.00 px | 0.45 px |
| Jumlah sudut | 48 | 48 |
| Disparitas median | - | 101.3 px |

![Pasangan chessboard dan sudut terdeteksi](docs/kalibrasi_pasangan.png)

*Pasangan mentah kamera kiri|kanan, titik warna = sudut papan yang terdeteksi
`findChessboardCornersSB`.*

![Sebelum dan sesudah rektifikasi](docs/kalibrasi_rektifikasi.png)

*Atas: mentah, baris sudut papan meleset 6.8 px antar kamera. Bawah: setelah
rektifikasi, sudut yang sama jatuh di baris yang sama (0.15 px), garis kuning
menembus deretan sudut di kedua kamera. Hasil `tools/rectify_check.py` (fitur
ORB) pada pasangan yang sama juga turun dari `dy` median 3.46 px menjadi
0.00 px.*

### 12.3 Bukti disparity & kedalaman

```bash
python main.py --calib kamera --left 0 --right 1 --frames 60 --no-gui --out out
```

Menghasilkan `out/left_rectified.png`, `right_rectified.png`, `disparity.png`,
`depth.png`, `dashboard.png`, `data.npz`, `cloud.ply`, dan `info.json`.
Tempel `dashboard.png` (2x2: kiri, kanan, disparity, kedalaman), `cloud.ply`
bisa dibuka di MeshLab bila laporan meminta point cloud.

Contoh animasi dashboard saat berjalan (`docs/dashboard_kedalaman.gif`):

![Dashboard disparity dan kedalaman](docs/dashboard_kedalaman.gif)

*Kiri atas: kamera kiri terrektifikasi, kanan atas: kamera kanan, kiri bawah:
disparity (px), kanan bawah: kedalaman (m). Area hitam = tidak ada kedalaman
valid (lihat bagian 14).*

| Besaran | Nilai |
|---|---|
| Resolusi | 640 x 480 |
| Algoritma / `blockSize` | SGBM / 5 |
| `numDisparities` / `min-jarak` | 64 / 100 cm |
| Rasio piksel valid (disparity) | 66.1% (kamera langsung), 57.3% (frame video 600) |
| Area valid rektifikasi (`valid_area`) | 83.8% |
| Jarak terdekat yang terukur | ±1.0 m (batas `--min-jarak`), 1% piksel valid terdekat 1.08 m |

Tepi hitam di `disparity.png`/`depth.png` **bukan bug**: itu area tanpa
kedalaman valid (pinggir rektifikasi `alpha=1`, selebar `numDisparities`
kolom kiri yang tidak punya pasangan, dan daerah tak bertekstur). Penjelasan
lengkap ada di bagian 14. Sebutkan persentase piksel valid di laporan dan
jangan mengukur di tepi.

Contoh pengukuran pada frame video 600 (`docs/subjek_objek_terukur.png`):
subjek **189.1 cm** (jarak 272 cm) dan kardus **23.3 x 13.4 cm** (jarak
233 cm). Kotak hijau = kotak pembatas subjek dari MOG2, kotak kuning =
persegi minimum-area objek dari HSV. Baris bayangan/lantai di bawah kaki
dipotong sebelum kotak dihitung, jadi kotak berhenti di ujung kaki.

![Pengukuran subjek dan objek pada frame video](docs/subjek_objek_terukur.png)

*Kiri: frame kiri terrektifikasi dengan kotak subjek (hijau) dan objek
(kuning). Kanan: perbesaran 3x objek dengan panah lebar/tinggi. Tinggi subjek
`h = h_px · Z / f`, dimensi objek dari `cv2.minAreaRect`, skala dari
kedalaman median di dalam siluet.*

### 12.4 Hasil pengukuran

Dari `hasil/rekaman_ringkasan.json`:

| Besaran | Program (cm) | Simpangan antar frame | Jarak ke kamera (cm) |
|---|---|---|---|
| Tinggi subjek | 191.4 | ±23.4 | 271.5 |
| Objek panjang | 26.3 | ±7.0 | 235.5 |
| Objek pendek | 14.0 | ±2.5 | 235.5 |
| Objek tebal | 14.4 | ±3.5 | 236.2 |

### 12.5 Evaluasi (MAE / MAPE)

Dari `hasil/evaluasi.md`:

| Besaran | Asli (cm) | Program (cm) | Galat (cm) | Galat (%) |
|---|---|---|---|---|
| Tinggi subjek | 170.0 | 191.4 | +21.4 | +12.6 |
| Objek - panjang (muka depan) | 21.0 | 26.3 | +5.3 | +25.2 |
| Objek - tinggi (muka depan) | 12.0 | 14.0 | +2.0 | +17.0 |
| Objek - tebal (muka samping) | 12.0 | 14.4 | +2.4 | +19.7 |

- **MAE**: 7.77 cm
- **MAPE**: 18.61%

### 12.6 Pembahasan galat

Poin yang wajib dibahas (isi dengan angka Anda sendiri):

1. **Bias jarak.** Tanpa koreksi bagian 6, jarak di 2 m terbaca meleset
   sekitar `…%`, setelah koreksi `B'`/`δ`, galat turun ke `…%`. Penyebab:
   disparitas SGBM punya offset subpiksel dan baseline efektif tidak sama
   dengan baseline geometris.
2. **Galat tinggi subjek.** Kesalahan tinggi sebanding dengan kesalahan
   kedalaman (`h_cm = h_px · Z / f`), karena itu koreksi jarak ikut
   memperbaiki tinggi. Sisa galat berasal dari tepi siluet (kepala/alas kaki)
   dan piksel kedalaman yang tidak valid di sekitar rambut/alas.
3. **Galat objek.** Sisi pendek (tebal) paling rawan karena hanya beberapa
   puluh piksel, kesalahan 1 piksel berarti `…%`. Objek yang permukaannya
   mengkilap atau berwarna mirip latar juga membuat HSV bocor.
4. **Keterbatasan yang teramati.** _(isi, mis. dua kamera tidak tersinkron
   hardware sehingga objek bergerak bisa "dobel")_.

### 12.7 Video

- Adegan: latar kosong (0-3 s) → Abdullah berdiri memegang kardus 21 x 12 x 21 cm
  (3-25 s) → kardus diputar untuk muka samping/tebal (25-30 s).
- Video pengukuran: _(isi, mis. `docs/rekaman.mp4` atau tautan Google Drive)_
- Video hasil anotasi: `hasil/rekaman_hasil.mp4` (kiri: citra + kotak ukur,
  kanan: peta kedalaman)

---

## 13. Struktur folder

```
main.py                     aplikasi utama: GUI 2x2 depth + mode --ukur
ground_truth.json           angka ukur manual untuk evaluasi
stereo/
  calibration.py            baca YAML, peta rektifikasi, koreksi jarak, validasi
  depth.py                  SGBM/BM, disparity -> kedalaman, probe titik
  measure.py                ukur tinggi subjek & dimensi objek (MOG2 + HSV)
  range.py                  regresi koreksi jarak (B', delta)
  sources.py                kamera / video / gambar, split kiri|kanan
  synth.py                  render adegan sintetis untuk pengujian
  ui.py                     dashboard 2x2, overlay pengukuran, mouse
  export.py                 snapshot PNG, NPZ, PLY, CSV
calib/
  stereo_calibration_*.yaml hasil kalibrasi sendiri
  range_*.json              koreksi jarak (dibuat tools/kalibrasi_jarak.py)
  warna_objek.json          rentang HSV objek (dibuat tools/pilih_warna.py)
  examples/                 kalibrasi contoh, HANYA untuk pytest
data/                       gambar chessboard (left/ right/), diabaikan git
video/                      video rekaman (diabaikan git)
hasil/                      keluaran ukur: CSV, JSON, video anotasi, evaluasi.md
docs/                       gambar bukti: pasangan chessboard, rektifikasi,
                            objek terukur, GIF dashboard
tools/
  capture_pairs.py          ambil pasangan gambar chessboard
  cek_fokus.py              cari nilai fokus terbaik (ketajaman kedua kamera)
  calibrate_stereo.py       kalibrasi intrinsik + stereo
  check_calibration.py      cek konsistensi parameter
  rectify_check.py          bukti rektifikasi (fitur ORB)
  kalibrasi_jarak.py        koreksi bias jarak (B', delta)
  rekam_video.py            rekam video stereo
  pilih_warna.py            pilih rentang HSV objek
  ukur_video.py             program pengukuran subjek & objek
  evaluasi.py               MAE/MAPE + laporan Markdown
  make_demo_images.py       citra sintetis untuk uji cepat
tests/                      pytest (88 tes)
```

`.gitignore` bawaan mengabaikan `out/`, `data/`, `video/`, `hasil/`, dan
`__pycache__/`. Berkas yang **harus** ikut ter-commit: `main.py`, `stereo/`,
`tools/`, `tests/`, `calib/stereo_calibration_*.yaml`, `calib/range_*.json`,
`calib/warna_objek.json`, `ground_truth.json`, `README.md`, dan isi `docs/`
(GIF dashboard, video demo).

---

## 14. Cara kerja

1. **Kalibrasi intrinsik**: `cv2.calibrateCamera` mencari `K` dan koefisien
   distorsi tiap kamera dari sudut chessboard.
2. **Kalibrasi stereo**: `cv2.stereoCalibrate` mencari rotasi `R` dan
   translasi `T`, `|T|` adalah baseline. Pasangan dengan galat reproyeksi besar
   dibuang otomatis (`--max-reproj`). Urutan sudut chessboard dinormalkan
   (baris ke kanan, kolom ke bawah) karena `findChessboardCornersSB` bisa
   mengembalikan urutan terbalik 180° pada salah satu kamera saja. Kalau
   dibiarkan, `stereoCalibrate` tetap selesai tetapi baseline-nya salah.
3. **Rektifikasi**: `cv2.stereoRectify` (`alpha=1`) menghasilkan `R1, R2, P1,
   P2, Q`, `cv2.initUndistortRectifyMap` memetakan citra mentah ke citra
   sejajar, sehingga titik yang sama berada pada baris yang sama.
4. **Disparity**: StereoSGBM pada citra abu-abu rektifikasi. Piksel tak cocok
   ditandai tidak valid, lalu filter median.
5. **Kedalaman**: untuk kamera terrektifikasi:

   ```
   Z = f · B' / (d + δ)        B' dan δ dari bagian 6 (bila ada)
   Z = f · B  / d              tanpa koreksi
   ```

6. **Tinggi subjek**: MOG2 memisahkan orang dari latar, komponen terbesar
   diambil, kotak pembatas dihitung dengan syarat kolom terisi ≥ 50% tinggi
   (tahan terhadap benda pendek di samping badan). Baris bayangan/lantai di
   bawah kaki dibuang lebih dulu (baris tanpa kedalaman valid atau lebih jauh
   dari subjek), supaya kotak berhenti di ujung kaki. Lalu:

   ```
   h_cm = h_px · Z_median / f
   ```

7. **Dimensi objek**: threshold HSV → `cv2.minAreaRect` → dua sisi persegi
   panjang terkecil, masing-masing dikonversi ke cm dengan `Z` median objek.
   Tebal objek = sisi pendek pada segmen saat objek diputar 90°.
8. **Agregasi**: tiap segmen diringkas dengan **median** antar frame (tahan
   terhadap outlier), simpangan baku dilaporkan sebagai ketidakpastian.
9. **Point cloud**: tiap piksel valid diubah ke 3D: `X = (u-cx)Z/f`,
   `Y = (v-cy)Z/f`, `Z` seperti di atas.

**Tepi hitam di disparity/kedalaman itu normal.** Hitam berarti "tidak ada
kedalaman valid", bukan bug:

- Rektifikasi `alpha=1` mempertahankan seluruh bidang asli, jadi pinggir citra
  hasil warp kosong. Kalibrasi ini menyisakan area valid **83,8%**
  (`valid_area` di YAML).
- SGBM mencocokkan piksel kiri `x` dengan kanan `x-d`, untuk `x` kecil tidak
  ada pasangan, sehingga selebar `numDisparities` kolom di kiri selalu kosong
  (64 px ≈ 10% lebar frame pada `--min-jarak 100`).
- Daerah tanpa tekstur, terhalang, atau gagal uji `uniquenessRatio`/speckle
  juga ditandai tidak valid. Semua piksel tidak valid diset `NaN` lalu
  digambar hitam (`stereo/depth.py`), dan panel disparity serta kedalaman
  memakai mask yang sama.

Untuk mengurangi tepi: `--min-jarak 200` (band kiri 64 → 32 px), atau
kalibrasi ulang dengan `--alpha 0` (area valid ~98,5%, tetapi citra
di-crop/zoom dan `f` rektifikasi berubah). Jangan mengukur di tepi, klik di
tengah atau pada subjek. Menambah jumlah pasangan kalibrasi **tidak**
mengubah lebar tepi, hanya membuat isinya lebih rapi.

---

## 15. Opsi penting

### `main.py`

| Opsi | Arti |
|------|------|
| `--calib NAMA` | pilih kalibrasi (`kamera`) atau path YAML (default: terbaru) |
| `--left`, `--right` | sumber kiri & kanan (index kamera, nama, atau file) |
| `--sbs` | satu sumber berisi kiri\|kanan |
| `--sbs-layout h\|v` | arah pemisahan (default horizontal) |
| `--ukur` | aktifkan pengukuran subjek & objek di GUI |
| `--bg-seconds N` | durasi latar kosong untuk `--ukur` (default 3) |
| `--warna PATH` | JSON rentang HSV objek |
| `--probe U V` | titik ukur awal (piksel citra rektifikasi kiri) |
| `--frames N` | batas jumlah frame (0 = semua) |
| `--no-gui` | proses tanpa jendela, simpan CSV + snapshot |
| `--out DIR` | folder hasil (default `out`) |
| `--algo sgbm\|bm` | algoritma stereo matching |
| `--num-disparities N` | rentang disparity (kelipatan 16). Default `0` = dihitung otomatis dari `--min-jarak`. |
| `--min-jarak CM` | jarak terdekat yang mau diukur (default 100 cm), menentukan lebar rentang disparity |
| `--fokus auto\|lock\|N` | `lock` (default) = autofokus mencari fokus lalu dikunci, `N` = fokus manual, `auto` = autofokus hidup (hanya pratinjau). Default saat merekam: nilai yang tercatat di YAML. |
| `--block-size N` | ukuran blok matching (default 5) |
| `--no-median` | matikan filter median |
| `--list`, `--check` | daftar kalibrasi/kamera, validasi parameter |

Jendela dashboard bisa ditarik/di-maximize (default 1200x990), koordinat klik
ikut disesuaikan saat ukuran jendela berubah.

### `tools/ukur_video.py`

Lihat tabel di bagian 9: `--segmen`, `--bg-seconds`, `--warna`, `--stride`,
`--out`, `--tanpa-subjek`, `--tanpa-objek`, `--no-video`.

---

## 16. Hasil yang disimpan

`tools/ukur_video.py --out hasil`:

```
hasil/rekaman_per_frame.csv    ukuran tiap frame (untuk analisis/menjiplak grafik)
hasil/rekaman_ringkasan.json   ringkasan per segmen + parameter + info koreksi
hasil/rekaman_hasil.mp4        video anotasi: citra + kotak ukur | peta kedalaman
```

`main.py --no-gui --out hasil` (mode depth):

```
left_rectified.png  right_rectified.png  disparity.png  depth.png
dashboard.png  data.npz  cloud.ply  measurements.csv  info.json
```

`tools/evaluasi.py` → `hasil/evaluasi.md`.

---

## 17. Uji otomatis

```bash
python -m pytest -q
```

88 tes, tanpa kamera dan tanpa video asli: memakai adegan sintetis
(`stereo/synth.py`) dan kalibrasi di `calib/examples/` (khusus pytest, tidak
pernah dipakai aplikasi). Yang diperiksa antara lain:

- kalibrasi ujung-ke-ujung pada chessboard sintetis: baseline rig contoh
  kembali dalam 3% dan urutan sudut kiri/kanan konsisten
  (`tests/test_calibrate_synth.py`).
- `Z = f B / d` dan konsistensi `Q`, `P1`, `P2`.
- pengaman rektifikasi: alpha otomatis dipilih saat citra menyusut, dan citra
  dengan rasio aspek berbeda ditolak dengan pesan jelas (`tests/test_calibration.py`).
- cakupan papan saat pengambilan gambar dihitung dan papan < 20% lebar frame
  ditolak (`tests/test_calibrate_tool.py`).
- `numDisparities` otomatis dari jarak terdekat (`tests/test_depth.py`).
- baris epipolar sejajar setelah rektifikasi (fitur ORB).
- regresi koreksi jarak mengembalikan `B'` dan `δ` yang diketahui.
- tinggi subjek 1,20 m terbaca dalam 10% dan objek 24x18 cm dalam 12%.
- `ukur_video.py` ujung-ke-ujung pada video sintetis (CSV + JSON + evaluasi).

---

## 18. Masalah umum

| Gejala | Penyebab / solusi |
|---|---|
| Sudut tidak terdeteksi | Pattern salah (pakai sudut dalam, bukan jumlah kotak), papan terpotong, blur, kontras kurang. |
| Hanya satu kamera mendeteksi | Papan terlalu ke samping, pastikan terlihat di kedua kamera. |
| RMS intrinsik > 0.5 px | Papan terlalu kecil di frame (< 20% lebar) atau blur. Dekatkan papan / pakai kotak lebih besar, cek juga `--fokus`. |
| RMS > 1 px / banyak pasangan dibuang | Variasi pose kurang, papan melengkung, gambar blur, kamera bergeser. Ambil ulang. |
| Baseline miring (komponen T depan/belakang > 1 cm), area rektifikasi < 70% | `fx` kiri dan kanan beda > 2%. Penyebab: fokus kedua kamera tidak sama (autofokus masih aktif) atau papan terlalu kecil. Pakai `--fokus lock` atau satu nilai `--fokus N` untuk kedua kamera, dekatkan papan, kalibrasi ulang. |
| Gambar tajam saat autofokus hidup, buram saat `--fokus N` | Nilai `N` tidak cocok dengan jarak kerja. Jalankan `python tools/cek_fokus.py --left 0 --right 1` di jarak kerja, lalu pakai nilai yang disarankan. |
| Kepala/kaki terpotong di citra rektifikasi | Pakai `--alpha 1` saat kalibrasi. |
| Baseline aneh | `--square-mm` salah, atau nama file kiri/kanan tidak berpasangan. |
| Jarak sistematis meleset 5-10% | Belum menjalankan `tools/kalibrasi_jarak.py` (bagian 6). |
| Subjek tidak terdeteksi | 3 detik pertama bukan ruangan kosong, atau orang sudah ada saat latar dipelajari. Rekam ulang / tekan `b`. |
| Tinggi subjek jauh meleset (mis. 235 cm untuk orang 170 cm) | Kaki/kepala terpotong frame, atau latar ikut terukur karena 3 detik pertama tidak kosong. Rekam ulang: ruangan kosong 3 detik, seluruh badan masuk frame, jarak 2-2,5 m. |
| Objek tidak terdeteksi | `calib/warna_objek.json` belum ada atau HSV tidak pas, ulangi `tools/pilih_warna.py`. |
| Ukuran objek berubah-ubah | Objek mengkilap / latar sewarna, pakai objek berwarna solid dan latar polos. |
| Dua kamera tidak bisa dibuka bersama | Turunkan resolusi/`--fps`, pakai MJPG, atau satu kamera stereo dengan `--sbs`. |
| Permukaan polos tidak ada kedalaman | SGBM butuh tekstur, tambahkan pola/cahaya tidak langsung. |
| Tepi hitam lebar di peta disparity/kedalaman | Normal: pinggir rektifikasi `alpha=1`, `numDisparities` kolom kiri tanpa pasangan, dan daerah tak bertekstur. Perkecil dengan `--min-jarak` lebih besar atau `--alpha 0` saat kalibrasi (bagian 14). |
| `Camera not opened` / gambar hitam di Windows | Izin kamera belum aktif: *Settings > Privacy & security > Camera* → "Camera access" + "Let desktop apps access your camera", lalu jalankan ulang terminal. |
| Kamera 0 terbuka, kamera 1 gagal | Dua webcam identik bisa bertukar index. Cek `python main.py --list`, coba `--left 1 --right 0`, atau cabut-pasang salah satu kamera lalu jalankan ulang. |
| Frame drop saat dua kamera aktif | Bandwidth USB berbagi, pakai `--fps 15`, resolusi 640x480, hubungkan ke port USB berbeda (hindari hub pasif), atau rekam `--sbs` bila memakai kamera stereo tunggal. |
| Webcam EMEET tidak muncul di `--list` | Driver/EMEET Center belum terpasang, atau kamera sedang dipakai aplikasi lain (Teams/Zoom/OBS). Tutup aplikasi tersebut. |
| Angka `double free` / crash saat keluar | Bug driver webcam, proses sudah selesai, hasil tetap tersimpan. |

---

## 19. Batasan

- Dua kamera USB tidak tersinkron hardware, pengukuran statis lebih akurat
  daripada objek yang bergerak cepat.
- Baseline kecil (~10 cm) membuat galat kedalaman tumbuh kuadratik terhadap
  jarak: pada 1 px galat disparity, 1 m sekitar ±1,6 cm dan 3 m sekitar ±14 cm.
- Pengukuran tinggi mengasumsikan subjek berdiri **tegak dan menghadap
  kamera**, membungkuk atau menekuk lutut membuat hasil lebih pendek.
- Objek diasumsikan **persegi panjang / balok**, bentuk lain tetap terukur
  tetapi dibaca sebagai kotak pembatasnya.
- Kedalaman terbatas `numDisparities` (otomatis dari `--min-jarak`, default
  100 cm → 64 px). Pada baseline 10,3 cm dan `f` 474 px, 64 px berarti jarak
  terdekat sekitar 0,76 m, yang lebih dekat dari itu tidak terukur, dan 64
  kolom paling kiri tidak punya disparity.
- Resolusi frame otomatis di-resize ke ukuran kalibrasi agar peta rektifikasi
  tetap sah.

---

## 20. Repository

<https://github.com/honsda/pcv-proj-2>
