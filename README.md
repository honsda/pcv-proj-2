# PCV Project 2 — Stereo Depth Camera

Program stereo vision dengan OpenCV: kalibrasi kamera dari nol, rektifikasi,
stereo matching (SGBM), kedalaman per piksel, pengukuran jarak, dan ekspor
point cloud.

Repo ini **tidak memakai kalibrasi contoh** untuk aplikasi. Folder `calib/`
kosong sampai Anda menjalankan proses kalibrasi sendiri. Dua file di
`calib/examples/` hanya dipakai oleh `pytest` dan demo sintetis; file itu tidak
muncul di `python main.py --list`.

## Mulai dari nol: kalibrasi kamera Anda

### 0. Yang perlu disiapkan

- Dua kamera yang dipasang kaku pada satu batang/tripod (baseline tidak berubah
  selama dan sesudah kalibrasi), **atau** satu kamera stereo yang menghasilkan
  gambar kiri|kanan dalam satu frame.
- Chessboard datar. Default program: **9 x 6 sudut dalam** (berarti 10 x 7
  kotak). Ukur sisi satu kotak dengan penggaris, misalnya **25 mm**.
- Pencahayaan rata, tanpa bayangan keras atau pantulan di permukaan chessboard.
- Kamera tidak di-autofocus ulang dan eksposur tidak berubah-ubah saat capture.

> Penting: `--pattern` adalah jumlah **sudut dalam** (titik pertemuan kotak),
> bukan jumlah kotak. Jika chessboard Anda 10 x 7 kotak, maka pattern-nya
> `9 6`. Jika berbeda, sesuaikan angkanya.

### 1. Ambil 20–40 pasangan gambar

Cara termudah memakai alat capture yang sudah disediakan.

Dua kamera USB:

```powershell
python tools\capture_pairs.py --left 0 --right 1 --out data --pattern 9 6
```

Satu kamera stereo (frame berisi kiri|kanan):

```powershell
python tools\capture_pairs.py --sbs 0 --out data --pattern 9 6
```

Dari video stereo yang sudah direkam:

```powershell
python tools\capture_pairs.py --sbs video_stereo.mp4 --out data --pattern 9 6
```

Alat ini menampilkan deteksi chessboard. Tekan `s` atau `spasi` untuk menyimpan
satu pasangan, `q` untuk keluar. File disimpan sebagai:

```
data/left/pair_0001.png
data/right/pair_0001.png
data/left/pair_0002.png
data/right/pair_0002.png
...
```

Nama kiri dan kanan selalu sama supaya otomatis dipasangkan.

**Cara mengambil gambar yang baik:**

- Tempelkan chessboard pada papan datar; jangan sampai melengkung.
- Posisikan chessboard di berbagai tempat: kiri, tengah, kanan, atas, bawah.
- Miringkan ke berbagai arah (sekitar 10–30°) dan putar sedikit.
- Variasikan jarak, misalnya 40–100 cm dari kamera.
- Usahakan seluruh chessboard terlihat di **kedua** kamera.
- Ambil 20–40 pasangan. Lebih banyak variasi lebih baik.
- Hindari blur, gerakan, glare, dan bayangan yang menutupi sudut.
- Jangan mengubah posisi/arah kamera setelah proses ini.

Jika memakai kamera HP/aplikasi lain, susun sendiri foldernya:

```
data/left/01.png   data/right/01.png
data/left/02.png   data/right/02.png
...
```

### 2. Jalankan kalibrasi

```powershell
python tools\calibrate_stereo.py ^
    --left-dir data/left ^
    --right-dir data/right ^
    --pattern 9 6 ^
    --square-mm 25 ^
    --name kamera
```

Di PowerShell, tanda `^` adalah lanjutan baris. Bisa juga ditulis satu baris:

```powershell
python tools\calibrate_stereo.py --left-dir data/left --right-dir data/right --pattern 9 6 --square-mm 25 --name kamera
```

Yang dilakukan alat ini:

1. mendeteksi sudut chessboard di setiap pasangan gambar;
2. kalibrasi intrinsik + distorsi kamera kiri dan kanan;
3. kalibrasi stereo untuk mendapatkan `R` dan `T` (baseline);
4. menghitung `R1, R2, P1, P2, Q` untuk rektifikasi;
5. menyimpan `calib/stereo_calibration_kamera.yaml`;
6. menyimpan pratinjau deteksi dan hasil rektifikasi di `out/kalibrasi/`.

Keluaran yang perlu diperhatikan:

```
[info] RMS intrinsik kiri : ... px
[info] RMS intrinsik kanan: ... px
[info] RMS stereo         : ... px
[info] sisa |dy| rektifikasi: rata-rata ... px, maks ... px
[hasil] baseline ... cm, f kiri ... px, f rektifikasi ... px
```

Target kualitas:

| Ukuran | Target |
|---|---|
| RMS intrinsik | < 1 px (idealnya < 0,5 px) |
| RMS stereo | < 1 px (idealnya < 0,5 px) |
| Sisa dy rata-rata | < 0,5 px |
| Sisa dy maksimum | < 2 px |

Jika RMS jauh di atas 1 px, jangan dipakai dulu. Ulangi capture dengan variasi
sudut/posisi lebih banyak, pastikan chessboard datar dan tajam, lalu kalibrasi
lagi.

`--square-mm` harus benar. Kalau ukuran kotak salah, baseline dan semua
kedalaman akan ikut salah walaupun rektifikasi terlihat bagus.

### 3. Cek hasil kalibrasi

```powershell
python main.py --check --calib kamera
```

Contoh keluaran yang sehat:

```
=== Kalibrasi 'kamera' (...) ===
    citra 640x480, baseline 0.1049 m, f 611.83 px, satuan kedalaman: m
    [OK]   ukuran citra: 640x480
    [OK]   baseline: 0.1049 (m)
    [OK]   det(R) = 1: 1.000000
    [OK]   R1 ortogonal: error 1.11e-16
    [OK]   R2 ortogonal: error 1.11e-16
    [OK]   Q konsisten dengan baseline: 0.1049 vs 0.1049
    [OK]   Q fokus = fx rektifikasi: 611.826 vs 611.826
    [OK]   epipolar rata-rata < 0.5 px: 0.365 px
    [OK]   epipolar maksimum < 2 px: 1.340 px
```

Jika ada `[FAIL]`, ulangi kalibrasi. Jangan memaksa memakai hasil yang gagal.

### 4. Buktikan rektifikasi

Ambil satu pasangan gambar asli, lalu cocokkan fitur ORB:

```powershell
python tools\rectify_check.py --calib kamera --left data/left/pair_0001.png --right data/right/pair_0001.png
```

Atau dari video stereo:

```powershell
python tools\rectify_check.py --calib kamera --sbs video_stereo.mp4 --frame 30
```

Yang diharapkan:

```
dy median   : 0.xxx px
dy rata-rata: < 1 px
```

Gambar bukti tersimpan di `out/rectify_check.png`: kedua citra rektifikasi,
garis bantu horizontal, dan titik fitur berpasangan. Titik yang sama harus
berada di baris yang hampir sama.

### 5. Jalankan program

Dua kamera:

```powershell
python main.py --calib kamera --left 0 --right 1
```

Satu kamera stereo:

```powershell
python main.py --calib kamera --sbs 0
```

Video stereo:

```powershell
python main.py --calib kamera --sbs video_stereo.mp4
```

Dua video terpisah:

```powershell
python main.py --calib kamera --left kiri.mp4 --right kanan.mp4
```

Kontrol GUI:

| Tombol | Fungsi |
|--------|--------|
| `q` / `Esc` | keluar |
| klik kiri | ukur jarak pada titik tersebut |
| `s` | simpan snapshot ke `out/snapshots/` |
| `spasi` | bekukan / lanjutkan frame |
| `r` | hapus titik ukur |
| `g` | tampil/sembunyikan garis bantu |
| `c` | ganti colormap |
| `m` | filter median on/off |
| `a` | ganti algoritma SGBM ↔ StereoBM |

## Instalasi

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`pygrabber` (Windows) hanya dipakai untuk menampilkan nama kamera. Tanpa itu
program tetap jalan memakai index kamera.

## Struktur folder

```
main.py                     CLI utama (GUI + mode tanpa GUI)
stereo/
  calibration.py            baca YAML OpenCV, peta rektifikasi, validasi
  depth.py                  SGBM/BM, disparity -> kedalaman, pengukuran
  sources.py                kamera / video / gambar, split kiri|kanan
  synth.py                  render scene sintetis untuk pengujian
  ui.py                     dashboard 2x2, pewarnaan, interaksi mouse
  export.py                 snapshot PNG, NPZ, PLY, CSV
calib/
  stereo_calibration_*.yaml hasil kalibrasi Anda (dibuat oleh tools/)
  examples/                 kalibrasi contoh, hanya untuk pytest
data/                       gambar chessboard Anda (diabaikan git)
  left/  right/
tools/
  capture_pairs.py          ambil pasangan gambar chessboard
  calibrate_stereo.py       kalibrasi intrinsik + stereo dari gambar
  check_calibration.py      cek konsistensi parameter
  rectify_check.py          bukti rektifikasi dengan fitur ORB
  make_demo_images.py       citra sintetis opsional untuk uji cepat
tests/                      pytest
```

## Cara kerja

1. **Kalibrasi intrinsik** — `cv2.calibrateCamera` mencari `K` dan koefisien
   distorsi tiap kamera dari sudut chessboard.
2. **Kalibrasi stereo** — `cv2.stereoCalibrate` mencari rotasi `R` dan
   translasi `T` antara kamera. Panjang `T` adalah baseline.
3. **Rektifikasi** — `cv2.stereoRectify` menghasilkan `R1, R2, P1, P2, Q`.
   `cv2.initUndistortRectifyMap` memetakan citra mentah ke citra sejajar.
   Setelah rektifikasi, titik yang sama berada pada baris yang sama.
4. **Disparity** — StereoSGBM pada citra abu-abu hasil rektifikasi. Piksel yang
   tidak cocok ditandai tidak valid, lalu filter median diterapkan.
5. **Kedalaman** — untuk kamera terrektifikasi:

   ```
   Z = fx * B / d
   ```

   dengan `fx = P1[0,0]`, `B = -P2[0,3] / P2[0,0]`, dan `d` disparity (piksel).
6. **Point cloud** — tiap piksel valid diubah ke 3D:

   ```
   X = (u - cx) Z / fx
   Y = (v - cy) Z / fy
   Z = fx * B / d
   ```

## Opsi penting

| Opsi | Arti |
|------|------|
| `--calib NAMA` | pilih kalibrasi (`kamera`) atau path YAML |
| `--left`, `--right` | sumber kiri & kanan (index kamera, nama, atau file) |
| `--sbs` | satu sumber berisi kiri\|kanan |
| `--sbs-layout h\|v` | arah pemisahan (default horizontal) |
| `--probe U V` | titik ukur awal (piksel citra rektifikasi kiri) |
| `--frames N` | batas jumlah frame (0 = semua) |
| `--no-gui` | proses tanpa jendela, simpan CSV + snapshot |
| `--out DIR` | folder hasil (default `out`) |
| `--algo sgbm\|bm` | algoritma stereo matching |
| `--num-disparities N` | rentang disparity (kelipatan 16, default 128) |
| `--block-size N` | ukuran blok matching (default 5) |
| `--no-median` | matikan filter median |
| `--list`, `--check` | daftar kalibrasi/kamera, validasi parameter |

## Hasil yang disimpan

`--no-gui --out hasil` (atau tombol `s`) menghasilkan:

```
left_rectified.png    citra kiri setelah rektifikasi
right_rectified.png   citra kanan setelah rektifikasi
disparity.png         disparity berwarna (piksel tidak valid hitam)
depth.png             kedalaman berwarna (dekat = hangat)
dashboard.png         tampilan 2x2 lengkap
data.npz              disparity, depth, mask valid (float32/bool)
cloud.ply             point cloud biner, satuan meter, warna dari citra kiri
measurements.csv      (mode tanpa GUI) statistik per frame
info.json             kalibrasi, konfigurasi, dan ringkasan
```

## Uji otomatis

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

Tes memakai kalibrasi di `calib/examples/` dan citra sintetis, bukan data
Anda. Tes memastikan disparity valid, `Z = f B / d`, titik pada bidang kembali
ke kedalaman yang benar, baris epipolar sejajar, dan artefak (PLY/snapshot)
terbentuk.

## Masalah umum saat kalibrasi

| Gejala | Penyebab / solusi |
|---|---|
| Sudut tidak terdeteksi | Pattern salah (pakai sudut dalam, bukan jumlah kotak), chessboard terpotong, blur, atau kontras kurang. |
| Hanya satu kamera yang mendeteksi | Posisi chessboard terlalu ke samping; pastikan seluruh papan terlihat di kedua kamera. |
| RMS > 1 px | Variasi pose kurang, papan melengkung, gambar blur, atau kamera bergeser. Ambil ulang. |
| Baseline terlihat aneh | `--square-mm` salah, atau nama file kiri/kanan tidak berpasangan. |
| Kedalaman sistematis meleset | Ukuran kotak salah, atau kamera bergerak setelah kalibrasi. |
| `dy` rektifikasi besar | Kalibrasi buruk; ulangi dengan lebih banyak sudut pandang. |
| Dua kamera tidak bisa dibuka bersamaan | Turunkan resolusi, pakai MJPG, atau pakai satu kamera stereo dengan `--sbs`. |
| Permukaan polos tidak ada kedalaman | SGBM butuh tekstur. Tambahkan pola/cahaya tidak langsung. |

## Batasan

- Dua kamera USB tidak tersinkron hardware. Untuk objek bergerak cepat bisa
  terjadi "dobel"; pengukuran statis lebih akurat.
- Baseline kecil (~10 cm) membuat galat kedalaman tumbuh kuadratik terhadap
  jarak. Pada 1 px galat disparity: 1 m sekitar ±1,6 cm, 3 m sekitar ±14 cm.
- Kedalaman terbatas `numDisparities`; default 128 berarti jarak terdekat
  sekitar `fx * B / 128` (sekitar 0,49 m untuk baseline 10,5 cm dan
  `fx` 594 px).
- Resolusi frame otomatis di-resize ke ukuran kalibrasi agar peta rektifikasi
  tetap sah.

## Repository

Remote: <https://github.com/honsda/pcv-proj-2>
