# PCV Project 2 — Stereo Depth Camera

Program stereo vision dengan OpenCV: rektifikasi dua kamera, stereo matching
(SGBM), kedalaman per piksel, pengukuran jarak dengan klik mouse, dan ekspor
point cloud. Kalibrasi stereo yang dipakai berasal dari
`stereo_calibration_param.zip` (dua rig: **abrar** dan **yuke**).

![Dashboard stereo depth](docs/demo.png)

## Fitur

- **Dua kamera USB** (`--left 0 --right 1`) atau **satu kamera/video** yang
  sudah digabung kiri|kanan (`--sbs`).
- Rektifikasi otomatis memakai `R1, R2, P1, P2` dari file kalibrasi.
- Disparity SGBM (bisa diganti StereoBM) + filter median + validasi area.
- Kedalaman `Z = f x B / d`, otomatis mengikuti satuan file kalibrasi
  (meter / sentimeter / milimeter).
- Klik citra untuk mengukur jarak titik; jarak kotak tengah ditampilkan terus.
- Garis bantu horizontal untuk membuktikan pasangan titik ada di baris yang sama.
- Ekspor snapshot: citra rektifikasi, disparity, depth, dashboard, data NPZ,
  dan point cloud `.ply` (meter).
- Mode tanpa GUI yang menulis CSV pengukuran per frame.
- Uji otomatis (`pytest`) memakai citra stereo sintetis, jadi bisa diverifikasi
  tanpa kamera.

## Struktur folder

```
main.py                     CLI utama (GUI + mode tanpa GUI)
stereo/
  calibration.py            baca YAML OpenCV, peta rektifikasi, validasi
  depth.py                  SGBM/BM, disparity -> kedalaman, pengukuran
  sources.py                kamera / video / gambar, split kiri|kanan
  synth.py                  render scene stereo sintetis untuk demo & tes
  ui.py                     dashboard 2x2, pewarnaan, interaksi mouse
  export.py                 snapshot PNG, NPZ, PLY, CSV
calib/
  stereo_calibration_abrar.yaml
  stereo_calibration_yuke.yaml
tools/
  check_calibration.py      cek konsistensi parameter
  make_demo_images.py       buat pasangan citra sintetis
  rectify_check.py          bukti rektifikasi dengan fitur ORB
samples/                    contoh citra demo sintetis (tanpa kamera)
docs/demo.png               tangkapan layar dashboard
tests/                      pytest: kalibrasi, depth, rektifikasi, sumber, UI
```

## Instalasi

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`pygrabber` (Windows) dipakai hanya untuk menampilkan/memilih nama kamera.
Tanpa itu program tetap jalan memakai index kamera.

## Cepat mulai

Coba tanpa kamera memakai citra sintetis:

```powershell
python tools\make_demo_images.py --calib abrar --out samples
python main.py --calib abrar --left samples\demo_abrar_left.png --right samples\demo_abrar_right.png
```

Dua kamera:

```powershell
python main.py --calib abrar --left 0 --right 1
```

Satu kamera dengan gambar kiri|kanan (atau video rekaman stereo):

```powershell
python main.py --calib abrar --sbs 0
python main.py --calib abrar --sbs video_stereo.mp4
```

Dua file video terpisah:

```powershell
python main.py --calib yuke --left kiri.mp4 --right kanan.mp4
```

Mode tanpa jendela (memproses video dan menyimpan hasil):

```powershell
python main.py --calib abrar --sbs video_stereo.mp4 --no-gui --frames 120 --out hasil --probe 320 240
```

## Kalibrasi yang tersedia

| Nama  | Baseline | Fokus (fx) | Satuan translasi | Catatan |
|-------|----------|------------|------------------|---------|
| abrar | 10.54 cm | 594.42 px  | meter            | `T = [-0.098, 0.003, 0.039]` |
| yuke  | 10.36 cm | 400.66 px  | sentimeter       | `T = [-10.27, 0.19, -1.31]` |

Satuan dideteksi dari panjang translasi: `< 1` → meter, `< 50` → sentimeter,
selain itu milimeter. Kedalaman di layar selalu ditampilkan dalam cm/m.

Menambah kalibrasi baru: taruh file YAML OpenCV dengan nama
`calib/stereo_calibration_<nama>.yaml`, lalu:

```powershell
python main.py --list
python main.py --check --calib <nama>
```

File wajib memuat `mtx_left, dist_left, mtx_right, dist_right, R, T, R1, R2,
P1, P2, Q, image_size` (format keluaran `cv2.stereoCalibrate` +
`cv2.stereoRectify`).

## Cara kerja

1. **Kalibrasi** — `K` dan koefisien distorsi tiap kamera, pose relatif `R, T`,
   serta hasil rektifikasi `R1, R2, P1, P2, Q`.
2. **Rektifikasi** — `cv2.initUndistortRectifyMap(K, dist, R1, P1[:, :3])`
   memetakan citra mentah ke citra sejajar. Setelah ini, titik yang sama
   berada pada baris yang sama (`y` kiri = `y` kanan).
3. **Disparity** — StereoSGBM pada citra abu-abu hasil rektifikasi.
   Piksel yang tidak cocok ditandai tidak valid, lalu filter median diterapkan.
4. **Kedalaman** — untuk kamera terrektifikasi:

   ```
   Z = fx * B / d
   ```

   dengan `fx = P1[0,0]`, `B = -P2[0,3] / P2[0,0]`, dan `d` disparity (piksel).
   `Q` juga konsisten: `1 / Q[3,2] = B` dan `Q[2,3] = fx`.
5. **Point cloud** — tiap piksel valid diubah ke 3D:
   `X = (u - cx) Z / fx`, `Y = (v - cy) Z / fy`, `Z` seperti di atas,
   lalu dikonversi ke meter saat diekspor.

Catatan: `Z` adalah jarak sepanjang sumbu optik **citra rektifikasi**. Kalau
rotasi rektifikasi besar (seperti rig *abrar*, `R1` ≈ 22°), nilai `Z` sebuah
bidang datar bisa sedikit berbeda dari jarak tegak lurus kamera asli. Ini
normal dan konsisten dengan model `Z = f B / d`.

## Validasi kalibrasi

`python main.py --check` menguji bentuk matriks, ortogonalitas rotasi,
konsistensi `Q` dengan baseline, dan kesalahan baris epipolar dari proyeksi
titik 3D sintetis:

```
=== Kalibrasi 'abrar' ===
    citra 640x480, baseline 0.1054 m, f 594.42 px
    [OK] det(R) = 1: 1.000000
    [OK] Q konsisten dengan baseline: 0.1054 vs 0.1054
    [OK] epipolar rata-rata < 0.5 px: 0.358 px
    [OK] epipolar maksimum < 2 px: 1.352 px

=== Kalibrasi 'yuke' ===
    citra 640x480, baseline 10.3572 cm, f 400.66 px
    [OK] Q konsisten dengan baseline: 10.3572 vs 10.3572
    [OK] epipolar rata-rata < 0.5 px: 0.212 px
    [OK] epipolar maksimum < 2 px: 1.297 px
```

Untuk membuktikan rektifikasi pada citra nyata, cocokkan fitur ORB pada
pasangan citra hasil rektifikasi:

```powershell
python tools\rectify_check.py --calib abrar --left kiri.png --right kanan.png
python tools\rectify_check.py --calib abrar --sbs video_stereo.mp4 --frame 30
```

Keluaran: statistik `|dy|` (median, rata-rata, p95, maks) dan gambar
`out/rectify_check.png` berisi kedua citra rektifikasi, garis bantu horizontal,
dan titik-titik fitur berpasangan.

## Kontrol keyboard (mode GUI)

| Tombol | Fungsi |
|--------|--------|
| `q` / `Esc` | keluar |
| klik kiri | ukur jarak pada titik tersebut |
| `s` | simpan snapshot ke `out/snapshots/` |
| `spasi` | bekukan / lanjutkan frame |
| `r` | hapus titik ukur |
| `g` | tampil/sembunyikan garis bantu |
| `c` | ganti colormap (turbo/jet/inferno/viridis) |
| `m` | filter median on/off |
| `a` | ganti algoritma SGBM ↔ StereoBM |

## Opsi penting

| Opsi | Arti |
|------|------|
| `--calib NAMA` | pilih kalibrasi (`abrar`, `yuke`, atau path YAML) |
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

Tes merender dua bidang bertekstur (1,2 m dan 3 m) memakai parameter
kalibrasi asli, lalu memastikan disparity valid, `Z = f B / d`, titik pada
bidang kembali ke kedalaman 1,2 m, baris epipolar sejajar, dan artefak
(PLY/CSV/snapshot) terbentuk.

## Batasan & tips

- **Sinkronisasi**: dua kamera USB tidak tersinkron hardware. Objek yang
  bergerak cepat bisa tampak "dobel"; untuk pengukuran statis lebih akurat.
- **Bandwidth USB**: program meminta MJPG 640x480. Jika dua kamera gagal
  dibuka bersamaan, coba `--sbs` dengan satu kamera stereo atau turunkan
  resolusi.
- **Permukaan polos** (dinding/tembok tanpa tekstur) tidak punya fitur untuk
  SGBM. Tambahkan tekstur/cahaya tidak langsung.
- **Baseline kecil (~10 cm)** membuat galat kedalaman tumbuh kuadratik
  terhadap jarak. Pada 1 px galat disparity: 1 m → ±1,6 cm, 3 m → ±14 cm.
- Kedalaman terbatas `numDisparities`; default 128 berarti jarak terdekat
  sekitar `fx * B / 128` (≈0,49 m untuk abrar).
- Resolusi frame otomatis di-resize ke ukuran kalibrasi (640x480) agar peta
  rektifikasi tetap sah.

## Repository

Remote: <https://github.com/honsda/pcv-proj-2>
