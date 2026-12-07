# Kalibrasi contoh

File di folder ini berasal dari data contoh dan **hanya dipakai oleh pytest**
serta demo sintetis. Aplikasi `main.py` tidak memilih file di sini secara
otomatis.

Untuk memakai kamera Anda sendiri, jalankan:

```powershell
python tools\capture_pairs.py --left 0 --right 1 --out data
python tools\calibrate_stereo.py --left-dir data/left --right-dir data/right --pattern 9 6 --square-mm 25 --name kamera
```

Hasilnya akan tersimpan di `calib/stereo_calibration_kamera.yaml`.
