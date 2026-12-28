# Dasbor klasifikasi citra fundus bilateral

Prototipe penelitian lokal untuk meninjau prediksi model A4 pada pasangan citra fundus. Dasbor menampilkan delapan kategori, probabilitas pasien, bobot dan probabilitas cabang kiri, kanan, dan bilateral, serta peta LayerCAM per mata. Hasil ini belum divalidasi untuk diagnosis klinis.

## Versi Streamlit

Lihat [petunjuk aplikasi Streamlit dan bobot privat](streamlit_app/README.md) serta [hasil uji lokal](streamlit_app/HASIL_UJI.md). Gunakan streamlit_app/app.py untuk Streamlit Community Cloud.

## Menjalankan di Windows

Gunakan Python 3.11 atau 3.12 dan PowerShell di direktori repositori.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
~~~

Buka [dasbor lokal](http://127.0.0.1:8795). Hentikan server dengan Ctrl+C. Di Linux atau macOS, gunakan .venv/bin/python sebagai pengganti .venv/Scripts/python.exe.

Tanpa bobot, pengguna dapat memeriksa pratinjau prapemrosesan. Untuk mengaktifkan tombol contoh, sediakan sendiri examples/left.jpg dan examples/right.jpg. Pilih citra berbeda dari pasien yang sama, berformat JPEG atau PNG dengan batas 10 MB dan 20 megapiksel per citra.

## Mengaktifkan prediksi

Gunakan lima checkpoint tepercaya dari pelatihan A4 dengan cross-attention pada protokol resnet50_clahe_crop10_official_train3500_cv5_asl_rfs_ca_v2 di repositori fundus-training. Tempatkan berkas seperti berikut.

~~~text
weights/
  fold_0/best.pt
  fold_1/best.pt
  fold_2/best.pt
  fold_3/best.pt
  fold_4/best.pt
~~~

Sertakan run_config.json dari masing-masing fold di samping best.pt jika tersedia. Untuk menggunakan bobot di luar repositori, arahkan variabel A4_WEIGHTS ke direktori induk kelima fold sebelum memulai server.

~~~powershell
$env:A4_WEIGHTS = 'D:\model\A4'
.\.venv\Scripts\python.exe server.py
~~~

## Interpretasi

Server memproses lima model secara bergiliran pada CPU FP32. Setiap model menggabungkan logit tiga cabang dengan bobot per label sebelum menerapkan sigmoid. Keputusan positif menggunakan rerata probabilitas lima model minimal 0,5. Warna LayerCAM dinormalisasi per mata sehingga intensitasnya tidak mengukur kontribusi relatif antarmata.

## Struktur

- server.py menangani permintaan lokal, inferensi, dan visualisasi.
- runtime_asl.py memuat definisi model serta prapemrosesan yang sama dengan kode pelatihan.
- index.html, style.css, dan app.js membentuk antarmuka tanpa proses kompilasi.
- Buka Dasbor.cmd adalah pintasan Windows untuk lingkungan Python yang sudah memiliki dependensi.

Citra, data pasien, dan bobot tidak disertakan. Gunakan layanan hanya pada komputer lokal. Jangan mengunggah data pengguna atau hasil individual ke GitHub.
