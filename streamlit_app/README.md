# Dasbor A4 di Streamlit

Versi ini memakai aset index.html, style.css, app.js dan fungsi inferensi server.py yang sama dengan aplikasi asli. Komponen bridge/index.html mengirim permintaan dan menerima hasil melalui sesi Streamlit. Tidak perlu menjalankan server port 8795. Jalankan dari akar repositori fundus-dashboard.

## Menjalankan di Windows

Gunakan lingkungan Python dengan PyTorch CPU dan torchvision yang kompatibel. Jika sudah memiliki lingkungan dasbor asli, cukup tambahkan streamlit==1.69.0 di lingkungan tersebut. Contoh untuk instalasi baru di PowerShell berikut memakai lingkungan virtual.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r streamlit_app/requirements.txt
$env:A4_WEIGHTS = 'D:\model\A4'
.\.venv\Scripts\python.exe -m streamlit run streamlit_app/app.py --server.address=127.0.0.1 --server.port=8556 --browser.gatherUsageStats=false
~~~

Ganti alamat A4_WEIGHTS dengan direktori induk fold_0/best.pt sampai fold_4/best.pt. Alternatifnya, sediakan kelima folder fold di weights/ pada akar repositori dan jalankan Buka Streamlit.cmd. Akses http://127.0.0.1:8556. Tanpa lima berkas, aplikasi hanya menyediakan pratinjau. Tombol contoh hanya muncul bila examples/left.jpg dan examples/right.jpg tersedia.

## Bobot privat dan Streamlit Community Cloud

Gunakan Python 3.11 atau lebih baru. Skrip private_weights.py hanya menerima lima checkpoint A4 asli yang sesuai dengan SHA-256 eksperimen ini. Tidak ada gambar atau manifest pasien yang diperlukan untuk unggahan.

1. Masuk ke [Hugging Face](https://huggingface.co/new). Buat repositori **Model** dengan nama fundus-a4-weights pada akun sendiri dan pilih **Private**. Pastikan label Private terlihat.
2. Di [Access Tokens](https://huggingface.co/settings/tokens), buat token sementara **Fine-grained** dengan izin baca dan tulis untuk repositori tersebut saja. Jangan berikan akses ke semua repositori atau menaruh token di GitHub.
3. Buka PowerShell di akar fundus-dashboard. Ganti nama akun dan jalur bobot di bawah. Ketik atau tempel token unggah hanya ketika terminal memintanya. Input disembunyikan.

~~~powershell
python -m pip install "huggingface_hub>=1,<2"
python streamlit_app/private_weights.py NAMA_AKUN/fundus-a4-weights --weights "D:\model\A4"
~~~

4. Skrip memverifikasi setiap berkas, memeriksa status privat dan mengunggah hanya fold_0/best.pt hingga fold_4/best.pt dalam satu commit. Jika berkas tujuan sudah ada, skrip berhenti. Simpan ID commit yang ditampilkan. Sesudah berhasil, cabut token unggah dan buat token **Fine-grained** kedua dengan izin baca konten untuk repositori itu saja.
5. Di [Streamlit Community Cloud](https://share.streamlit.io), pilih Create app, repositori Kevinardhana096/fundus-dashboard, branch main, berkas streamlit_app/app.py. Buka Advanced settings lalu isi Secrets dengan format yang dicetak skrip. Ganti nilai contoh berikut.

~~~toml
[a4]
repo_id = "NAMA_AKUN/fundus-a4-weights"
revision = "ID_COMMIT_LENGKAP_MODEL_HUGGING_FACE"
token = "TOKEN_BACA_KHUSUS_REPO_MODEL"
~~~

6. Pilih akses aplikasi terbatas untuk pengujian. Repositori model privat tidak otomatis membatasi pengguna aplikasi. Setelah aplikasi berjalan, periksa Informasi model untuk memastikan 5/5 berkas tersedia, lalu uji kedua citra, prediksi dan LayerCAM.

Jika Secrets belum diisi, aplikasi menggunakan A4_WEIGHTS atau folder weights lokal. Bila bagian [a4] ada, aplikasi memuat revisi privat yang ditetapkan, memeriksa SHA-256, dan berhenti jika ada kesalahan. Berkas dapat diunduh kembali saat cache server hilang. Jangan membagikan token, menyimpan token di kode atau mengunggah secrets.toml. Gunakan hanya bobot yang Anda berhak simpan di layanan pihak ketiga.

Konfigurasi dependensi CPU dan ukur ulang RAM pada server tujuan. Aplikasi memproses satu permintaan inferensi per proses pada satu waktu. Sesi lain dapat menerima pesan sibuk.

Citra dikirim ke server Streamlit, dan komponen menyimpan keadaan dalam sesi. Jangan gunakan citra pasien yang dapat diidentifikasi untuk demonstrasi publik. Gunakan akses terbatas dan koneksi HTTPS sebelum menerima unggahan dari luar. Mode pratinjau dan LayerCAM ditujukan untuk penelitian.

## Uji kesesuaian lokal

Jalankan server baru tanpa pengguna lain. Sediakan Chrome, psutil, serta playwright untuk skrip pengujian. Gunakan indeks berkas privat dari pengujian dasbor lama. Untuk setiap ID diperlukan ID.json (group, scores, cam), ID.branches (keluaran cabang), ID_0.jpg dan ID_1.jpg (hasil LayerCAM kiri dan kanan). Foto asli dicari pada direktori Off-site Test Set/Images atau On-site Test Set/Images.

~~~powershell
python -m pip install psutil playwright
python streamlit_app/check_parity.py "D:\OIA-ODIR" "D:\referensi-privat" --port 8556
~~~

Skrip memeriksa kecocokan persis termasuk angka sebelum pembulatan dan byte JPEG. Perbedaan versi pustaka atau perangkat dapat memengaruhi pengujian tersebut. Lihat [hasil uji lokal](HASIL_UJI.md).
