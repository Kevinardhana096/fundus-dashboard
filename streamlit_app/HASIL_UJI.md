# Hasil uji lokal A4

Pengujian interaktif pada Windows melalui Chrome tanpa tampilan, satu sesi berurutan. Server Streamlit 1.69.0 menggunakan Python 3.14.6, PyTorch 2.13.0, torchvision 0.28.0, lima checkpoint A4 pada CPU FP32. Acuan berupa keluaran tersimpan dari dasbor asli pada citra identik. Uji ini menggunakan enam pasangan, tiga dari setiap kelompok uji OIA-ODIR, tanpa pelatihan ulang.

| Urutan | Kelompok | Target LayerCAM | Prediksi (detik) | LayerCAM (detik) | Puncak RSS prediksi (MiB) | Puncak RSS LayerCAM (MiB) |
|---|---|---|---:|---:|---:|---:|
| 1 | On-site | G | 31,01 | 21,02 | 695,8 | 1.645,7 |
| 2 | Off-site | N | 13,46 | 20,49 | 553,1 | 1.397,1 |
| 3 | Off-site | C | 28,84 | 34,56 | 471,3 | 1.070,1 |
| 4 | Off-site | G | 13,50 | 21,37 | 551,7 | 1.250,3 |
| 5 | On-site | N | 15,01 | 21,93 | 539,9 | 1.190,5 |
| 6 | On-site | H | 13,45 | 25,59 | 606,0 | 1.225,4 |

- Seluruh 48 probabilitas dan 48 keputusan cocok dengan keluaran dasbor asli. Bobot, probabilitas cabang dan skor pasien juga identik pada setiap fold dan rerata lima model. Kedua belas gambar LayerCAM cocok hingga tingkat byte JPEG untuk satu label terpilih per pasangan.
- Penolakan unggahan identik, peringatan konflik, pemilih fold serta tampilan 390 piksel diperiksa. Uji terpisah tanpa bobot memakai dua PNG sintetis untuk memeriksa pratinjau dan pengaturan ulang.
- RSS proses server diamati setiap sekitar 50 milidetik dengan psutil. Puncak working set yang tercatat oleh Windows mencapai 1.648,7 MiB. Memori privat teralokasi tertinggi yang teramati mencapai 2.613,1 MiB. Keduanya mengukur aspek memori berbeda dan tidak dijumlahkan. Browser dan sistem operasi tidak termasuk.
- Durasi diukur sejak perintah prediksi atau pemilihan label hingga antarmuka siap kembali. Permintaan pertama mencakup pemuatan pustaka. Pengukuran dapat dipengaruhi beban komputer dan kecepatan penyimpanan.
- Hasil terbatas pada kesesuaian implementasi untuk enam pasangan. Belum ada pengujian lingkungan hosting, akses serentak, seluruh label LayerCAM per pasien, atau citra berukuran maksimum. Kapasitas RAM produksi perlu diukur ulang di lingkungan tujuan.
