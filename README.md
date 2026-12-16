# Sistem Klasifikasi Foto Sepatu (Berantakan / Rapi)

Aplikasi web Flask yang **berdiri sendiri**: seluruh proses (membaca foto, ekstraksi fitur, perbandingan algoritma,
pelatihan model) dijalankan oleh `latih.py`, tanpa memanggil notebook. Alurnya sama dengan `klasifikasi_sepatu.ipynb`:

foto -> mean/std/skewness RGB -> greyscale -> GLCM (energi, entropi, kontras, korelasi, homogenitas) -> 14 fitur
-> cross-validation bersarang (SVM dan MLP x 8 kombinasi fitur, pembagian per kelompok peserta) -> model terbaik -> model final.

Algoritma yang dibandingkan: **SVM, MLP, dan YOLO (YOLOv8n-cls)** (17 percobaan: 16 untuk SVM dan MLP, 1 untuk YOLO).
- SVM dan MLP membaca 14 fitur warna dan tekstur dari CSV, dengan GridSearch untuk mencari parameter.
- YOLO (Ultralytics, mode klasifikasi) membaca **piksel foto utuh**, bukan 14 fitur. Bobot awal pra-latih di-fine-tune pada foto
  sepatu (30 epoch, gambar 224 px), tanpa GridSearch. Pembagian lipatannya sama dengan algoritma lain.
- QDA dan Gaussian Process sudah diganti dengan YOLO.

## Fitur aplikasi
- **Tes gambar**: unggah, seret, atau tempel satu foto sepatu, lalu lihat hasil, peluang, nilai 14 fitur, dan visualisasinya.
- **Kamera**: arahkan kamera ke sepatu, tulisan RAPI atau BERANTAKAN muncul langsung di atas gambar (lihat bagian Kamera).
- **Notifikasi suara**: jika sepatu terdeteksi berantakan, suara `assets/rapikan.mp3` diputar (lihat bagian Notifikasi suara).
- **Tentang model** dan **Tentang project**: angka dibaca dari hasil pelatihan (`model/hasil_evaluasi.json`).

## Menjalankan
```
pip install -r requirements.txt
python latih.py            # sekali saja: baca foto, ekstraksi, bandingkan algoritma, latih model (cukup lama karena YOLO)
python app.py              # buka http://127.0.0.1:5000
```
Folder `foto-psd` (berisi sub-folder `berantakan` dan `rapi`) diletakkan sejajar dengan `latih.py`, atau gunakan
`python latih.py --foto <lokasi folder>`.

Jika fitur sudah diekstraksi dan tidak ingin menghitung ulang, jalankan `python latih.py --dari-csv`. Fitur SVM dan MLP dibaca
dari CSV, tetapi YOLO tetap membutuhkan foto asli (dicocokkan lewat nama file), jadi folder `foto-psd` tetap harus ada.

Opsi `latih.py`:
- `--dari-csv` melewati ekstraksi fitur dan memakai `data/ekstraksi_fitur_sistem.csv`
- `--ulang N` jumlah pengulangan cross-validation SVM dan MLP (bawaan 3)
- `--ulang-yolo N` jumlah pengulangan cross-validation YOLO (bawaan 1)
- `--epoch-yolo N` jumlah epoch pelatihan YOLO (bawaan 30)
- `--tanpa-yolo` melewati YOLO (hanya SVM dan MLP, tidak perlu foto saat `--dari-csv`)
- `--pembagian acak` pembagian acak biasa (bawaan: per kelompok peserta)

Pelatihan YOLO: 5 lipatan x 1 pengulangan = 5 kali latih, ditambah 1 kali untuk model final bila YOLO menang. Setiap kali latih
menampilkan epoch 1/30 sampai 30/30. Bobot awal `yolov8n-cls.pt` diunduh otomatis oleh Ultralytics saat pertama kali (perlu internet)
dan tersimpan di folder proyek.

Jika `model/model_sistem.joblib` tidak cocok dengan versi pustaka Anda, `app.py` melatih ulang model final dari CSV sistem.
Ini hanya berlaku bila model terbaiknya SVM atau MLP; bila YOLO, jalankan ulang `python latih.py`.

## Kamera (streaming langsung)
Buka tab **Kamera**, tekan **Mulai kamera**, lalu izinkan akses kamera pada browser. Cara kerjanya:

1. Browser mengambil gambar dari kamera, mengecilkannya hingga lebar maksimal 640 px, lalu mengirimnya ke
   `POST /api/prediksi` dengan isian `ringan=1` (server melewati data visual agar lebih cepat).
2. Server memakai model yang sama dengan tab Tes gambar. Frame berikutnya dikirim setelah hasil frame sebelumnya
   diterima, sehingga tidak menumpuk (sekitar 5 sampai 6 frame per detik, bergantung pada komputer).
3. Peluang dari 5 frame terakhir dirata-ratakan agar tulisan tidak berkedip. Hasilnya tampil sebagai lencana di
   pojok gambar (hijau untuk RAPI, merah muda untuk BERANTAKAN) beserta persentase keyakinan.
4. Kamera berhenti saat tombol **Hentikan kamera** ditekan, saat pindah tab, atau saat halaman ditutup.

Catatan:
- Browser hanya mengizinkan kamera pada `http://127.0.0.1` / `http://localhost` atau alamat `https`. Membuka aplikasi dari
  ponsel lewat alamat IP jaringan (`http://192.168.x.x:5000`) tidak akan memunculkan kamera kecuali memakai HTTPS.
- Model hanya dilatih pada foto sepatu, sehingga benda lain tetap akan diberi label rapi atau berantakan. Hasil paling baik
  bila sepatu memenuhi sebagian besar gambar dengan pencahayaan dan jarak seperti data latih.
- Frame hanya dikirim ke server lokal untuk dianalisis dan tidak disimpan.

## Notifikasi suara
Letakkan file suara Anda di `assets/rapikan.mp3` (folder `assets` sejajar dengan `app.py`). Folder dan file ini tidak ikut
disertakan; buat sendiri. Tidak perlu memulai ulang server, file dibaca saat halaman dimuat.

- **Tes gambar**: suara diputar satu kali setiap hasilnya berantakan.
- **Kamera**: suara diputar saat sepatu mulai terbaca berantakan, lalu diulang tiap 8 detik selama masih berantakan.
  Setelah kembali rapi, suara berhenti diulang. Jarak minimal 3 detik antarsuara mencegah suara bertumpuk.
- Kotak centang **Bunyikan pengingat saat berantakan** di kedua halaman dapat mematikan suara. Suara juga berhenti saat kamera dihentikan.
- Jika file tidak ada, aplikasi tetap berjalan dan halaman menampilkan keterangan bahwa suara tidak aktif.
- Browser hanya mengizinkan suara setelah Anda berinteraksi dengan halaman (misalnya menekan **Mulai kamera** atau **Pilih foto**).
  Jika suara ditahan, halaman menampilkan keterangan dan suara berbunyi setelah Anda mengklik halaman.

## ESP32-CAM (kamera dipasang tetap)
Tab **ESP32-CAM** mengambil foto dari ESP32-CAM kelas (firmware universal, **tidak diubah**: `GET /capture`, `/status`, `/led?state=on|off`,
dan UDP broadcast port 4210). Server Flask yang menarik foto, jadi tidak ada masalah CORS di browser.

- **Cari Otomatis**: UDP broadcast port 4210, lalu mengecek `192.168.4.1` dan `shoesense-cam.local`. Alamat bawaan `http://192.168.4.1`.
- **Ambil Foto & Prediksi dari ESP32**: satu foto, langsung diprediksi. LED ESP32 menyala bila berantakan, mati bila rapi.
- **Mulai Pantau Otomatis**: server mengambil foto tiap 3, 5, 10, atau 30 detik, memprediksi, dan mengatur LED. Berjalan terus walau halaman ditutup.
  Status dan LED baru berubah setelah 2 pembacaan berturut-turut yang sama, dan LED hanya dikirim saat statusnya berubah.
  Ini serangkaian foto diam, bukan video (ESP32 hanya menyediakan `/capture`).
- **Tunggu area kosong** (bawaan aktif): sepatu hanya dinilai bila tidak ada orang dan tidak ada gerakan selama 2 foto berturut-turut,
  sehingga orang yang sedang melepas atau merapikan sepatu tidak ikut dinilai. Orang dideteksi dengan YOLOv8n; letakkan file
  `yolov8n.pt` (sekitar 6 MB) di folder proyek sejajar dengan `app.py`. Tanpa file itu, area kosong dinilai dari gerakan saja.

Catatan: aplikasi harus dijalankan di laptop yang tersambung ke Wi-Fi `ShoeSense-CAM` (atau satu jaringan dengan ESP32). Server di internet
tidak dapat menjangkau `192.168.4.1`. Di dalam Docker, UDP broadcast biasanya tidak sampai ke jaringan; isi alamat ESP32 secara manual.
Jangan buka aplikasi ini ke internet publik, karena server mengambil alamat yang diketik pengguna.

### Situs yang di-deploy: jembatan.py
Server deploy tidak dapat menjangkau ESP32 (alamat `192.168.4.1` hanya terlihat dari Wi-Fi ESP32). Solusinya `jembatan.py`, skrip kecil
di laptop yang dapat menjangkau **ESP32 dan internet sekaligus**. Skrip mengambil foto dari ESP32, mengirimnya ke server deploy, lalu
menyalakan atau mematikan LED sesuai jawaban server. Penilaian (model, deteksi orang, konfirmasi) tetap dilakukan server, dan
hasilnya tampil di tab ESP32-CAM situs yang di-deploy.

1. **Server**: buat file `.env` di samping `docker-compose.yml` berisi `JEMBATAN_TOKEN=<rahasia panjang>` (jangan di-commit; `.env` sudah
   diabaikan Git), lalu `docker compose up -d --build`. Tanpa token, jembatan nonaktif.
2. **Laptop dekat ESP32** (hanya butuh Python, tanpa paket tambahan):
   ```
   python jembatan.py --server https://domain-anda --token <rahasia yang sama>
   ```
   Opsi: `--esp` alamat ESP32 (bawaan `http://192.168.4.1`), `--jeda` detik antarfoto (bawaan 5), `--tanpa-tunggu` untuk menonaktifkan
   tunggu area kosong. Token boleh juga lewat variabel lingkungan `JEMBATAN_TOKEN`.
3. Laptop itu harus menjangkau ESP32 **dan** internet: pindahkan ESP32 ke Wi-Fi kelas (panduan kelas bagian 5) lalu pakai
   `--esp http://shoesense-cam.local` atau IP-nya, atau sambungkan laptop ke `ShoeSense-CAM` sambil memakai internet dari kabel LAN atau tethering.
4. Gunakan alamat `https` agar token tidak terkirim polos.

Server menolak alamat ESP32 yang bukan jaringan lokal (`192.168.x.x`, `10.x.x.x`, `172.16-31.x.x`, atau `*.local`).

## Perbedaan keluaran sistem dan notebook
| | Notebook | Sistem |
|---|---|---|
| CSV fitur | `ekstraksi_fitur_foto_v2.csv` (17 kolom) | `data/ekstraksi_fitur_sistem.csv` (18 kolom, ditambah `kelompok`) |
| Model | `model_sepatu.joblib` | `model/model_sistem.joblib` (+ `model/model_yolo.pt` bila YOLO terbaik) |
| Hasil evaluasi | tampil di notebook | `model/hasil_evaluasi.json` (dibaca halaman "Tentang model") |

## Struktur
- `latih.py` pipeline lengkap (pembacaan foto sampai penyimpanan model, termasuk cross-validation dan pelatihan YOLO)
- `fitur.py` ekstraksi fitur
- `app.py` server, endpoint `POST /api/prediksi` (dipakai Tes gambar dan Kamera), endpoint `/api/esp32/...` (ESP32-CAM dan pantau otomatis), dan penyaji folder `assets/`
- `assets/rapikan.mp3` suara pengingat saat berantakan (disediakan sendiri)
- `jembatan.py` pengirim foto ESP32 ke server deploy (dijalankan di laptop dekat ESP32)
- `templates/index.html` antarmuka (Tes gambar, Kamera, ESP32-CAM, Tentang model, Tentang project)
- `data/tim.json` nama kelompok dan anggota
- `model/` keluaran pelatihan: `model_sistem.joblib`, `hasil_evaluasi.json`, dan `model_yolo.pt` (hanya bila YOLO terbaik)
