"""Sistem klasifikasi foto sepatu (berantakan / rapi) berbasis Flask.

Berdiri sendiri: tidak membaca notebook. Seluruh angka pada halaman "Tentang model" dibaca dari keluaran latih.py
(data/ekstraksi_fitur_sistem.csv, model/model_sistem.joblib, model/hasil_evaluasi.json).
"""
import base64, hmac, io, ipaddress, json, os, socket, threading, time
import urllib.request
from urllib.error import URLError
from urllib.parse import urlparse
import numpy as np
from pathlib import Path
import joblib, pandas as pd
from PIL import Image
from flask import Flask, render_template, request, jsonify
from fitur import KELAS, KOLOM_FITUR, muat_foto, ekstrak_fitur, glcm_rata2
import latih

app = Flask(__name__, static_folder="assets", static_url_path="/assets")   # folder assets/ dilayani di alamat /assets/...
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # maksimal 15 MB
EKSTENSI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ESP32_DEFAULT = "http://192.168.4.1"
ESP32_UDP_PORT = 4210
ESP32_UDP_PESAN = b"SHOESENSE_DISCOVER"
LABEL_PERINGATAN = "berantakan"          # hasil ini -> LED on; selain itu -> LED off
KUNCI_ESP32 = threading.Lock()           # ESP32 melayani satu permintaan pada satu waktu
FILE_TIM = Path(__file__).parent / "data" / "tim.json"
FILE_SUARA = Path(__file__).parent / "assets" / "rapikan.mp3"   # suara pengingat saat sepatu berantakan

KETERANGAN_ALGO = {
    "SVM": ("SVM", "Support Vector Machine (SVM) dengan kernel RBF"),
    "Random Forest": ("Random Forest", "Random Forest, kumpulan pohon keputusan yang memberi suara bersama"),
    "KNN": ("KNN", "K-Nearest Neighbors (KNN), menilai foto dari tetangga terdekatnya"),
    "Decision Tree": ("Decision Tree", "Decision Tree, satu pohon keputusan"),
    "Logistic Regression": ("Logistic Regression", "Logistic Regression, model linear dengan keluaran peluang"),
    "MLP": ("MLP", "Multi-Layer Perceptron (MLP), jaringan saraf tiruan dengan lapisan tersembunyi"),
    "YOLOv8n-cls": ("YOLOv8n-cls", "YOLOv8 nano mode klasifikasi (Ultralytics), jaringan konvolusi yang membaca piksel foto langsung"),
}
INFO_FITUR = [
    ("Fitur warna (9): dihitung dari seluruh piksel foto berwarna", [
        ("mean_R", "Mean R", "Rata-rata kecerahan merah", 1), ("mean_G", "Mean G", "Rata-rata kecerahan hijau", 1),
        ("mean_B", "Mean B", "Rata-rata kecerahan biru", 1),
        ("std_R", "Std R", "Sebaran nilai merah; besar bila foto kontras", 2), ("std_G", "Std G", "Sebaran nilai hijau", 2),
        ("std_B", "Std B", "Sebaran nilai biru", 2),
        ("skew_R", "Skewness R", "Kemiringan sebaran merah; negatif bila condong gelap", 2),
        ("skew_G", "Skewness G", "Kemiringan sebaran hijau", 2), ("skew_B", "Skewness B", "Kemiringan sebaran biru", 2)]),
    ("Fitur tekstur GLCM (5): dihitung dari foto greyscale", [
        ("energi", "Energi", "Keseragaman pola; tinggi bila berulang", 2), ("entropi", "Entropi", "Keacakan tekstur; tinggi bila rumit", 2),
        ("kontras", "Kontras", "Selisih terang-gelap antar piksel bertetangga; tinggi bila banyak tepi tajam", 2),
        ("korelasi", "Korelasi", "Keterkaitan linear antar piksel bertetangga", 2),
        ("homogenitas", "Homogenitas", "Kemiripan piksel bertetangga; tinggi bila halus", 2)]),
]


def koma(v, desimal=1):
    return f"{v:.{desimal}f}".replace(".", ",")


def muat_yolo(paket):
    """Model terbaik adalah YOLO: bobot (.pt) berada di folder model/ bersama paket joblib."""
    berkas = latih.FILE_MODEL.parent / paket["bobot"]
    if not berkas.exists():
        raise SystemExit(f"Bobot YOLO tidak ditemukan: {berkas}. Jalankan:  python latih.py")
    from ultralytics import YOLO
    return YOLO(str(berkas))


def muat_model():
    """Muat model sistem; jika tidak cocok dengan versi pustaka, latih ulang dari CSV sistem."""
    if not latih.FILE_HASIL.exists() or not latih.FILE_CSV.exists():
        raise SystemExit("Hasil pelatihan belum ada. Jalankan dulu:  python latih.py")
    try:
        paket = joblib.load(latih.FILE_MODEL)
        if paket.get("jenis") == "yolo":
            return muat_yolo(paket), paket["fitur"], paket
        return paket["model"], paket["fitur"], paket
    except SystemExit:
        raise
    except Exception:
        print("Model belum ada / tidak cocok dengan pustaka ini, melatih ulang dari CSV sistem ...")
        model, fitur = latih.model_dari_csv()
        return model, fitur, joblib.load(latih.FILE_MODEL)


def siapkan_tampilan():
    h = json.loads(latih.FILE_HASIL.read_text(encoding="utf-8"))
    df = pd.read_csv(latih.FILE_CSV)
    t = h["terbaik"]; k = h["konfigurasi"]
    algo_urut = h["algoritma"]; komb_urut = list(h["kombinasi"])
    nilai = {(p["kombinasi"], p["algoritma"]): p["akurasi"] for p in h["percobaan"]}
    semua = list(nilai.values()); lo, hi = min(semua), max(semua)
    matriks = []
    for kb in komb_urut:
        baris = []
        for al in algo_urut:
            v = nilai.get((kb, al))
            if v is None:        # kombinasi tidak berlaku (SVM/MLP tidak membaca gambar utuh, YOLO tidak memakai 14 fitur)
                baris.append({"teks": "-", "alpha": "0.00", "terbaik": False})
                continue
            baris.append({"teks": koma(v * 100) + "%", "alpha": f"{0.05 + 0.55 * (v - lo) / max(hi - lo, 1e-9):.2f}",
                          "terbaik": kb == t["kombinasi"] and al == t["algoritma"]})
        matriks.append((kb, baris))
    parsial = max((p["akurasi"] for p in h["percobaan"] if 0 < p["jumlah_fitur"] < len(KOLOM_FITUR)), default=0.0)
    r = t["recall"]; rb, rr = r["berantakan"] * 100, r["rapi"] * 100
    if abs(rb - rr) < 2:
        banding = "Model mengenali foto berantakan dan foto rapi dengan tingkat yang hampir sama."
    else:
        mudah, sulit = ("berantakan", "rapi") if rb > rr else ("rapi", "berantakan")
        banding = f"Model lebih mudah mengenali foto {mudah} daripada foto {sulit}."
    judul, ket = KETERANGAN_ALGO.get(t["algoritma"], (t["algoritma"], t["algoritma"]))
    cm = np.array(t["cm"]); n = len(df)
    hasil = {"akurasi": t["akurasi"] * 100, "berantakan": rb, "rapi": rr, "percobaan": len(h["percobaan"]),
             "jumlah_fitur": t["jumlah_fitur"], "yolo": t["algoritma"] in latih.ALGORITMA_YOLO, "algoritma": t["algoritma"], "algoritma_pendek": judul, "keterangan": ket,
             "parameter": [f"{a} = {str(b).replace('.', ',')}" for a, b in t["parameter"].items()],
             "daftar_algoritma": ", ".join(algo_urut), "jumlah_algoritma": len(algo_urut),
             "tambahan": ", ".join(h["algoritma_tambahan"]), "headers": algo_urut, "jumlah_kombinasi": len([k for k in komb_urut if k != latih.KOMBINASI_GAMBAR]),
             "ulang": k["ulang_cv"], "lipatan_luar": k["lipatan_luar"], "lipatan_dalam": k["lipatan_dalam"],
             "kombinasi": t["kombinasi"], "banding": banding, "akurasi_bulat": round(t["akurasi"] * 100),
             "catatan_matriks": (f"Kombinasi fitur sebagian paling tinggi hanya mencapai {koma(parsial * 100)}%, sedangkan model "
                                 f"terbaik ({t['algoritma']}, {t['kombinasi']}) mencapai {koma(t['akurasi'] * 100)}%.")}
    cmd = {"bb": int(round(cm[0, 0])), "br": int(round(cm[0, 1])), "rb": int(round(cm[1, 0])), "rr": int(round(cm[1, 1]))}
    data = {"foto": n, "peserta": int(df["kode"].nunique()), "kelompok": int(df["kelompok"].nunique()),
            "per_kelas": df["label"].value_counts().to_dict(),
            "latih": round(n * (k["lipatan_luar"] - 1) / k["lipatan_luar"]), "uji": round(n / k["lipatan_luar"])}
    rata = df.groupby("label")[KOLOM_FITUR].mean()
    fitur_info = [{"grup": g, "baris": [{"nama": nm, "ket": kt, "b": koma(rata.loc["berantakan", c], d), "r": koma(rata.loc["rapi", c], d)}
                                        for c, nm, kt, d in baris]} for g, baris in INFO_FITUR]
    return hasil, data, matriks, cmd, fitur_info


def muat_tim():
    try:
        t = json.loads(FILE_TIM.read_text(encoding="utf-8"))
        return {"kelompok": t.get("kelompok", ""), "anggota": t.get("anggota", [])}
    except Exception:
        return {"kelompok": "", "anggota": []}


MODEL, FITUR, PAKET = muat_model()
YOLO_AKTIF = PAKET.get("jenis") == "yolo"
KUNCI_YOLO = threading.Lock()      # satu prediksi YOLO pada satu waktu (server Flask berutas banyak)
if not FILE_SUARA.exists():
    print(f"Peringatan: {FILE_SUARA} tidak ditemukan, notifikasi suara tidak aktif sampai file tersebut diletakkan di sana.")
HASIL, DATA, MATRIKS, CM, FITUR_INFO = siapkan_tampilan()


@app.get("/")
def index():
    return render_template("index.html", data=DATA, hasil=HASIL, tim=muat_tim(),
                           matriks=MATRIKS, cm=CM, fitur_info=FITUR_INFO, suara_ada=FILE_SUARA.exists())


def data_visual(im):
    """Data untuk panel visual di halaman Tes gambar: greyscale, histogram per channel, dan GLCM (skala log)."""
    arr = np.asarray(im)
    abu_img = im.convert("L")
    buf = io.BytesIO(); abu_img.save(buf, "JPEG", quality=82)
    hist = [np.histogram(arr[..., c].ravel(), bins=64, range=(0, 256))[0].tolist() for c in range(3)]
    g = glcm_rata2(np.asarray(abu_img))[:, :, 0, 0]
    return {"abu": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
            "hist": hist, "glcm": np.round(np.log(g + 1e-6), 2).tolist()}


def proses_foto(raw, ringan=False, cek_orang=False):
    """Inti prediksi: dipakai oleh unggah manual, kamera browser, dan ESP32-CAM.
    cek_orang=True (kamera browser, opsi "tunggu area kosong"): bila ada orang, foto tidak diklasifikasi dan
    hasilnya hanya {"ada_orang": True}."""
    t0 = time.perf_counter()
    try:
        im = muat_foto(raw)
    except Exception:
        raise ValueError("Foto tidak dapat dibaca atau rusak.")
    orang = ada_orang(im) if cek_orang else None
    if orang:
        return dict(ada_orang=True, orang_aktif=True, waktu_ms=round((time.perf_counter() - t0) * 1000))
    try:
        fitur = ekstrak_fitur(im)
        visual = None if ringan else data_visual(im)
    except Exception:
        raise ValueError("Foto tidak dapat dibaca atau rusak.")
    if YOLO_AKTIF:
        with KUNCI_YOLO:
            peluang = latih.prediksi_yolo(MODEL, [im])[0]
    else:
        p = MODEL.predict_proba(pd.DataFrame([fitur])[FITUR].values)[0]
        peluang = {k: float(v) for k, v in zip(MODEL.classes_, p)}
    label = max(peluang, key=peluang.get)
    return dict(label=label, keyakinan=peluang[label], peluang=peluang,
                fitur={k: round(v, 4) for k, v in fitur.items()},
                visual=visual, ada_orang=False, orang_aktif=(_ORANG["model"] is not None) if cek_orang else None,
                waktu_ms=round((time.perf_counter() - t0) * 1000))


@app.post("/api/prediksi")
def prediksi():
    f = request.files.get("foto")
    if f is None or f.filename == "":
        return jsonify(error="Belum ada foto yang dipilih."), 400
    if Path(f.filename).suffix.lower() not in EKSTENSI:
        return jsonify(error="Format tidak didukung. Gunakan JPG, PNG, BMP, atau WEBP."), 400
    ringan = request.form.get("ringan") == "1"      # dikirim oleh halaman Kamera: lewati data visual agar lebih cepat
    cek_orang = request.form.get("cek_orang") == "1"  # Kamera + "tunggu area kosong": deteksi orang dulu (YOLOv8n)
    try:
        return jsonify(proses_foto(f.read(), ringan, cek_orang))
    except ValueError as e:
        return jsonify(error=str(e)), 400


# ---------------- ESP32-CAM (firmware universal, tidak diubah) ----------------
class UrlDitolak(Exception):
    pass


@app.errorhandler(UrlDitolak)
def _url_ditolak(e):
    return jsonify(error=str(e)), 400


def host_lokal(host):
    """Alamat ESP32 hanya boleh alamat jaringan lokal (192.168.x.x, 10.x.x.x, 172.16-31.x.x) atau *.local."""
    if host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private and not (ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast)


def esp_url(u):
    u = (u or ESP32_DEFAULT).strip().rstrip("/")
    if not u.startswith(("http://", "https://")):
        u = "http://" + u
    if not host_lokal((urlparse(u).hostname or "").lower()):
        raise UrlDitolak("Alamat ESP32 harus alamat jaringan lokal (mis. http://192.168.4.1) atau berakhiran .local.")
    return u


def esp_get(url, timeout=6):
    with KUNCI_ESP32:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read(), r.headers.get_content_type()


def esp_status(base, timeout=2):
    try:
        raw, _ = esp_get(base + "/status", timeout)
        return json.loads(raw.decode("utf-8", "ignore"))
    except Exception:
        return None


def esp_cari():
    ketemu = {}
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)       # 1) UDP broadcast port 4210
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.settimeout(1.0)
    try:
        for tujuan in ("255.255.255.255", "192.168.4.255"):
            try:
                s.sendto(ESP32_UDP_PESAN, (tujuan, ESP32_UDP_PORT))
            except OSError:
                pass
        akhir = time.time() + 2.0
        while time.time() < akhir:
            try:
                data, addr = s.recvfrom(2048)
            except socket.timeout:
                break
            try:
                info = json.loads(data.decode("utf-8", "ignore"))
            except Exception:
                info = {}
            ketemu.setdefault(f"http://{info.get('ip') or addr[0]}", {"sumber": "UDP", "info": info})
    finally:
        s.close()
    for base, nama in ((ESP32_DEFAULT, "AP 192.168.4.1"), ("http://shoesense-cam.local", "mDNS")):   # 2) cek langsung
        if base not in ketemu:
            info = esp_status(base)
            if info is not None:
                ketemu[base] = {"sumber": nama, "info": info}
    return [{"url": u, **v} for u, v in ketemu.items()]


@app.get("/api/esp32/cari")
def esp32_cari():
    return jsonify(ditemukan=esp_cari())


@app.get("/api/esp32/status")
def esp32_status():
    base = esp_url(request.args.get("url"))
    info = esp_status(base, 3)
    if info is None:
        return jsonify(error=f"ESP32 tidak merespons di {base}."), 502
    return jsonify(info)


@app.post("/api/esp32/prediksi")
def esp32_prediksi():
    base = esp_url((request.get_json(silent=True) or {}).get("url"))
    try:
        raw, tipe = esp_get(base + "/capture", timeout=8)
    except (URLError, OSError, ValueError) as e:
        return jsonify(error=f"Gagal mengambil foto dari {base}/capture ({e})."), 502
    if tipe != "image/jpeg" or len(raw) < 1000:
        return jsonify(error="Balasan ESP32 bukan gambar JPEG yang valid."), 502
    try:
        hasil = proses_foto(raw, ringan=True)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    state = "on" if hasil["label"] == LABEL_PERINGATAN else "off"
    try:
        esp_get(f"{base}/led?state={state}", timeout=4)
        led = {"state": state, "ok": True}
    except Exception as e:
        led = {"state": state, "ok": False, "error": str(e)}
    hasil["foto"] = "data:image/jpeg;base64," + base64.b64encode(raw).decode()
    hasil["led"] = led
    return jsonify(hasil)


# ---------------- Pantau otomatis (kamera dipasang tetap) ----------------
# Thread di server mengambil foto dari ESP32 tiap beberapa detik, memprediksi, lalu mengatur LED.
# Berjalan terus walau halaman web ditutup. Status/LED baru berubah setelah KONFIRMASI pembacaan
# berturut-turut yang sama, supaya satu foto yang meleset tidak langsung membunyikan peringatan.
# Opsi "tunggu area kosong": sepatu hanya dinilai bila tidak ada orang dan tidak ada gerakan (orang yang
# sedang melepas atau merapikan sepatu tidak ikut dinilai). Orang dideteksi dengan YOLOv8n (yolov8n.pt di
# folder proyek, tidak mengunduh sendiri); tanpa file itu, area kosong dinilai dari gerakan saja.
KONFIRMASI = 2          # pembacaan sepatu berturut-turut yang sama sebelum status/LED berubah
KOSONG_MIN = 2          # foto berturut-turut tanpa orang dan tanpa gerakan sebelum sepatu mulai dinilai
GERAK_PIKSEL = 22       # selisih kecerahan (0-255) pada gambar kecil yang dianggap berubah
GERAK_BATAS = 0.015     # bila lebih dari 1,5% piksel berubah, dianggap ada gerakan
ORANG_CONF = 0.35       # keyakinan minimum deteksi orang
FILE_YOLO_ORANG = Path(__file__).parent / "yolov8n.pt"
_ORANG = {"model": None, "dicoba": False, "catatan": ""}


def muat_detektor_orang():
    """YOLOv8n deteksi objek (dipakai hanya kelas 'person'). Dimuat sekali; None bila yolov8n.pt tidak ada."""
    if not _ORANG["dicoba"]:
        _ORANG["dicoba"] = True
        if not FILE_YOLO_ORANG.exists():
            _ORANG["catatan"] = "yolov8n.pt tidak ditemukan di folder proyek; area kosong dinilai dari gerakan saja."
        else:
            try:
                from ultralytics import YOLO
                _ORANG["model"] = YOLO(str(FILE_YOLO_ORANG))
                _ORANG["catatan"] = "Deteksi orang aktif (YOLOv8n) dan deteksi gerakan."
            except Exception as e:
                _ORANG["catatan"] = f"Deteksi orang tidak aktif ({e}); area kosong dinilai dari gerakan saja."
    return _ORANG["model"]


def ada_orang(im):
    """True/False bila ada orang di foto; None bila detektor tidak tersedia."""
    m = muat_detektor_orang()
    if m is None:
        return None
    with KUNCI_YOLO:
        hasil = m.predict(source=im, classes=[0], conf=ORANG_CONF, imgsz=640, verbose=False)
    return len(hasil[0].boxes) > 0


def gambar_kecil(im):
    return np.asarray(im.convert("L").resize((80, 60), Image.BILINEAR), dtype=np.float32)


def ada_gerakan(a, b):
    """Bandingkan dua gambar kecil. Rata-rata kecerahan dikurangi dulu agar perubahan eksposur otomatis kamera tidak dianggap gerakan."""
    if a is None:
        return False
    d = np.abs((b - b.mean()) - (a - a.mean()))
    return float((d > GERAK_PIKSEL).mean()) > GERAK_BATAS


PANTAU = dict(aktif=False, mode=None, url=ESP32_DEFAULT, jeda=5, tunggu=True, label=None, keyakinan=0.0, status=None,
              kondisi=None, catatan="", waktu=None, led=None, galat=None, jumlah=0, gagal=0, alarm=0, riwayat=[], foto=None)
PANTAU_KUNCI = threading.Lock()
PANTAU_KENDALI = {"stop": threading.Event(), "utas": None}
JEMBATAN_TOKEN = os.environ.get("JEMBATAN_TOKEN", "")      # rahasia bersama server dan jembatan.py; kosong = jembatan nonaktif
JEMBATAN = {"mesin": None, "jeda": 5.0, "tunggu": True, "terakhir": 0.0}
JEMBATAN_KUNCI = threading.Lock()


def pantau_reset(**isi):
    with PANTAU_KUNCI:
        PANTAU.update(aktif=True, mode=None, label=None, keyakinan=0.0, status=None, kondisi=None, catatan="", waktu=None,
                      led=None, galat=None, jumlah=0, gagal=0, alarm=0, riwayat=[], foto=None)
        PANTAU.update(isi)


class PantauMesin:
    """Satu foto masuk -> kondisi area, penilaian sepatu, status stabil, dan LED yang seharusnya.
    Dipakai bersama oleh pantau lokal (server menarik foto dari ESP32) dan jembatan (laptop dekat ESP32 mengirim foto)."""

    def __init__(self, tunggu):
        self.tunggu = tunggu
        self.calon, self.berturut, self.stabil = None, 0, None
        self.sebelum, self.kosong = None, 0
        self.target = None                     # "on" / "off" setelah ada keputusan; None sebelum itu

    def proses(self, raw):
        kondisi = "menilai"
        if self.tunggu:
            im = muat_foto(raw)
            kecil = gambar_kecil(im)
            orang = ada_orang(im)
            gerak = ada_gerakan(self.sebelum, kecil)
            self.sebelum = kecil
            if orang:
                kondisi = "ada_orang"
            elif gerak:
                kondisi = "ada_gerakan"
            self.kosong = self.kosong + 1 if kondisi == "menilai" else 0
            if kondisi == "menilai" and self.kosong < KOSONG_MIN:
                kondisi = "stabilkan"                              # area sudah kosong, tetapi belum cukup lama
        if kondisi != "menilai":
            self.calon, self.berturut = None, 0                   # hitungan konfirmasi dimulai ulang setelah area kosong
            with PANTAU_KUNCI:
                PANTAU.update(kondisi=kondisi, waktu=time.strftime("%H:%M:%S"), galat=None, gagal=0,
                              jumlah=PANTAU["jumlah"] + 1, foto=raw)
            return self.target
        h = proses_foto(raw, ringan=True)
        label = h["label"]
        with PANTAU_KUNCI:
            PANTAU.update(label=label, keyakinan=h["keyakinan"], kondisi=kondisi, waktu=time.strftime("%H:%M:%S"),
                          galat=None, gagal=0, jumlah=PANTAU["jumlah"] + 1, foto=raw)
        self.calon, self.berturut = (self.calon, self.berturut + 1) if label == self.calon else (label, 1)
        if self.berturut >= KONFIRMASI:
            if self.calon != self.stabil:
                self.stabil = self.calon
                with PANTAU_KUNCI:
                    PANTAU["status"] = self.stabil
                    if self.stabil == LABEL_PERINGATAN:
                        PANTAU["alarm"] += 1
                    PANTAU["riwayat"] = ([{"waktu": time.strftime("%H:%M:%S"), "label": self.stabil}] + PANTAU["riwayat"])[:10]
            self.target = "on" if self.stabil == LABEL_PERINGATAN else "off"
        return self.target


def pantau_loop(base, jeda, tunggu, stop):
    mesin, led_kirim = PantauMesin(tunggu), None
    try:
        if tunggu:
            muat_detektor_orang()
            with PANTAU_KUNCI:
                PANTAU["catatan"] = _ORANG["catatan"]
        while not stop.is_set():
            t0 = time.time()
            try:
                raw, tipe = esp_get(base + "/capture", timeout=8)
                if tipe != "image/jpeg" or len(raw) < 1000:
                    raise ValueError("balasan bukan gambar JPEG")
                target = mesin.proses(raw)
                if target and target != led_kirim:
                    try:
                        esp_get(f"{base}/led?state={target}", timeout=4)
                        led_kirim = target
                        with PANTAU_KUNCI:
                            PANTAU["led"] = target
                    except Exception as e:
                        with PANTAU_KUNCI:
                            PANTAU["galat"] = f"LED gagal dikirim ({e}). Dicoba lagi pada pembacaan berikutnya."
            except Exception as e:
                with PANTAU_KUNCI:
                    PANTAU["gagal"] += 1
                    PANTAU["galat"] = f"Gagal mengambil/memprediksi foto dari {base} ({e})."
            stop.wait(max(0.5, jeda - (time.time() - t0)))
    finally:
        try:
            esp_get(f"{base}/led?state=off", timeout=3)      # saat berhenti, LED dimatikan
        except Exception:
            pass
        with PANTAU_KUNCI:
            PANTAU["aktif"] = False
            PANTAU["led"] = None


def pantau_hentikan():
    PANTAU_KENDALI["stop"].set()
    u = PANTAU_KENDALI["utas"]
    if u is not None and u.is_alive():
        u.join(timeout=12)


def jembatan_aktif():
    return JEMBATAN["mesin"] is not None and (time.time() - JEMBATAN["terakhir"]) < max(15.0, 3 * JEMBATAN["jeda"])


@app.post("/api/esp32/pantau/mulai")
def esp32_pantau_mulai():
    d = request.get_json(silent=True) or {}
    base = esp_url(d.get("url"))
    tunggu = bool(d.get("tunggu", True))
    try:
        jeda = min(120, max(2, float(d.get("jeda", 5))))
    except (TypeError, ValueError):
        jeda = 5.0
    if jembatan_aktif():
        return jsonify(error="Pemantauan lewat jembatan sedang berjalan. Hentikan jembatan.py dulu."), 409
    pantau_hentikan()
    JEMBATAN["mesin"] = None
    stop = threading.Event()
    pantau_reset(mode="lokal", url=base, jeda=jeda, tunggu=tunggu)
    utas = threading.Thread(target=pantau_loop, args=(base, jeda, tunggu, stop), daemon=True)
    PANTAU_KENDALI.update(stop=stop, utas=utas)
    utas.start()
    return jsonify(ok=True, url=base, jeda=jeda, tunggu=tunggu)


@app.post("/api/esp32/pantau/stop")
def esp32_pantau_stop():
    pantau_hentikan()
    return jsonify(ok=True)


@app.get("/api/esp32/pantau/status")
def esp32_pantau_status():
    with PANTAU_KUNCI:
        d = {k: v for k, v in PANTAU.items() if k != "foto"}
        d["ada_foto"] = PANTAU["foto"] is not None
    if d["mode"] == "jembatan":
        d["aktif"] = jembatan_aktif()
    return jsonify(d)


@app.get("/api/esp32/pantau/foto")
def esp32_pantau_foto():
    with PANTAU_KUNCI:
        raw = PANTAU["foto"]
    if raw is None:
        return jsonify(error="Belum ada foto."), 404
    return app.response_class(raw, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


# ---------------- Jembatan: laptop dekat ESP32 (jembatan.py) mengirim foto ke server ini ----------------
# Server deploy tidak dapat menjangkau ESP32 (192.168.4.1 hanya terlihat dari Wi-Fi ESP32). Maka jembatan.py di laptop yang
# dapat menjangkau ESP32 sekaligus internet mengambil foto dan mengirimnya ke sini. Server yang menilai (model, deteksi orang,
# konfirmasi) dan menjawab dengan LED yang seharusnya; jembatan.py yang menyalakan atau mematikan LED di ESP32.
@app.post("/api/jembatan/foto")
def jembatan_foto():
    if not JEMBATAN_TOKEN:
        return jsonify(error="Jembatan nonaktif: JEMBATAN_TOKEN belum diatur di server."), 503
    if not hmac.compare_digest(request.headers.get("X-Token", "").encode(), JEMBATAN_TOKEN.encode()):
        return jsonify(error="Token salah."), 401
    if PANTAU["aktif"] and PANTAU["mode"] == "lokal":
        return jsonify(error="Pantau lokal sedang berjalan di server. Hentikan dulu."), 409
    raw = request.get_data()
    if len(raw) < 1000:
        return jsonify(error="Isi permintaan bukan foto JPEG."), 400
    try:
        jeda = min(120.0, max(2.0, float(request.args.get("jeda", 5))))
    except ValueError:
        jeda = 5.0
    tunggu = request.args.get("tunggu", "1") != "0"
    led = request.args.get("led", "")
    try:
        with JEMBATAN_KUNCI:
            baru = (JEMBATAN["mesin"] is None or JEMBATAN["tunggu"] != tunggu
                    or time.time() - JEMBATAN["terakhir"] > max(60.0, 6 * jeda))
            if baru:
                JEMBATAN.update(mesin=PantauMesin(tunggu), tunggu=tunggu)
                pantau_reset(mode="jembatan", url="jembatan.py", jeda=jeda, tunggu=tunggu)
                if tunggu:
                    muat_detektor_orang()
                    with PANTAU_KUNCI:
                        PANTAU["catatan"] = _ORANG["catatan"]
            JEMBATAN.update(terakhir=time.time(), jeda=jeda)
            with PANTAU_KUNCI:
                PANTAU.update(aktif=True, jeda=jeda, led=led if led in ("on", "off") else None)
            target = JEMBATAN["mesin"].proses(raw)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        with PANTAU_KUNCI:
            PANTAU["gagal"] += 1
            PANTAU["galat"] = f"Gagal memproses foto dari jembatan ({e})."
        return jsonify(error="Foto tidak dapat diproses."), 400
    with PANTAU_KUNCI:
        return jsonify(ok=True, led_target=target, kondisi=PANTAU["kondisi"], label=PANTAU["label"], status=PANTAU["status"])


if __name__ == "__main__":
    app.run(debug=False, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), threaded=True)
