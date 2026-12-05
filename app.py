"""Sistem klasifikasi foto sepatu (berantakan / rapi) berbasis Flask.

Berdiri sendiri: tidak membaca notebook. Seluruh angka pada halaman "Tentang model" dibaca dari keluaran latih.py
(data/ekstraksi_fitur_sistem.csv, model/model_sistem.joblib, model/hasil_evaluasi.json).
"""
import base64, io, json, os, threading, time
import numpy as np
from pathlib import Path
import joblib, pandas as pd
from flask import Flask, render_template, request, jsonify
from fitur import KELAS, KOLOM_FITUR, muat_foto, ekstrak_fitur, glcm_rata2
import latih

app = Flask(__name__, static_folder="assets", static_url_path="/assets")   # folder assets/ dilayani di alamat /assets/...
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # maksimal 15 MB
EKSTENSI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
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


@app.post("/api/prediksi")
def prediksi():
    f = request.files.get("foto")
    if f is None or f.filename == "":
        return jsonify(error="Belum ada foto yang dipilih."), 400
    if Path(f.filename).suffix.lower() not in EKSTENSI:
        return jsonify(error="Format tidak didukung. Gunakan JPG, PNG, BMP, atau WEBP."), 400
    ringan = request.form.get("ringan") == "1"      # dikirim oleh halaman Kamera: lewati data visual agar lebih cepat
    t0 = time.perf_counter()
    try:
        im = muat_foto(f.read())
        fitur = ekstrak_fitur(im)
        visual = None if ringan else data_visual(im)
    except Exception:
        return jsonify(error="Foto tidak dapat dibaca atau rusak."), 400
    if YOLO_AKTIF:
        with KUNCI_YOLO:
            peluang = latih.prediksi_yolo(MODEL, [im])[0]
    else:
        p = MODEL.predict_proba(pd.DataFrame([fitur])[FITUR].values)[0]
        peluang = {k: float(v) for k, v in zip(MODEL.classes_, p)}
    label = max(peluang, key=peluang.get)
    return jsonify(label=label, keyakinan=peluang[label], peluang=peluang,
                   fitur={k: round(v, 4) for k, v in fitur.items()},
                   visual=visual,
                   waktu_ms=round((time.perf_counter() - t0) * 1000))


if __name__ == "__main__":
    app.run(debug=False, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), threaded=True)
