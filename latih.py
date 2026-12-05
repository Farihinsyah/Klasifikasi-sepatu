"""Pipeline mandiri sistem klasifikasi foto sepatu (berantakan / rapi).

Alur sama dengan notebook klasifikasi_sepatu.ipynb, tetapi berdiri sendiri (notebook tidak dipanggil):
  1. membaca foto dari folder        5. cross-validation bersarang (SVM, MLP) + cross-validation YOLO (klasifikasi gambar utuh)
  2. ekstraksi 14 fitur              6. memilih model terbaik
  3. menyimpan fitur ke CSV          7. melatih model final pada seluruh data
  4. kelompok peserta (foto identik) 8. menyimpan model dan hasil evaluasi

Keluaran sistem dibedakan dari keluaran notebook:
  data/ekstraksi_fitur_sistem.csv   (notebook: ekstraksi_fitur_foto_v2.csv)
  model/model_sistem.joblib         (notebook: model_sepatu.joblib)
  model/hasil_evaluasi.json         (dibaca aplikasi web untuk halaman "Tentang model")

Pemakaian:
  python latih.py                        # foto dari folder foto-psd (sejajar dengan file ini)
  python latih.py --foto D:\\data\\foto-psd
  python latih.py --dari-csv             # lewati ekstraksi, pakai data/ekstraksi_fitur_sistem.csv
"""
import argparse, hashlib, json, re, shutil, tempfile, time, warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from PIL import Image
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from fitur import (UKURAN_MAKS, LEVEL_GLCM, KELAS, KOLOM_WARNA, KOLOM_TEKSTUR, KOLOM_FITUR,
                   muat_foto, ekstrak_fitur)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ KONFIGURASI (sama dengan notebook)
BASE = Path(__file__).parent
FOLDER_DATA = BASE / "foto-psd"          # folder foto; berisi sub-folder berantakan dan rapi
EKSTENSI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PEMBAGIAN = "kelompok"                   # "kelompok" = foto satu peserta tidak dipisah antara latih dan uji; "acak" = acak biasa
ULANG_CV = 3                             # pengulangan cross-validation luar
LIPATAN_LUAR, LIPATAN_DALAM = 5, 3
SEED = 42
FILE_CSV = BASE / "data" / "ekstraksi_fitur_sistem.csv"
FILE_MODEL = BASE / "model" / "model_sistem.joblib"
FILE_HASIL = BASE / "model" / "hasil_evaluasi.json"
FILE_YOLO = BASE / "model" / "model_yolo.pt"     # bobot YOLO final (dipakai bila YOLO menjadi model terbaik)
EPOCH_YOLO = 30                          # epoch pelatihan YOLO (tiap lipatan dan model final)
ULANG_YOLO = 1                           # pengulangan cross-validation YOLO (mahal, bawaan 1)
UKURAN_YOLO = 224                        # ukuran gambar masukan YOLO-cls
BATCH_YOLO = 16
KOMBINASI_GAMBAR = "Gambar utuh (YOLO)"  # YOLO membaca piksel foto langsung, bukan 14 fitur


# ------------------------------------------------------------------ 1. membaca foto
def kode_dari_nama(nama):
    m = re.match(r"\s*(\d+-\d+)", nama)
    return m.group(1) if m else nama.split()[0]


def daftar_foto(folder=FOLDER_DATA):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder foto tidak ditemukan: {folder}\n"
                                "Letakkan folder foto-psd (berisi berantakan dan rapi) sejajar dengan latih.py, "
                                "atau gunakan --foto <lokasi folder>.")
    baris = []
    for kelas in KELAS:
        for f in sorted((folder / kelas).iterdir()):
            if f.suffix.lower() in EKSTENSI:
                with Image.open(f) as im:
                    lebar, tinggi = im.size
                baris.append({"path": f, "filename": f.name, "label": kelas, "kode": kode_dari_nama(f.name),
                              "md5": hashlib.md5(f.read_bytes()).hexdigest(), "lebar": lebar, "tinggi": tinggi})
    return pd.DataFrame(baris)


def ringkas_foto(df_foto):
    print(f"Total foto: {len(df_foto)} | peserta (kode) unik: {df_foto.kode.nunique()}")
    print(df_foto.groupby("label").size().rename("jumlah foto").to_string())
    print(f"Ukuran asli foto: lebar {df_foto.lebar.min()}-{df_foto.lebar.max()} px, tinggi {df_foto.tinggi.min()}-{df_foto.tinggi.max()} px")
    dup = df_foto[df_foto.duplicated("md5", keep=False)]
    print(f"Foto identik (isi file sama): {dup.md5.nunique()} kelompok, melibatkan {len(dup)} file")


# ------------------------------------------------------------------ 2-3. ekstraksi fitur dan CSV
def ekstrak_semua(df_foto):
    t0 = time.time(); baris = []
    for i, r in enumerate(df_foto.itertuples(), 1):
        baris.append({"filename": r.filename, "kode": r.kode, **ekstrak_fitur(muat_foto(r.path)), "label": r.label})
        if i % 40 == 0 or i == len(df_foto):
            print(f"  {i}/{len(df_foto)} foto diproses ({time.time() - t0:.0f} dtk)", flush=True)
    return pd.DataFrame(baris)[["filename", "kode"] + KOLOM_FITUR + ["label"]]


# ------------------------------------------------------------------ 4. kelompok peserta (union-find)
def kelompok_peserta(df_foto):
    """Kode peserta yang berbagi foto identik digabung menjadi satu kelompok. Mengembalikan {nama file: kelompok}."""
    induk = {k: k for k in df_foto.kode.unique()}
    def cari(x):
        while induk[x] != x:
            induk[x] = induk[induk[x]]; x = induk[x]
        return x
    for _, grup in df_foto.groupby("md5"):
        kode = grup.kode.unique()
        for k in kode[1:]:
            induk[cari(k)] = cari(kode[0])
    return {f: cari(k) for f, k in zip(df_foto.filename, df_foto.kode)}


def pembagi(n_lipatan, seed, pembagian=PEMBAGIAN):
    if pembagian == "kelompok":
        return StratifiedGroupKFold(n_lipatan, shuffle=True, random_state=seed)
    return StratifiedKFold(n_lipatan, shuffle=True, random_state=seed)


# ------------------------------------------------------------------ 5. kombinasi fitur dan algoritma
KOMBINASI_FITUR = {
    "Mean RGB":         [f"mean_{k}" for k in "RGB"],
    "Std RGB":          [f"std_{k}" for k in "RGB"],
    "Skewness RGB":     [f"skew_{k}" for k in "RGB"],
    "Mean+Std":         [f"{s}_{k}" for s in ("mean", "std") for k in "RGB"],
    "Warna (9)":        KOLOM_WARNA,
    "Tekstur GLCM (5)": KOLOM_TEKSTUR,
    "Entropi+Kontras":  ["entropi", "kontras"],
    "Semua (14)":       KOLOM_FITUR,
}
# Algoritma berbasis fitur (14 fitur warna + tekstur). QDA dan Gaussian Process diganti dengan dua varian YOLO.
ALGORITMA = {
    "SVM":              (SVC(),                                  {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1]}),
    "MLP":              (MLPClassifier(max_iter=2000, random_state=SEED), {"clf__hidden_layer_sizes": [(16,), (32,)], "clf__alpha": [1e-3, 1e-1, 1.0]}),
}
# YOLO (Ultralytics) mode klasifikasi: bobot awal pra-latih, di-fine-tune pada foto sepatu. Tanpa GridSearch.
ALGORITMA_YOLO = {
    "YOLOv8n-cls": "yolov8n-cls.pt",
}
ALGORITMA_TAMBAHAN = {}                  # dikosongkan; dipertahankan agar hasil_evaluasi.json tetap memuat kunci "algoritma_tambahan"


def buat_pipeline(clf):
    return Pipeline([("scaler", StandardScaler()), ("clf", clone(clf))])


def cv_bersarang(df, clf, grid, kolom, ulang=ULANG_CV, pembagian=PEMBAGIAN):
    """Akurasi rata-rata cross-validation bersarang 5 lipatan x ulang, plus confusion matrix rata-rata."""
    y = df["label"].to_numpy(dtype=object); g = df["kelompok"].to_numpy(dtype=object)
    X = df[kolom].values; akurasi = []; daftar_cm = []
    for r in range(ulang):
        pred = np.empty(len(y), dtype=object)
        for tr, te in pembagi(LIPATAN_LUAR, SEED + r, pembagian).split(X, y, g):
            gs = GridSearchCV(buat_pipeline(clf), grid, cv=pembagi(LIPATAN_DALAM, SEED + 100 + r, pembagian),
                              scoring="accuracy", n_jobs=-1)
            gs.fit(X[tr], y[tr], groups=g[tr])
            pred[te] = gs.predict(X[te])
        akurasi.append(float((pred == y).mean()))
        daftar_cm.append(pd.crosstab(pd.Series(y, name="aktual"), pd.Series(pred, name="prediksi"))
                         .reindex(index=KELAS, columns=KELAS, fill_value=0).values)
    return float(np.mean(akurasi)), float(np.std(akurasi)), np.mean(daftar_cm, axis=0)


def jalankan_percobaan(df, algoritma, ulang=ULANG_CV, pembagian=PEMBAGIAN):
    t0 = time.time(); hasil = []; total = len(KOMBINASI_FITUR) * len(algoritma); n = 0
    print(f"Pembagian: {pembagian} | cross-validation bersarang {LIPATAN_LUAR} lipatan x {ulang} pengulangan | {total} percobaan")
    for nama_komb, kolom in KOMBINASI_FITUR.items():
        for nama_algo, (clf, grid) in algoritma.items():
            n += 1
            akurasi, std, cm = cv_bersarang(df, clf, grid, kolom, ulang, pembagian)
            hasil.append({"kombinasi": nama_komb, "algoritma": nama_algo, "jumlah_fitur": len(kolom),
                          "akurasi": akurasi, "std": std, "cm": cm.tolist()})
            print(f"[{n:2d}/{total}] {nama_komb:18s} {nama_algo:20s} akurasi={akurasi:.3f}   ({time.time() - t0:.0f} dtk)", flush=True)
    print(f"\nSelesai dalam {time.time() - t0:.0f} detik.")
    return pd.DataFrame(hasil)


# ------------------------------------------------------------------ 5b. YOLO (klasifikasi gambar)
def _yolo():
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("Pustaka ultralytics belum terpasang. Jalankan:  pip install ultralytics\n"
                         "atau jalankan latih.py dengan opsi --tanpa-yolo.")
    return YOLO


def siapkan_cache_gambar(df, peta_path, folder):
    """Foto diproses dengan muat_foto (sama seperti aplikasi) lalu disimpan sebagai JPEG. Mengembalikan daftar path."""
    folder.mkdir(parents=True, exist_ok=True)
    jalur = []
    for i, nama in enumerate(df["filename"]):
        tujuan = folder / f"{i:04d}.jpg"
        muat_foto(peta_path[nama]).save(tujuan, "JPEG", quality=95)
        jalur.append(tujuan)
    return jalur


def _susun_dataset(folder, jalur, y, idx_latih, idx_uji):
    """Susunan folder klasifikasi Ultralytics: train/<kelas>/*.jpg dan val/<kelas>/*.jpg."""
    if folder.exists():
        shutil.rmtree(folder)
    for bagian, idx in (("train", idx_latih), ("val", idx_uji)):
        for k in KELAS:
            (folder / bagian / k).mkdir(parents=True, exist_ok=True)
        for i in idx:
            shutil.copy(jalur[i], folder / bagian / y[i] / jalur[i].name)


def _latih_yolo(bobot_awal, dataset, proyek, epoch, seed):
    """Fine-tune YOLO-cls. Mengembalikan path last.pt (bukan best.pt, agar tidak memilih epoch berdasarkan data uji)."""
    YOLO = _yolo()
    m = YOLO(bobot_awal)
    m.train(data=str(dataset), epochs=epoch, imgsz=UKURAN_YOLO, batch=BATCH_YOLO, seed=seed, workers=0,
            patience=0, plots=False, verbose=False, project=str(proyek), name="latih", exist_ok=True)
    return Path(m.trainer.last)


def prediksi_yolo(model, sumber):
    """sumber: daftar path atau PIL.Image. Mengembalikan daftar {kelas: peluang}."""
    hasil = model.predict(source=sumber, imgsz=UKURAN_YOLO, verbose=False)
    keluar = []
    for r in hasil:
        p = r.probs.data.cpu().numpy()
        keluar.append({r.names[i]: float(p[i]) for i in range(len(p))})
    return keluar


def cv_yolo(df, jalur, bobot_awal, kerja, ulang=ULANG_YOLO, epoch=EPOCH_YOLO, pembagian=PEMBAGIAN):
    """Cross-validation 5 lipatan (pembagian identik dengan algoritma lain). Latih di lipatan latih, uji di lipatan uji."""
    YOLO = _yolo()
    y = df["label"].to_numpy(dtype=object); g = df["kelompok"].to_numpy(dtype=object)
    X = np.zeros((len(y), 1)); akurasi = []; daftar_cm = []
    for r in range(ulang):
        pred = np.empty(len(y), dtype=object)
        for tr, te in pembagi(LIPATAN_LUAR, SEED + r, pembagian).split(X, y, g):
            _susun_dataset(kerja / "dataset", jalur, y, tr, te)
            last = _latih_yolo(bobot_awal, kerja / "dataset", kerja / "proyek", epoch, SEED + r)
            ps = prediksi_yolo(YOLO(str(last)), [str(jalur[i]) for i in te])
            pred[te] = [max(p, key=p.get) for p in ps]
        akurasi.append(float((pred == y).mean()))
        daftar_cm.append(pd.crosstab(pd.Series(y, name="aktual"), pd.Series(pred, name="prediksi"))
                         .reindex(index=KELAS, columns=KELAS, fill_value=0).values)
    return float(np.mean(akurasi)), float(np.std(akurasi)), np.mean(daftar_cm, axis=0)


def jalankan_percobaan_yolo(df, peta_path, ulang=ULANG_YOLO, epoch=EPOCH_YOLO, pembagian=PEMBAGIAN):
    t0 = time.time(); hasil = []
    print(f"YOLO: cross-validation {LIPATAN_LUAR} lipatan x {ulang} pengulangan | {epoch} epoch | {len(ALGORITMA_YOLO)} percobaan")
    with tempfile.TemporaryDirectory(prefix="yolo_sepatu_") as tmp:
        tmp = Path(tmp)
        print("  menyiapkan gambar ...", flush=True)
        jalur = siapkan_cache_gambar(df, peta_path, tmp / "gambar")
        for nama, bobot in ALGORITMA_YOLO.items():
            akurasi, std, cm = cv_yolo(df, jalur, bobot, tmp / nama, ulang, epoch, pembagian)
            hasil.append({"kombinasi": KOMBINASI_GAMBAR, "algoritma": nama, "jumlah_fitur": 0,
                          "akurasi": akurasi, "std": std, "cm": cm.tolist()})
            print(f"  {KOMBINASI_GAMBAR:20s} {nama:12s} akurasi={akurasi:.3f}   ({time.time() - t0:.0f} dtk)", flush=True)
    return pd.DataFrame(hasil)


def latih_model_final_yolo(df, peta_path, nama, epoch=EPOCH_YOLO):
    """Latih YOLO pada seluruh foto dan simpan bobotnya ke FILE_YOLO. Mengembalikan parameter."""
    y = df["label"].to_numpy(dtype=object); semua = np.arange(len(y))
    with tempfile.TemporaryDirectory(prefix="yolo_sepatu_") as tmp:
        tmp = Path(tmp)
        jalur = siapkan_cache_gambar(df, peta_path, tmp / "gambar")
        _susun_dataset(tmp / "dataset", jalur, y, semua, semua)     # val hanya formalitas Ultralytics, tidak dipakai memilih bobot
        last = _latih_yolo(ALGORITMA_YOLO[nama], tmp / "dataset", tmp / "proyek", epoch, SEED)
        FILE_YOLO.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(last, FILE_YOLO)
    return {"bobot_awal": ALGORITMA_YOLO[nama], "epoch": epoch, "ukuran_gambar": UKURAN_YOLO, "batch": BATCH_YOLO}


# ------------------------------------------------------------------ 6. model terbaik
def pilih_terbaik(tabel):
    """Akurasi tertinggi (dibulatkan 3 desimal); jika sama, dipilih yang fiturnya lebih sedikit."""
    urut = tabel.assign(_a=tabel["akurasi"].round(3)).sort_values(["_a", "jumlah_fitur"], ascending=[False, True])
    return urut.iloc[0]


# ------------------------------------------------------------------ 7. model final
def latih_model_final(df, kombinasi, algoritma, semua_algoritma=None, pembagian=PEMBAGIAN):
    """GridSearch 5 lipatan pada seluruh data untuk algoritma dan kombinasi fitur terpilih. Mengembalikan (model, parameter)."""
    semua_algoritma = semua_algoritma or {**ALGORITMA, **ALGORITMA_TAMBAHAN}
    fitur = KOMBINASI_FITUR[kombinasi]
    clf_dasar, grid = semua_algoritma[algoritma]
    pipe = buat_pipeline(clf_dasar)
    if "clf__probability" in pipe.get_params():
        pipe.set_params(clf__probability=True)               # SVM: aktifkan peluang
    y = df["label"].to_numpy(dtype=object); g = df["kelompok"].to_numpy(dtype=object)
    gs = GridSearchCV(pipe, grid, cv=pembagi(LIPATAN_LUAR, SEED, pembagian), scoring="accuracy", n_jobs=-1)
    gs.fit(df[fitur].values, y, groups=g)
    parameter = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    return gs.best_estimator_, parameter


def _teks(v):
    return str(v) if isinstance(v, (tuple, list)) else v


# ------------------------------------------------------------------ 8. menyimpan model dan hasil
def simpan_model(model, parameter, kombinasi, algoritma, akurasi):
    """model=None berarti model YOLO (bobot sudah disimpan di FILE_YOLO); paket hanya mencatat metadata."""
    FILE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    yolo = model is None
    joblib.dump({"model": model, "jenis": "yolo" if yolo else "fitur",
                 "bobot": FILE_YOLO.name if yolo else None,
                 "fitur": KOLOM_FITUR if yolo else KOMBINASI_FITUR[kombinasi],     # YOLO: 14 fitur hanya untuk tampilan
                 "kelas": list(KELAS) if yolo else list(model.classes_),
                 "algoritma": algoritma, "kombinasi": kombinasi, "akurasi_cv": float(akurasi), "parameter": parameter,
                 "ukuran_maks": UKURAN_MAKS, "level_glcm": LEVEL_GLCM}, FILE_MODEL)


def simpan_hasil(df, tabel, terbaik, parameter, algoritma, ulang, pembagian, ulang_yolo=None, epoch_yolo=None):
    cm = np.array(terbaik["cm"])
    recall = {k: float(cm[i, i] / cm[i].sum()) for i, k in enumerate(KELAS)}
    hasil = {
        "dibuat": datetime.now().isoformat(timespec="seconds"),
        "konfigurasi": {"ukuran_maks": UKURAN_MAKS, "level_glcm": LEVEL_GLCM, "pembagian": pembagian, "ulang_cv": ulang,
                        "lipatan_luar": LIPATAN_LUAR, "lipatan_dalam": LIPATAN_DALAM, "seed": SEED,
                        "ulang_yolo": ulang_yolo, "epoch_yolo": epoch_yolo},
        "data": {"foto": int(len(df)), "peserta": int(df["kode"].nunique()), "kelompok": int(df["kelompok"].nunique()),
                 "per_kelas": {k: int(v) for k, v in df["label"].value_counts().items()}},
        "algoritma": list(algoritma), "algoritma_tambahan": [a for a in algoritma if a in ALGORITMA_TAMBAHAN],
        "kombinasi": {**{k: len(v) for k, v in KOMBINASI_FITUR.items()},
                      **({KOMBINASI_GAMBAR: 0} if any(a in ALGORITMA_YOLO for a in algoritma) else {})},
        "terbaik": {"algoritma": terbaik["algoritma"], "kombinasi": terbaik["kombinasi"], "jumlah_fitur": int(terbaik["jumlah_fitur"]),
                    "akurasi": float(terbaik["akurasi"]), "std": float(terbaik["std"]),
                    "parameter": {k: _teks(v) for k, v in parameter.items()}, "recall": recall, "cm": cm.tolist()},
        "percobaan": tabel[["kombinasi", "algoritma", "jumlah_fitur", "akurasi", "std", "cm"]].to_dict("records"),
    }
    FILE_HASIL.parent.mkdir(parents=True, exist_ok=True)
    FILE_HASIL.write_text(json.dumps(hasil, ensure_ascii=False, indent=1), encoding="utf-8")
    return hasil


def model_dari_csv():
    """Melatih ulang model final dari CSV dan hasil_evaluasi.json yang ada (dipakai aplikasi bila model tidak cocok dengan pustaka)."""
    h = json.loads(FILE_HASIL.read_text(encoding="utf-8"))["terbaik"]
    if h["algoritma"] in ALGORITMA_YOLO:
        raise SystemExit("Model terbaik adalah YOLO dan tidak dapat dilatih ulang dari CSV (butuh foto). Jalankan:  python latih.py")
    df = pd.read_csv(FILE_CSV)
    model, parameter = latih_model_final(df, h["kombinasi"], h["algoritma"])
    simpan_model(model, parameter, h["kombinasi"], h["algoritma"], h["akurasi"])
    return model, KOMBINASI_FITUR[h["kombinasi"]]


# ------------------------------------------------------------------ alur lengkap
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--foto", default=str(FOLDER_DATA), help="folder foto-psd (berisi sub-folder berantakan dan rapi)")
    ap.add_argument("--dari-csv", action="store_true", help="lewati pembacaan foto, pakai CSV sistem yang sudah ada")
    ap.add_argument("--ulang", type=int, default=ULANG_CV, help="jumlah pengulangan cross-validation (bawaan 3)")
    ap.add_argument("--pembagian", choices=["kelompok", "acak"], default=PEMBAGIAN)
    ap.add_argument("--ulang-yolo", type=int, default=ULANG_YOLO, help="pengulangan cross-validation YOLO (bawaan 1)")
    ap.add_argument("--epoch-yolo", type=int, default=EPOCH_YOLO, help="epoch pelatihan YOLO (bawaan 30)")
    ap.add_argument("--tanpa-yolo", action="store_true", help="lewati YOLO (hanya SVM dan MLP)")
    a = ap.parse_args()
    algoritma = {**ALGORITMA, **ALGORITMA_TAMBAHAN}
    nama_algo = list(algoritma) + ([] if a.tanpa_yolo else list(ALGORITMA_YOLO))
    peta_path = None

    if a.dari_csv:
        print(f"[1-4] Membaca CSV sistem: {FILE_CSV}")
        df = pd.read_csv(FILE_CSV)
        if "kelompok" not in df.columns:
            raise ValueError("CSV tidak memiliki kolom 'kelompok'. Jalankan tanpa --dari-csv agar dibuat dari foto.")
        if not a.tanpa_yolo:        # YOLO membaca foto asli: cari foto lewat nama file
            try:
                d = daftar_foto(a.foto); peta_path = dict(zip(d.filename, d.path))
            except FileNotFoundError:
                raise SystemExit("YOLO membutuhkan foto asli, tetapi folder foto tidak ditemukan. "
                                 "Beri --foto <lokasi folder> atau gunakan --tanpa-yolo.")
            hilang = set(df.filename) - set(peta_path)
            if hilang:
                raise SystemExit(f"{len(hilang)} foto di CSV tidak ada di folder foto (contoh: {sorted(hilang)[0]}).")
    else:
        print("[1] Membaca foto"); df_foto = daftar_foto(a.foto); ringkas_foto(df_foto)
        peta_path = dict(zip(df_foto.filename, df_foto.path))
        print("\n[2] Ekstraksi 14 fitur"); df = ekstrak_semua(df_foto)
        print("\n[4] Mengelompokkan peserta"); peta = kelompok_peserta(df_foto)
        df["kelompok"] = df.filename.map(peta)
        print(f"Peserta (kode): {df.kode.nunique()} -> kelompok setelah foto identik digabung: {df.kelompok.nunique()}")
        FILE_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(FILE_CSV, index=False)
        print(f"[3] CSV tersimpan: {FILE_CSV}  ({df.shape[0]} baris, {df.shape[1]} kolom) | nilai kosong: {int(df.isna().sum().sum())}")

    print("\n[5] Cross-validation bersarang")
    tabel = jalankan_percobaan(df, algoritma, a.ulang, a.pembagian)
    if not a.tanpa_yolo:
        print("\n[5b] Cross-validation YOLO (gambar utuh)")
        tabel = pd.concat([tabel, jalankan_percobaan_yolo(df, peta_path, a.ulang_yolo, a.epoch_yolo, a.pembagian)],
                          ignore_index=True)

    terbaik = pilih_terbaik(tabel)
    print("=" * 66)
    print(f"[6] AKURASI MODEL TERBAIK: {terbaik['akurasi']:.1%}")
    print(f"    Model : {terbaik['algoritma']}   |   Fitur : {terbaik['kombinasi']} ({terbaik['jumlah_fitur']} fitur)")
    print("=" * 66)

    print("\n[7] Melatih model final pada seluruh data")
    if terbaik["algoritma"] in ALGORITMA_YOLO:
        model = None
        parameter = latih_model_final_yolo(df, peta_path, terbaik["algoritma"], a.epoch_yolo)
    else:
        model, parameter = latih_model_final(df, terbaik["kombinasi"], terbaik["algoritma"], algoritma, a.pembagian)
    print("    Parameter terbaik:", parameter)
    simpan_model(model, parameter, terbaik["kombinasi"], terbaik["algoritma"], terbaik["akurasi"])
    simpan_hasil(df, tabel, terbaik, parameter, nama_algo, a.ulang, a.pembagian,
                 None if a.tanpa_yolo else a.ulang_yolo, None if a.tanpa_yolo else a.epoch_yolo)
    print(f"[8] Model tersimpan : {FILE_MODEL}\n    Hasil evaluasi  : {FILE_HASIL}")


if __name__ == "__main__":
    main()