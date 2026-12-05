"""Ekstraksi fitur foto: identik dengan notebook klasifikasi_sepatu.ipynb."""
import io
import numpy as np
from PIL import Image, ImageOps
from scipy.stats import skew
try:
    from skimage.feature import graycomatrix, graycoprops
except ImportError:
    from skimage.feature import greycomatrix as graycomatrix, greycoprops as graycoprops

UKURAN_MAKS = 512
LEVEL_GLCM = 32
SUDUT = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
KELAS = ["berantakan", "rapi"]
KOLOM_WARNA = [f"{s}_{k}" for s in ("mean", "std", "skew") for k in "RGB"]
KOLOM_TEKSTUR = ["energi", "entropi", "kontras", "korelasi", "homogenitas"]
KOLOM_FITUR = KOLOM_WARNA + KOLOM_TEKSTUR


def muat_foto(sumber):
    """Path, bytes, atau PIL.Image -> RGB, EXIF dikoreksi, sisi terpanjang <= UKURAN_MAKS."""
    if isinstance(sumber, (bytes, bytearray)):
        sumber = io.BytesIO(sumber)
    im = sumber if isinstance(sumber, Image.Image) else Image.open(sumber)
    if getattr(im, "format", None) == "JPEG":
        im.draft("RGB", (UKURAN_MAKS * 2, UKURAN_MAKS * 2))
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        latar = Image.new("RGBA", im.size, (255, 255, 255, 255))
        latar.alpha_composite(im)
        im = latar
    im = im.convert("RGB")
    im.thumbnail((UKURAN_MAKS, UKURAN_MAKS), Image.LANCZOS)
    return im


def fitur_warna(im):
    a = np.asarray(im, dtype=np.float64)
    d = {}
    for i, k in enumerate("RGB"):
        v = a[..., i].ravel()
        d[f"mean_{k}"] = float(v.mean())
        d[f"std_{k}"] = float(v.std())
        d[f"skew_{k}"] = float(np.nan_to_num(skew(v)))
    return d


def glcm_rata2(abu):
    q = (abu.astype(np.uint16) * LEVEL_GLCM // 256).astype(np.uint8)
    P = graycomatrix(q, distances=[1], angles=SUDUT, levels=LEVEL_GLCM, symmetric=True, normed=True)
    return P.mean(axis=3, keepdims=True)


def fitur_tekstur(abu):
    Pm = glcm_rata2(abu)
    p = Pm[:, :, 0, 0]
    nz = p[p > 0]
    return {"energi": float(graycoprops(Pm, "energy")[0, 0]),
            "entropi": float(-(nz * np.log2(nz)).sum()),
            "kontras": float(graycoprops(Pm, "contrast")[0, 0]),
            "korelasi": float(np.nan_to_num(graycoprops(Pm, "correlation")[0, 0])),
            "homogenitas": float(graycoprops(Pm, "homogeneity")[0, 0])}


def ekstrak_fitur(im):
    """14 fitur satu foto (im = PIL RGB hasil muat_foto)."""
    abu = np.asarray(im.convert("L"))
    return {**fitur_warna(im), **fitur_tekstur(abu)}
