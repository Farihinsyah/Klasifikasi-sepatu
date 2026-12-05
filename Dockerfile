# Image aplikasi Klasifikasi Citra Sepatu (Flask + YOLOv8n-cls). Seluruh langkah menjalankan ada di sini:
# pasang dependensi sistem, pasang paket Python, salin proyek, lalu jalankan server saat container start.
FROM python:3.11-slim

# libgl1 dan libglib2.0-0 dibutuhkan OpenCV (dipakai ultralytics) untuk membaca gambar
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch versi CPU dipasang lebih dulu (jauh lebih kecil daripada versi CUDA default)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Salin requirements dulu agar lapisan pip ter-cache bila kode saja yang berubah
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Satu port saja yang dibuka (kelompok 6: 8086). HOST=0.0.0.0 agar dapat diakses dari luar container.
ENV HOST=0.0.0.0 \
    PORT=8086 \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib
EXPOSE 8086

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/' % os.environ.get('PORT','8086'))"

CMD ["python", "app.py"]
