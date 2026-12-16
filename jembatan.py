"""Jembatan ESP32-CAM -> server deploy.

Dijalankan di laptop yang dapat menjangkau ESP32 DAN internet. Skrip ini:
  1. mengambil foto dari ESP32 (GET {esp}/capture),
  2. mengirimnya ke server deploy (POST {server}/api/jembatan/foto),
  3. menyalakan atau mematikan LED ESP32 (GET {esp}/led?state=on|off) sesuai jawaban server.

Penilaian (model, deteksi orang, konfirmasi) dilakukan server; hasilnya tampil di tab ESP32-CAM situs deploy.
Kode ESP32 tidak diubah. Hanya memakai pustaka bawaan Python (tanpa pip install).

Contoh:
    python jembatan.py --server https://domain-anda.my.id --token RAHASIA
    python jembatan.py --server https://domain-anda.my.id --esp http://shoesense-cam.local --jeda 3
Token boleh juga lewat variabel lingkungan JEMBATAN_TOKEN, dan alamat server lewat JEMBATAN_SERVER.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request


def ambil(url, timeout=8):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def kirim(server, token, foto, jeda, tunggu, led):
    alamat = f"{server}/api/jembatan/foto?jeda={jeda}&tunggu={1 if tunggu else 0}&led={led or ''}"
    req = urllib.request.Request(alamat, data=foto, method="POST",
                                 headers={"Content-Type": "image/jpeg", "X-Token": token})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def pesan_galat(e):
    try:
        return json.loads(e.read().decode("utf-8", "ignore")).get("error", str(e))
    except Exception:
        return str(e)


def main():
    ap = argparse.ArgumentParser(description="Kirim foto ESP32-CAM ke server deploy dan atur LED sesuai penilaian server.")
    ap.add_argument("--server", default=os.environ.get("JEMBATAN_SERVER", ""), help="alamat server deploy, mis. https://domain-anda.my.id")
    ap.add_argument("--token", default=os.environ.get("JEMBATAN_TOKEN", ""), help="rahasia yang sama dengan JEMBATAN_TOKEN di server")
    ap.add_argument("--esp", default="http://192.168.4.1", help="alamat ESP32 (bawaan http://192.168.4.1)")
    ap.add_argument("--jeda", type=float, default=5.0, help="detik antarfoto (2 sampai 120, bawaan 5)")
    ap.add_argument("--tanpa-tunggu", action="store_true", help="nonaktifkan tunggu area kosong")
    a = ap.parse_args()

    server = a.server.strip().rstrip("/")
    if not server or not a.token:
        sys.exit("Isi --server dan --token (atau variabel JEMBATAN_SERVER dan JEMBATAN_TOKEN).")
    if not server.startswith(("http://", "https://")):
        server = "https://" + server
    if server.startswith("http://") and "localhost" not in server and "127.0.0.1" not in server:
        print("PERINGATAN: server memakai http, token terkirim tanpa enkripsi. Gunakan https bila bisa.")
    esp = a.esp.strip().rstrip("/")
    if not esp.startswith(("http://", "https://")):
        esp = "http://" + esp
    jeda = min(120.0, max(2.0, a.jeda))

    print(f"Jembatan aktif: ESP32 {esp} -> {server}  (foto tiap {jeda:g} detik, tunggu area kosong {'mati' if a.tanpa_tunggu else 'nyala'}). Hentikan dengan Ctrl+C.")
    led_terkirim = None                 # keadaan LED yang terakhir berhasil diterapkan di ESP32
    try:
        while True:
            t0 = time.time()
            try:
                foto = ambil(esp + "/capture")
            except Exception as e:
                print(f"[{time.strftime('%H:%M:%S')}] ESP32 tidak terjangkau ({e}). Cek Wi-Fi dan alamat --esp.")
                time.sleep(max(1.0, jeda - (time.time() - t0)))
                continue
            try:
                jawab = kirim(server, a.token, foto, jeda, not a.tanpa_tunggu, led_terkirim)
            except urllib.error.HTTPError as e:
                pesan = pesan_galat(e)
                print(f"[{time.strftime('%H:%M:%S')}] Server menolak ({e.code}): {pesan}")
                if e.code in (401, 503):
                    sys.exit("Periksa token dan pengaturan JEMBATAN_TOKEN di server.")
                time.sleep(max(1.0, jeda - (time.time() - t0)))
                continue
            except Exception as e:
                print(f"[{time.strftime('%H:%M:%S')}] Server tidak terjangkau ({e}). Cek internet laptop dan alamat --server.")
                time.sleep(max(1.0, jeda - (time.time() - t0)))
                continue
            target = jawab.get("led_target")
            if target in ("on", "off") and target != led_terkirim:
                try:
                    ambil(f"{esp}/led?state={target}", timeout=4)
                    led_terkirim = target
                    print(f"[{time.strftime('%H:%M:%S')}] LED ESP32 -> {target.upper()}")
                except Exception as e:
                    print(f"[{time.strftime('%H:%M:%S')}] LED gagal dikirim ({e}); dicoba lagi pada foto berikutnya.")
            print(f"[{time.strftime('%H:%M:%S')}] area={jawab.get('kondisi')}  nilai={jawab.get('label')}  status={jawab.get('status')}  LED={led_terkirim}")
            time.sleep(max(0.5, jeda - (time.time() - t0)))
    except KeyboardInterrupt:
        print("\nDihentikan.")
    finally:
        try:
            ambil(f"{esp}/led?state=off", timeout=3)     # saat berhenti, LED dimatikan
            print("LED dimatikan.")
        except Exception:
            pass


if __name__ == "__main__":
    main()
