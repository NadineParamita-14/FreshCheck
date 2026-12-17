# FreshCheck — Versi Offline Tanpa Server

## Cara pakai (3 detik)

1. Buka folder `freshcheck_offline/`
2. **Klik dua kali `index.html`** → terbuka di browser (Edge/Chrome)
3. Selesai. Tidak ada server, tidak ada jendela hitam, tidak ada yang perlu dimatikan.
   Buka-tutup sesukanya — seluruh inferensi berjalan di browser.

## Isi folder

| Berkas | Isi |
|---|---|
| `index.html` + `style.css` + `app_offline.js` | UI (3 tab, tema buah, sama dengan versi Flask) |
| `lib/tf.min.js` | TensorFlow.js 4.22 (lokal, tanpa CDN) |
| `model_tl.js` | Model utama TL MobileNetV2 (2.260.546 param, 11,4 MB Base64) |
| `model_vit.js` | ViT dari nol (2.855.618 param, 14,8 MB Base64) — mode banding |
| `verifikasi.html` + `data_verifikasi.js` | Gate: 261 gambar test resmi dijalankan di browser |
| `referensi_savedmodel.json` | Probabilitas acuan SavedModel untuk gate |

## rantai verifikasi (kenapa bobot ini "pasti benar")

```
notebook Colab (Hasil_3) ──save_weights──▶ final.weights.h5
        │                                        │
        │                              model_zoo.py (rebuild, assert 2.260.546 / 2.855.618 param)
        │                                        │
        │                          SavedModel (training=False dibekukan)
        │                                        │  ← verifikasi 261 gambar: selisih maks 2,35e-06 (TL) / 3,58e-07 (ViT)
        │                                  TF.js graph model ──pack──▶ model_*.js
        │                                        │  ← GATE BROWSER 261 gambar (file://, WebGL):
        ▼                                        ▼
TL akurasi 98,85% (258/261) — sama persis dgn gate Flask, 0 prediksi beda dari SavedModel
ViT akurasi 98,08% (256/261) — 2/261 beda argmax (decoder/resize browser vs TF berbeda; ≥90% terpenuhi)
```

Kecepatan inferensi browser (WebGL): ±42–62 ms/gambar.

## Webcam — catatan penting

- **Webcam laptop tidak aktif di versi offline** (`file://` bukan secure context; `getUserMedia`
  dilarang browser). Tombolnya ada tapi akan menampilkan galat.
- Di versi offline gunakan **📷 Ambil Foto (Kamera HP)** (tombol unggah `capture=environment`,
  langsung buka kamera) atau **📁 Pilih Berkas** — keduanya berfungsi penuh.
- Webcam laptop live tetap tersedia di **versi Flask** (`freshcheck_web/jalankan_web.bat`,
  `http://127.0.0.1:5000`) — dua versi bisa dipakai bergantian.

## Bila perlu membangun ulang (jarang)

Semua ditulis ulang dari sumber tanpa langkah manual:

```
cd ..\freshcheck_web
python buat_tfjs_offline.py     # export SavedModel + verifikasi 261 gambar + konversi TF.js + pack JS
python buat_gate_offline.py     # bundel 261 gambar utk verifikasi.html
python uji_offline_browser.py   # gate + UI + webcam di browser (Playwright/msedge)
```

Catatan environment: `tensorflowjs==4.22.0`, `tf-keras`, `tensorflow-hub` dipasang `--no-deps`
(JANGAN `pip install tensorflowjs` biasa — menarik jax/flax/tf-keras/TDF dan bisa merusak
TF 2.21 + Keras 3.16 yang terverifikasi).
