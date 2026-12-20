/* app_offline.js — FreshCheck versi TANPA SERVER.
   Model TF.js dimuat dari bundle JS (model_tl.js / model_vit.js) lewat IOHandler
   kustom, lalu inferensi dijalankan sepenuhnya di browser. Tidak ada fetch() —
   halaman berfungsi saat dibuka lewat file:// (fetch ke berkas lokal dilarang
   browser, <script> tidak). */

'use strict';

/* ---------------- util ---------------- */
const MAX_BYTE = 8 * 1024 * 1024; // 8 MB, konsisten dengan versi Flask
const CLASS_NAMES = ['busuk', 'segar']; // indeks 0 = busuk, 1 = segar (identik notebook)

function formatPersen(nilai0sd1) {
  return (nilai0sd1 * 100).toFixed(2).replace('.', ',') + '%';
}
function formatMs(ms) {
  return ms >= 1000 ? (ms / 1000).toFixed(2).replace('.', ',') + ' s' : Math.round(ms) + ' ms';
}

const $ = (id) => document.getElementById(id);

/* ---------------- memuat model TF.js dari bundle Base64 ---------------- */
function base64KeUint8(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

/* IOHandler kustom: menggantikan fetch() model.json + shard .bin.
   Shard tersimpan dalam urutan flatten(weightsManifest[].paths) — persis
   yang dirakit buat_tfjs_offline.py. */
class BundleHandler {
  constructor(bundle) { this.bundle = bundle; }
  async load() {
    const json = this.bundle.json;
    const weightSpecs = [];
    for (const entry of json.weightsManifest) {
      for (const w of entry.weights) weightSpecs.push(w);
    }
    let total = 0;
    const parts = [];
    for (const b64 of this.bundle.shards) {
      const u8 = base64KeUint8(b64);
      parts.push(u8);
      total += u8.length;
    }
    const weightData = new Uint8Array(total);
    let off = 0;
    for (const p of parts) { weightData.set(p, off); off += p.length; }
    return {
      modelTopology: json.modelTopology,
      weightSpecs,
      weightData,
      format: json.format,
      generatedBy: json.generatedBy,
      convertedBy: json.convertedBy,
    };
  }
}

let modelTL = null;   // Transfer Learning MobileNetV2 — model utama
let modelViT = null;  // Vision Transformer dari nol — mode banding

const statusModelEl = $('status-model');

async function panaskan(model) {
  const nol = tf.zeros([1, 224, 224, 3], 'float32');
  const out = model.predict(nol);
  await out.data();
  out.dispose();
  nol.dispose();
}

async function muatSemuaModel() {
  try {
    if (!window.FC_TL || !window.FC_VIT) {
      throw new Error('bundle model tidak ditemukan — pastikan model_tl.js dan model_vit.js ada di folder yang sama.');
    }
    statusModelEl.textContent = '⏳ Memuat model utama Transfer Learning MobileNetV2…';
    modelTL = await tf.loadGraphModel(new BundleHandler(window.FC_TL));
    await panaskan(modelTL);

    statusModelEl.textContent = '⏳ Memuat model ViT (mode banding)…';
    modelViT = await tf.loadGraphModel(new BundleHandler(window.FC_VIT));
    await panaskan(modelViT);

    statusModelEl.textContent =
      `✅ Kedua model siap — inferensi berjalan di browser ini (backend ${tf.getBackend()}), tanpa server.`;
  } catch (err) {
    statusModelEl.textContent = '❌ Gagal memuat model: ' + err.message;
    statusModelEl.classList.add('status-galat');
  }
}
muatSemuaModel();

/* ---------------- inferensi lokal (parity dgn pipeline notebook/Flask) ----------------
   decode (createImageBitmap) → resize 224×224 (canvas) → RGB float32 0-255 → model
   (normalisasi berada DI DALAM model: preprocess_input utk TL, Rescaling /255 utk ViT) */
const canvasInferensi = document.createElement('canvas');
canvasInferensi.width = 224;
canvasInferensi.height = 224;
const ctxInferensi = canvasInferensi.getContext('2d', { willReadFrequently: true });

async function probaDariBerkas(berkas, model) {
  const bitmap = await createImageBitmap(berkas);
  ctxInferensi.drawImage(bitmap, 0, 0, 224, 224);
  bitmap.close();
  const rgba = ctxInferensi.getImageData(0, 0, 224, 224).data;
  const n = 224 * 224;
  const rgb = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    rgb[3 * i] = rgba[4 * i];
    rgb[3 * i + 1] = rgba[4 * i + 1];
    rgb[3 * i + 2] = rgba[4 * i + 2];
  }
  const input = tf.tensor4d(rgb, [1, 224, 224, 3], 'float32');
  try {
    const t0 = performance.now();
    const output = model.predict(input);
    const probas = Array.from(await output.data());
    const waktu = performance.now() - t0;
    output.dispose();
    return { probas, waktu_ms: waktu };
  } finally {
    input.dispose();
  }
}

function bungkusHasil(hasil, waktu_ms) {
  const idx = hasil.indexOf(Math.max(...hasil));
  return {
    label: CLASS_NAMES[idx],
    indeks: idx,
    keyakinan: hasil[idx],
    probas: { busuk: hasil[0], segar: hasil[1] },
    waktu_ms: Math.round(waktu_ms * 10) / 10,
  };
}

/* ---------------- navigasi tab ---------------- */
const tabSemua = Array.from(document.querySelectorAll('[role="tab"]'));

function pilihTab(tab) {
  tutupWebcam(); // kamera dimatikan saat meninggalkan tab prediksi
  tabSemua.forEach((t) => {
    const aktif = t === tab;
    t.setAttribute('aria-selected', aktif ? 'true' : 'false');
    t.tabIndex = aktif ? 0 : -1;
    document.getElementById(t.getAttribute('aria-controls')).hidden = !aktif;
  });
}

tabSemua.forEach((tab, i) => {
  tab.addEventListener('click', () => pilihTab(tab));
  tab.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    e.preventDefault();
    const berikut = (i + (e.key === 'ArrowRight' ? 1 : tabSemua.length - 1)) % tabSemua.length;
    pilihTab(tabSemua[berikut]);
    tabSemua[berikut].focus();
  });
});

/* ---------------- pemilihan berkas ---------------- */
let berkasDipilih = null;
let urlPratinjau = null;

const dropzone = $('dropzone');
const inputFile = $('input-file');
const inputKamera = $('input-kamera');
const pratinjauBungkus = $('pratinjau-bungkus');
const pratinjau = $('pratinjau');
const namaBerkas = $('nama-berkas');
const tombolPeriksa = $('tombol-periksa');
const statusEl = $('status');
const hasilEl = $('hasil');

function setBerkas(berkas) {
  if (!berkas) return;

  if (berkas.size > MAX_BYTE) {
    tampilkanStatus(`Ukuran berkas ${(berkas.size / 1048576).toFixed(1).replace('.', ',')} MB melebihi batas 8 MB.`, true);
    return;
  }
  if (!/\.jpe?g$|\.png$|\.bmp$|\.webp$/i.test(berkas.name)) {
    tampilkanStatus('Format tidak didukung. Gunakan JPG, PNG, BMP, atau WEBP.', true);
    return;
  }

  tampilkanStatus('');
  berkasDipilih = berkas;

  if (urlPratinjau) URL.revokeObjectURL(urlPratinjau);
  urlPratinjau = URL.createObjectURL(berkas);
  pratinjau.src = urlPratinjau;
  namaBerkas.textContent = `${berkas.name} · ${(berkas.size / 1024).toFixed(0)} KB`;
  pratinjauBungkus.hidden = false;
  dropzone.hidden = true;
  tombolPeriksa.disabled = false;
  hasilEl.innerHTML = '';
}

function hapusBerkas() {
  berkasDipilih = null;
  if (urlPratinjau) { URL.revokeObjectURL(urlPratinjau); urlPratinjau = null; }
  pratinjauBungkus.hidden = true;
  dropzone.hidden = false;
  tombolPeriksa.disabled = true;
  inputFile.value = '';
  inputKamera.value = '';
  hasilEl.innerHTML = '';
  tampilkanStatus('');
}

function tampilkanStatus(pesan, galat = false) {
  statusEl.textContent = pesan || '';
  statusEl.classList.toggle('status-galat', galat);
}

$('tombol-pilih').addEventListener('click', () => inputFile.click());
$('tombol-kamera').addEventListener('click', () => inputKamera.click());
$('tombol-hapus').addEventListener('click', hapusBerkas);
inputFile.addEventListener('change', () => setBerkas(inputFile.files[0]));
inputKamera.addEventListener('change', () => setBerkas(inputKamera.files[0]));

dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('drag-aktif'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag-aktif'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('drag-aktif');
  setBerkas(e.dataTransfer.files[0]);
});
dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); inputFile.click(); }
});

/* ---------------- webcam laptop (getUserMedia) ---------------- */
const tombolWebcam = $('tombol-webcam');
const panelWebcam = $('panel-webcam');
const videoWebcam = $('video-webcam');
const canvasWebcam = $('canvas-webcam');
const tombolJepret = $('tombol-jepret');
const tombolTutupWebcam = $('tombol-tutup-webcam');
const webcamGalat = $('webcam-galat');
let streamWebcam = null;

if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
  tombolWebcam.disabled = true;
  tombolWebcam.title = 'Webcam tidak tersedia di konteks ini (butuh browser desktop modern).';
}

async function bukaWebcam() {
  webcamGalat.textContent = '';
  panelWebcam.hidden = false;
  try {
    streamWebcam = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    videoWebcam.srcObject = streamWebcam;
    tombolJepret.disabled = false;
  } catch (err) {
    tombolJepret.disabled = true;
    if (err.name === 'NotAllowedError') {
      webcamGalat.textContent = 'Izin kamera ditolak. Berikan izin kamera di browser (ikon di bilah alamat) lalu coba lagi.';
    } else if (err.name === 'NotFoundError') {
      webcamGalat.textContent = 'Tidak ditemukan webcam pada perangkat ini.';
    } else if (err.name === 'NotReadableError') {
      webcamGalat.textContent = 'Webcam sedang dipakai aplikasi lain. Tutup aplikasi itu lalu coba lagi.';
    } else {
      webcamGalat.textContent = 'Gagal membuka webcam: ' + err.message;
    }
  }
}

function tutupWebcam() {
  if (streamWebcam) {
    for (const trek of streamWebcam.getTracks()) trek.stop();
    streamWebcam = null;
  }
  videoWebcam.srcObject = null;
  panelWebcam.hidden = true;
  webcamGalat.textContent = '';
}

function jepret() {
  if (!streamWebcam || !videoWebcam.videoWidth) return;
  canvasWebcam.width = videoWebcam.videoWidth;
  canvasWebcam.height = videoWebcam.videoHeight;
  canvasWebcam.getContext('2d').drawImage(videoWebcam, 0, 0);
  canvasWebcam.toBlob((blob) => {
    if (!blob) return;
    const nama = `webcam_${new Date().toISOString().replace(/[:.]/g, '-')}.jpg`;
    tutupWebcam();
    setBerkas(new File([blob], nama, { type: 'image/jpeg' })); // masuk ke alur pratinjau + periksa yang sama
  }, 'image/jpeg', 0.92);
}

tombolWebcam.addEventListener('click', bukaWebcam);
tombolJepret.addEventListener('click', jepret);
tombolTutupWebcam.addEventListener('click', tutupWebcam);

/* ---------------- jalankan inferensi & render hasil ---------------- */
tombolPeriksa.addEventListener('click', async () => {
  if (!berkasDipilih) return;
  if (!modelTL) {
    tampilkanStatus('Model belum siap — tunggu pesan "Kedua model siap" di atas.', true);
    return;
  }

  tombolPeriksa.disabled = true;
  hasilEl.innerHTML = '';
  tampilkanStatus('🔍 Memeriksa kesegaran…');

  try {
    const hasil = {};

    const pTL = await probaDariBerkas(berkasDipilih, modelTL);
    hasil.tl = bungkusHasil(pTL.probas, pTL.waktu_ms);

    if (modelViT) {
      const pVit = await probaDariBerkas(berkasDipilih, modelViT);
      hasil.vit = bungkusHasil(pVit.probas, pVit.waktu_ms);
      hasil.kesepakatan = hasil.tl.indeks === hasil.vit.indeks;
    }

    tampilkanStatus('');
    renderHasil({ ok: true, mode: modelViT ? 'compare' : 'single', hasil, catatan: null });
  } catch (err) {
    tampilkanStatus('Gambar tidak bisa dibaca: ' + err.message + ' Coba format JPG atau PNG.', true);
  } finally {
    tombolPeriksa.disabled = false;
  }
});

function renderHasil(data) {
  const hasil = data.hasil;
  const utama = hasil.tl; // model utama selalu jadi putusan kepala

  const putusan = document.createElement('div');
  putusan.className = `putusan ${utama.label}`;
  const emoji = document.createElement('span');
  emoji.className = 'emoji-putusan';
  emoji.setAttribute('aria-hidden', 'true');
  // icon buah dari kelas dataset (apel) + wajah reaksi sebagai pembeda segar/busuk
  const ikonBuah = document.createElement('img');
  ikonBuah.src = 'icons/apple.svg';
  ikonBuah.alt = '';
  emoji.append(ikonBuah, ` ${utama.label === 'segar' ? '😋' : '🤢'}`);
  const label = document.createElement('span');
  label.className = 'label-putusan';
  label.textContent = utama.label === 'segar' ? 'SEGAR ✓' : 'BUSUK ✗';
  const sub = document.createElement('div');
  sub.className = 'sub-putusan';
  sub.textContent = `Model utama Transfer Learning MobileNetV2 · keyakinan ${formatPersen(utama.keyakinan)}`;
  putusan.append(emoji, label, sub);

  hasilEl.append(putusan);

  const grid = document.createElement('div');
  grid.className = 'grid-hasil';
  grid.append(kartuModel('Transfer Learning MobileNetV2', 'utama', hasil.tl));
  if (hasil.vit) grid.append(kartuModel('Vision Transformer (dari nol)', 'vit', hasil.vit));

  if (hasil.vit) {
    const badge = document.createElement('div');
    const sepakat = hasil.kesepakatan;
    badge.className = `badge-kesepakatan ${sepakat ? 'setuju' : 'beda'}`;
    badge.textContent = sepakat
      ? '✓ Kedua model sepakat'
      : '✗ Kedua model BEDA pendapat — lihat tab "Perbandingan Model"';
    grid.append(badge);
  }

  hasilEl.append(grid);
}

function kartuModel(judul, jenis, h) {
  const kartu = document.createElement('div');
  kartu.className = 'kartu-model';

  const h4 = document.createElement('h4');
  const spanJudul = document.createElement('span');
  spanJudul.textContent = judul;
  const tag = document.createElement('span');
  tag.className = 'tag-banding' + (jenis === 'vit' ? ' tag-vit' : '');
  tag.textContent = jenis === 'utama' ? 'utama' : 'banding';
  h4.append(spanJudul, tag);
  kartu.append(h4);

  for (const kelas of ['busuk', 'segar']) {
    const p = h.probas[kelas];
    const grup = document.createElement('div');
    grup.className = 'bar-grup';

    const atas = document.createElement('div');
    atas.className = 'bar-atas';
    const nm = document.createElement('span');
    nm.textContent = kelas === 'segar' ? 'Segar' : 'Busuk';
    const nil = document.createElement('span');
    nil.textContent = formatPersen(p);
    atas.append(nm, nil);

    const bar = document.createElement('div');
    bar.className = 'bar';
    const isi = document.createElement('div');
    isi.className = 'isi ' + kelas;
    isi.style.width = (p * 100).toFixed(2) + '%';
    bar.append(isi);

    grup.append(atas, bar);
    kartu.append(grup);
  }

  const waktu = document.createElement('div');
  waktu.className = 'baris-waktu';
  waktu.textContent = `⏱ ${formatMs(h.waktu_ms)} · keyakinan ${formatPersen(h.keyakinan)}`;
  kartu.append(waktu);

  return kartu;
}
