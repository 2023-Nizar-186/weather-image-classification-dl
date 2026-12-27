# WeatherVision - Klasifikasi 11 Kelas Cuaca Berbasis Deep Learning

**Deep Learning-Based Weather Phenomena Classification from Images Using Class Weighting and Data Augmentation to Handle Class Imbalance**

WeatherVision adalah proyek klasifikasi citra cuaca 11 kelas yang mencakup seluruh alur kerja deep learning: pembersihan data dan analisis eksploratif, split anti-leakage, penanganan class imbalance dengan class weighting dan augmentasi, perbandingan 10 eksperimen (5 arsitektur x 2 mode augmentasi), evaluasi pada test set, Explainable AI dengan Grad-CAM, hingga Custom Web AI interaktif berbasis Flask. Model terbaik adalah `resnet50_with_aug` dengan akurasi test **89,71%** dan Macro F1 **90,17%**.

Daftar isi:

1. [Project Description](#1-project-description)
2. [Installation Steps](#2-installation-steps)
3. [Model Description](#3-model-description)
4. [Results and Analysis](#4-results-and-analysis)
5. [Live Demo Link](#5-live-demo-link)

---

## 1. Project Description

### 1.1 Latar Belakang

Kondisi cuaca memengaruhi aktivitas sehari-hari seperti pertanian, transportasi, penerbangan, dan kesiapsiagaan bencana. Informasi cuaca umumnya diperoleh dari stasiun meteorologi dan satelit, tetapi cakupannya bisa terbatas di daerah terpencil. Di sisi lain, masyarakat setiap hari menghasilkan banyak foto luar ruang yang secara alami menampilkan kondisi cuaca seperti hujan, kabut, salju, atau petir. Foto-foto tersebut belum berlabel dan tidak terstruktur sehingga belum bisa langsung dimanfaatkan.

Convolutional Neural Network (CNN) mampu mempelajari fitur visual secara otomatis dari piksel mentah. Transfer learning dari arsitektur yang sudah dilatih pada ImageNet, seperti ResNet50, VGG16, InceptionV3, dan MobileNetV2, mengurangi kebutuhan data dan waktu training. Tantangan utama pada dataset cuaca ini adalah **class imbalance**: jumlah gambar tiap kelas tidak merata, sehingga model berisiko condong ke kelas mayoritas dan berkinerja buruk pada kelas minoritas meskipun akurasi keseluruhan terlihat tinggi. Karena itu proyek ini menggabungkan **class weighting** dan **data augmentation**, lalu mengevaluasi model dengan accuracy, precision, recall, Macro F1, Weighted F1, dan confusion matrix.

### 1.2 Rumusan Masalah

1. Cakupan observasi cuaca dari stasiun terbatas, sementara foto cuaca publik belum berlabel dan belum termanfaatkan.
2. Pelabelan citra cuaca secara manual lambat, tidak konsisten, dan tidak skalabel.
3. Distribusi kelas dataset tidak seimbang sehingga model dapat bias ke kelas mayoritas.
4. Pengguna membutuhkan keluaran model yang tidak hanya berupa label, tetapi juga probabilitas dan penjelasan visual yang dapat dipercaya.

### 1.3 Tujuan

1. Membangun model klasifikasi citra deep learning untuk mengenali 11 fenomena cuaca dari gambar.
2. Menerapkan class weighting dan data augmentation untuk menangani class imbalance serta mengukur pengaruhnya.
3. Mengevaluasi model dengan accuracy, precision, recall, F1-score, dan confusion matrix, terutama pada kelas minoritas.
4. Membandingkan baseline Custom CNN dengan empat arsitektur transfer learning untuk menentukan model dengan keseimbangan akurasi dan efisiensi terbaik.
5. Menyediakan Custom Web AI yang dapat menerima unggahan gambar, menampilkan prediksi Top-3 beserta deskripsi kelas, dan memvisualisasikan Grad-CAM.

### 1.4 Manfaat

- Mengubah foto cuaca publik yang tidak berlabel menjadi informasi terstruktur.
- Memberikan contoh nyata penanganan class imbalance pada klasifikasi citra.
- Menyediakan hasil eksperimen yang reproducible dan aplikasi web siap deploy dari training hingga inferensi.
- Membantu pengguna memahami keputusan model melalui Grad-CAM, bukan sekadar melihat label prediksi.

### 1.5 Dataset

Dataset berasal dari Kaggle: [Weather Image Recognition](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset). Data mentah berisi 6.862 gambar dalam 11 folder kelas. Tahap validasi membaca setiap gambar, memeriksa integritas file, menghitung MD5, dan menghapus duplikat sebelum split:

| Tahap | Jumlah |
|---|---:|
| Gambar mentah dipindai | 6.862 |
| File rusak | 0 |
| Duplikat dihapus (termasuk 1 duplikat beda label) | 189 |
| Gambar valid dan unik | **6.673** |
| Split train / validasi / test (70/15/15, stratified) | 4.671 / 1.001 / 1.001 |
| Rata-rata dimensi gambar | 520 x 374 piksel |

Sebaran kelas setelah pembersihan:

| Label | Nama Indonesia | Deskripsi singkat | Jumlah |
|---|---|---|---:|
| `dew` | Embun | Tetesan air kecil yang mengembun di permukaan dingin, biasanya pagi hari. | 677 |
| `fogsmog` | Kabut / Smog | Awan rendah yang menurunkan jarak pandang; smog bercampur asap dan polutan. | 820 |
| `frost` | Embun Beku | Lapisan es tipis berbentuk kristal saat suhu turun di bawah titik beku. | 468 |
| `glaze` | Es Glasir | Lapisan es bening dan licin akibat hujan beku yang membeku di permukaan. | 591 |
| `hail` | Hujan Es | Butiran es yang jatuh dari awan cumulonimbus. | 566 |
| `lightning` | Petir | Pelepasan muatan listrik di atmosfer berupa kilatan cahaya terang. | 370 |
| `rain` | Hujan | Tetesan air yang jatuh dari awan ke permukaan bumi. | 522 |
| `rainbow` | Pelangi | Busur spektrum warna akibat pembiasan dan pemantulan cahaya matahari oleh tetesan air. | 227 |
| `rime` | Embun Rime | Kristal es putih buram yang menempel saat kabut dingin membeku di permukaan. | 1.139 |
| `sandstorm` | Badai Pasir | Angin kencang yang mengangkat pasir dan debu sehingga jarak pandang menurun drastis. | 685 |
| `snow` | Salju | Kristal es yang jatuh dari awan dan menutupi permukaan dengan lapisan putih. | 608 |

### 1.6 Fitur Custom Web AI

Custom Web AI dibuat dengan Flask (Python) dan frontend HTML, CSS, serta JavaScript murni tanpa framework atau build step tambahan. Aplikasi terdiri dari tiga halaman:

- **Landing page (`/`)**: ringkasan proyek, 11 kelas cuaca, metrik utama, katalog 5 arsitektur beserta status ketersediaan 10 model, dan tautan menuju halaman uji model serta analisis.
- **Halaman uji model (`/predict`)** dengan tiga mode:
  - **Single Model**: satu arsitektur dan skenario augmentasi, menampilkan prediksi utama, Top-3, deskripsi kelas, dan Grad-CAM.
  - **Side-by-Side Comparison**: dua konfigurasi model berdampingan, ringkasan konsensus, dan Grad-CAM untuk masing-masing model.
  - **Compare All**: memilih beberapa model yang tersedia (maksimal 10) untuk dibandingkan dalam satu tabel beserta konsensus; Grad-CAM dimatikan pada mode ini.
- **Katalog model 5 x 2**: `custom_cnn`, `resnet50`, `vgg16`, `inceptionv3`, dan `mobilenetv2`, masing-masing dengan skenario `no_aug` dan `with_aug` (total 10 file `<arsitektur>_<skenario>.keras`). Model default dan terbaik adalah `resnet50_with_aug`.
- **Upload fleksibel**: drag & drop, klik pemilih file, tempel gambar dari clipboard, pratinjau gambar, ganti/hapus gambar, dan 11 contoh gambar bawaan (satu per kelas). Memilih gambar atau mengubah konfigurasi hanya memperbarui pratinjau; prediksi dijalankan saat tombol prediksi ditekan.
- **Validasi input**: ekstensi `.jpg`, `.jpeg`, `.png`, `.webp`; ukuran maksimal 10 MB; validasi isi gambar dengan Pillow; perlindungan dari decompression bomb; pesan kesalahan berbahasa Indonesia, termasuk konfigurasi model tidak valid atau model yang tidak tersedia.
- **Explainable AI (Grad-CAM)**: tiga tampilan berupa gambar asli, heatmap, dan overlay untuk layer konvolusi yang sesuai dengan arsitektur model; dapat diperbesar melalui lightbox.
- **Dashboard analisis (`/analytics`)**: KPI model terbaik, tabel 10 eksperimen yang dapat difilter dan diurutkan, grafik perbandingan no-augmentasi vs augmentasi (Macro F1 dan accuracy), grafik F1 per kelas, confusion matrix interaktif beserta kesalahan tersering, ringkasan analisis, dan galeri 8 gambar hasil eksperimen.
- **Tema terang/gelap**, navigasi antarhalaman yang responsif untuk desktop dan perangkat seluler.
- **Endpoint operasional**: `/health` untuk health check deployment, `/api/models` untuk katalog model, `/api/samples` untuk gambar contoh, `/api/metrics` untuk data dashboard, `/api/predict` untuk inferensi satu model, dan `/api/predict/compare` untuk perbandingan.
- **Cache model LRU**: model dimuat secara malas saat pertama kali dipakai dan disimpan di cache thread-safe dengan batas default 2 model (`MODEL_CACHE_LIMIT`); model yang paling lama tidak dipakai dikeluarkan untuk menghemat RAM.
- **Penanganan model besar**: file `*.keras` (5,6-210,7 MB per model) tidak di-commit ke git. Konfigurasi default dapat memakai file kanonik `resnet50_with_aug.keras` atau fallback `best_model.keras`; bila belum ada, loader dapat mengunduh model default dari `MODEL_URL` (Google Drive melalui `gdown` atau URL langsung/Hugging Face melalui `requests`) dengan validasi arsip Keras dan penulisan atomik.

### 1.7 Teknologi

| Lapisan | Teknologi |
|---|---|
| Backend | Python 3.12+, Flask 3, TensorFlow/Keras, NumPy, Pillow, OpenCV headless |
| Frontend | HTML5, CSS3, JavaScript vanilla (tanpa framework), multi-halaman |
| Explainable AI | Grad-CAM pada layer konvolusi yang sesuai per arsitektur |
| Training | TensorFlow/Keras, scikit-learn, pandas, matplotlib (notebook) |
| Deployment | Gunicorn (Linux/macOS), Docker, health check, `MODEL_URL` |
| Pengujian | pytest (26 test) + pemeriksaan browser Playwright |

---

## 2. Installation Steps

### 2.1 Prasyarat

- Python 3.12 atau lebih baru (disarankan 3.12/3.13 untuk rilis stabil TensorFlow; Python 3.14 didukung dengan TensorFlow 2.22+).
- `pip` (pada virtualenv standar) atau [PDM](https://pdm-project.org/) 2.x (disarankan bila memakai `pdm.lock`).
- Git.
- Opsional Docker untuk menjalankan container.
- RAM minimal 4 GB (disarankan 8 GB atau lebih); file model berukuran 5,6-210,7 MB per model, dan cache default menyimpan hingga 2 model di memori.
- Tidak wajib GPU untuk menjalankan aplikasi web; inferensi berjalan di CPU.

### 2.2 Clone Repository dan Siapkan Virtual Environment

```bash
git clone https://github.com/<username>/weather-image-classification-dl.git
cd weather-image-classification-dl
```

Membuat virtual environment (lewati jika `.venv` sudah ada):

```bash
python -m venv .venv
```

Aktivasi di Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Aktivasi di Linux/macOS:

```bash
source .venv/bin/activate
```

> **Penting:** Jika `.venv` sudah dibuat otomatis oleh PDM (misalnya saat menjalankan `pdm lock`), virtualenv tersebut bisa belum berisi paket dan bahkan tidak memiliki `pip`. Jangan langsung menjalankan `pip install` di virtualenv seperti itu. Gunakan Opsi B (PDM) di bagian 2.3, atau jalankan `ensurepip` seperti dijelaskan pada Opsi A sebelum menginstal dependensi.

### 2.3 Instalasi Dependensi

Opsi A - pip (gunakan setelah virtualenv berisi `pip`):

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Gunakan `python -m pip` (bukan `pip` saja) agar paket pasti terpasang ke interpreter yang sedang aktif. Jika `.venv` belum memiliki `pip`:

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m ensurepip --upgrade
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux/macOS:

```bash
.venv/bin/python -m ensurepip --upgrade
.venv/bin/python -m pip install -r requirements.txt
```

Opsi B - PDM (direkomendasikan jika `.venv` dibuat atau dikelola PDM; membaca `pyproject.toml` dan `pdm.lock`):

```bash
pdm install -G :all
```

Perintah tersebut membuat/mengisi `.venv`, memasang paket sesuai `pdm.lock` (termasuk TensorFlow, OpenCV headless, Flask), dan memasang dependensi dev (`pytest`). Setelah instalasi selesai, verifikasi:

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -c "import cv2, tensorflow, flask, numpy, PIL; print('Dependensi OK')"
```

Linux/macOS:

```bash
.venv/bin/python -c "import cv2, tensorflow, flask, numpy, PIL; print('Dependensi OK')"
```

Dependensi utama yang tercantum di `requirements.txt`: `flask`, `gunicorn` (khusus non-Windows), `tensorflow`, `numpy`, `pillow`, `opencv-python-headless`, `gdown`, `requests`, dan `pytest`.

### 2.4 Siapkan File Model

File model tidak ikut di-commit karena berukuran besar (`.gitignore` mengabaikan `*.keras`). Registry aplikasi mengenali 10 file kanonik di `artifacts/models/`:

```text
artifacts/models/
├── custom_cnn_no_aug.keras      custom_cnn_with_aug.keras
├── resnet50_no_aug.keras        resnet50_with_aug.keras
├── vgg16_no_aug.keras           vgg16_with_aug.keras
├── inceptionv3_no_aug.keras     inceptionv3_with_aug.keras
├── mobilenetv2_no_aug.keras     mobilenetv2_with_aug.keras
└── best_model_info.json
```

**Cara 1 - File lokal.** Letakkan file model yang diinginkan di folder tersebut sesuai nama kanonik `<arsitektur>_<skenario>.keras`. Khusus konfigurasi default `resnet50_with_aug`, file lama `artifacts/models/best_model.keras` tetap didukung sebagai fallback jika file kanoniknya belum ada. Model dengan file yang tidak ditemukan akan tampil tidak tersedia di UI dan mengembalikan `503` bila dipilih.

**Cara 2 - Unduh otomatis model default melalui `MODEL_URL`.** Jika konfigurasi default belum tersedia, aplikasi dapat mengunduhnya saat pertama kali dibutuhkan (atau saat startup jika memakai `python src/app.py` dengan `PRELOAD_MODEL=1`). Model non-default tidak diunduh otomatis dan harus disediakan sebagai file lokal.

Windows PowerShell:

```powershell
$env:MODEL_URL = "https://drive.google.com/file/d/<FILE_ID>/view?usp=sharing"
python src/app.py
```

Linux/macOS:

```bash
export MODEL_URL="https://drive.google.com/file/d/<FILE_ID>/view?usp=sharing"
python src/app.py
```

`MODEL_URL` menerima:

- Link Google Drive yang dibagikan publik (`https://drive.google.com/file/d/<FILE_ID>/view...`) - diunduh dengan `gdown`.
- URL unduhan langsung, misalnya file di Hugging Face (`https://huggingface.co/<user>/<repo>/resolve/main/best_model.keras`) - diunduh dengan `requests`.

Model yang diunduh divalidasi sebagai arsip Keras yang valid lalu dipindahkan secara atomik ke path model default dari `best_model_info.json` (default `artifacts/models/best_model.keras`). Jika file default sudah tersedia, proses unduh dilewati. Jangan gunakan URL yang membutuhkan autentikasi atau token di query string karena URL tersebut tidak boleh dibagikan.

### 2.5 Menjalankan di Windows (PowerShell — Lokal / Development)

**Opsi A — Menggunakan PDM:**

```powershell
pdm install
pdm run start
```

**Opsi B — Menggunakan `venv` & `pip`:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\app.py
```

Akses aplikasi di `http://127.0.0.1:5000`. Jika RAM terbatas, batasi cache model sebelum menjalankan server:

```powershell
$env:MODEL_CACHE_LIMIT = "1"
$env:PRELOAD_MODEL = "0"
python src\app.py
```

| Variable | Default | Keterangan |
|---|---|---|
| `HOST` | `0.0.0.0` | Alamat bind server Flask (`gunicorn.conf.py` default `127.0.0.1`) |
| `PORT` | `5000` | Port server |
| `MODEL_URL` | kosong | URL unduhan model default jika file lokal belum ada |
| `MODEL_CACHE_LIMIT` | `1` | Jumlah maksimum model di cache LRU (1–32) |
| `PRELOAD_MODEL` | `0` | `1` memuat model default saat startup; `0` lazy load |
| `FLASK_DEBUG` | `0` | `1` mode debug Flask (hanya untuk pengembangan lokal) |
| `LOG_LEVEL` | `INFO` | Level logging aplikasi |

### 2.6 Menjalankan di Linux (Debian/Ubuntu — Lokal & Production)

**Setup environment:**

```bash
sudo apt update && sudo apt install -y python3 python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Menjalankan mode production hemat RAM (Gunicorn):**

`gunicorn.conf.py` sudah dikonfigurasi untuk server hemat RAM (`bind=127.0.0.1:5000`, `workers=1`, `worker_class=gthread`, `threads=2`, `timeout=180`, `max_requests=30`, `max_requests_jitter=5`, `preload_app=False`).

```bash
export MODEL_CACHE_LIMIT=1
export PRELOAD_MODEL=0
export TF_ENABLE_ONEDNN_OPTS=0
export TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=2
export TF_NUM_INTRAOP_THREADS=2
export TF_NUM_INTEROP_THREADS=1
gunicorn -c gunicorn.conf.py src.app:app
```

Untuk auto-start di server Debian/Ubuntu melalui `systemd` (dan ekspos publik aman lewat **Cloudflare Tunnel** / `cloudflared`), gunakan template unit yang sudah tersedia di [`deploy/weathervision.service`](deploy/weathervision.service):

```bash
sudo cp deploy/weathervision.service /etc/systemd/system/weathervision.service
sudo systemctl daemon-reload
sudo systemctl enable --now weathervision
```

### 2.7 Verifikasi Cepat Setelah Berjalan

Cek status server:

- **Linux / macOS:**
  ```bash
  curl http://127.0.0.1:5000/health
  ```
- **Windows PowerShell:**
  ```powershell
  Invoke-RestMethod http://127.0.0.1:5000/health
  ```

Halaman utama yang tersedia:

- `/` — Ringkasan & EDA dataset
- `/preprocessing` — Pipeline preprocessing & spesifikasi 5 arsitektur
- `/predict` — Uji model (Single, Side-by-Side, Compare All) + Grad-CAM
- `/analytics` — Dashboard analisis 10 eksperimen, grafik, & confusion matrix
- Modal **Pengaturan** (ikon roda gigi di dock kiri) — tema Siang/Malam, model patokan latar, reset cuaca, dan status `/health`

### 2.8 Menjalankan dengan Docker

Build image. `Dockerfile` menyalin seluruh folder `artifacts/`, sehingga semua file `.keras` yang ada di `artifacts/models/` pada mesin lokal ikut disertakan ke dalam image:

```bash
docker build -t weathervision .
docker run --rm -p 7860:7860 weathervision
```

Jika model default tidak ada di mesin lokal, berikan `MODEL_URL` (hanya mengunduh model default):

```bash
docker run --rm -p 7860:7860 \
  -e MODEL_URL="https://drive.google.com/file/d/<FILE_ID>/view?usp=sharing" \
  weathervision
```

Atau mount folder model dari host agar model lokal (termasuk model non-default) dapat dipakai tanpa rebuild:

```bash
docker run --rm -p 7860:7860 \
  -v "$(pwd)/artifacts/models:/app/artifacts/models:ro" \
  weathervision
```

Akses `http://localhost:7860`. Container menggunakan port `7860`, user non-root, dan health check ke `/health`.

### 2.9 Pengujian Otomatis

```bash
pytest -q
```

Atau melalui PDM:

```bash
pdm run test
```

Jika file model yang dibutuhkan tersedia, hasil yang diharapkan adalah **26 passed**. Cakupan pengujian meliputi `/health`, halaman `/`, `/predict`, `/analytics`, `/api/models`, `/api/samples`, `/api/metrics`, penyajian gambar artefak, validasi ekstensi/isi/ukuran file, validasi arsitektur/augmentasi, prediksi sample dan upload, override arsitektur, Grad-CAM, perbandingan Side-by-Side dan Compare All, kegagalan parsial, serta kondisi semua model tidak tersedia (`503`). Jika model default tidak tersedia, test inferensi terkait akan dilewati otomatis (*skipped*); test perbandingan dengan `custom_cnn` juga dilewati bila file `custom_cnn_no_aug.keras`/`custom_cnn_with_aug.keras` tidak ada.

### 2.10 Dokumentasi API

| Metode | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/` | Landing page: ringkasan proyek, katalog arsitektur, dan status ketersediaan model |
| `GET` | `/predict` | Halaman uji model: Single Model, Side-by-Side Comparison, dan Compare All |
| `GET` | `/analytics` | Dashboard analisis 10 eksperimen, confusion matrix, dan galeri figur |
| `GET` | `/health` | Health check JSON: `status`, versi, `model_available`, `model_loaded`, `loaded_models`, `gradcam_available`, `cache`, dan `best_model` |
| `GET` | `/api/models` | Katalog 5 arsitektur x 2 skenario, daftar 10 model, status ketersediaan, model default, dan `cache` |
| `GET` | `/api/samples` | Daftar 11 gambar contoh bawaan |
| `GET` | `/api/metrics` | Metrik lengkap untuk dashboard analisis |
| `GET` | `/figures/<filename>` | Menyajikan file grafik dari `artifacts/figures/` |
| `POST` | `/api/predict` | Prediksi satu model + Top-3 + Grad-CAM |
| `POST` | `/api/predict/compare` | Perbandingan beberapa model + konsensus (+ Grad-CAM opsional) |

Contoh pemanggilan `/api/predict` dengan file dan model tertentu:

```bash
curl -X POST http://localhost:5000/api/predict \
  -F "file=@contoh-cuaca.jpg" \
  -F "architecture=mobilenetv2" \
  -F "use_aug=false"
```

Contoh dengan gambar contoh bawaan (memakai konfigurasi model default):

```bash
curl -X POST http://localhost:5000/api/predict \
  -F "sample=rain"
```

Field `file` (atau `image`) menerima multipart image dengan ekstensi `.jpg`, `.jpeg`, `.png`, `.webp`, maksimal 10 MB. Field `sample` menerima nama file, label kelas, atau nama tanpa ekstensi dari `static/samples/` (misalnya `rain` atau `rain.jpg`). Untuk `/api/predict`, field opsional `architecture` (alias `arch`) menerima `custom_cnn`, `resnet50`, `vgg16`, `inceptionv3`, atau `mobilenetv2`; field opsional `use_aug` (alias `augmentation`) menerima nilai boolean (`true`/`false`) atau `with_aug`/`no_aug`. Jika tidak dikirim, keduanya mengikuti konfigurasi model terbaik (`resnet50_with_aug`).

Contoh pemanggilan `/api/predict/compare` mode Side-by-Side:

```bash
curl -X POST http://localhost:5000/api/predict/compare \
  -F "file=@contoh-cuaca.jpg" \
  -F "mode=side" \
  -F 'models=[{"arch":"custom_cnn","use_aug":false},{"arch":"resnet50","use_aug":true}]' \
  -F "include_gradcam=true"
```

Contoh Compare All untuk seluruh 10 model (tanpa `models`) atau subset pilihan:

```bash
curl -X POST http://localhost:5000/api/predict/compare \
  -F "sample=rain" \
  -F "mode=all"

curl -X POST http://localhost:5000/api/predict/compare \
  -F "sample=rain" \
  -F "mode=all" \
  -F 'models=[{"arch":"custom_cnn","use_aug":false},{"arch":"mobilenetv2","use_aug":true}]'
```

Ketentuan `/api/predict/compare`:

- `models` adalah array JSON (atau string JSON di multipart) berisi objek `{"arch": ..., "use_aug": ...}`; alias yang diterima adalah `architecture`/`model` untuk arsitektur dan `augmentation` (`with_aug`/`no_aug`) atau `aug` untuk augmentasi. String arsitektur polos juga diterima dan memakai augmentasi default.
- `mode` menerima `side` (alias `pair`/`side_by_side`), `all` (alias `semua`), atau mode perbandingan umum. `mode=all` tanpa `models` otomatis memakai seluruh 10 model; `models=all` juga diterima.
- Minimal 1 dan maksimal 10 model; konfigurasi duplikat dihapus dengan tetap mempertahankan urutan permintaan pertama. Urutan `results` mengikuti urutan permintaan.
- `include_gradcam` (alias `gradcam`) dapat diisi boolean. Jika tidak dikirim, Grad-CAM aktif untuk perbandingan hingga 2 model (Side-by-Side) dan nonaktif untuk `mode=all` atau lebih dari 2 model. UI Compare All selalu mengirim `include_gradcam=false`.
- Jika sebagian model gagal dimuat atau gagal diinferensi, respons tetap `200` dengan `partial=true` dan entri gagal memiliki `error`, `error_type` (`unavailable`/`load_error`/`inference_error`), `prediction: null`, serta `gradcam.skipped=true`. Jika semua model tidak tersedia, respons `503`; jika semua gagal saat inferensi, respons `500`.

Contoh ringkas respons sukses `/api/predict`:

```json
{
  "success": true,
  "filename": "rain.jpg",
  "experiment": "resnet50_with_aug",
  "architecture": "resnet50",
  "use_aug": true,
  "display_name": "ResNet50 + Aug",
  "is_best_model": true,
  "prediction": {
    "label": "rain",
    "title": "Hujan",
    "english": "Rain",
    "probability": 0.99997592,
    "confidence": 99.9976
  },
  "top_k": [
    {"label": "rain", "title": "Hujan", "english": "Rain", "probability": 0.99997592, "confidence": 99.9976},
    {"label": "snow", "title": "Salju", "english": "Snow", "probability": 1.753e-05, "confidence": 0.0018},
    {"label": "rainbow", "title": "Pelangi", "english": "Rainbow", "probability": 2.26e-06, "confidence": 0.0002}
  ],
  "class_info": {"label": "rain", "title": "Hujan", "english": "Rain", "description": "...", "tags": ["..."]},
  "description": "...",
  "gradcam": {
    "available": true,
    "layer": "conv5_block3_out",
    "target_class": "rain",
    "original": "data:image/jpeg;base64,...",
    "heatmap": "data:image/png;base64,...",
    "overlay": "data:image/jpeg;base64,..."
  },
  "model": {
    "experiment": "resnet50_with_aug",
    "architecture": "resnet50",
    "architecture_name": "ResNet50",
    "augmentation": "with_aug",
    "augmentation_label": "With-Aug",
    "use_aug": true,
    "display_name": "ResNet50 + Aug",
    "input_size": 224,
    "selected_on": "val_f1_macro",
    "model_file": "resnet50_with_aug.keras",
    "is_best_model": true
  },
  "inference_ms": 120,
  "elapsed_ms": 201
}
```

Respons `/api/predict/compare` memuat field tingkat atas `success`, `filename`, `mode`, `include_gradcam`, `requested_models`, `completed_models`, `failed_models`, `partial`, `results`, `consensus`, `best_model`, `total_inference_ms`, dan `elapsed_ms`. Setiap entri `results` memuat metadata model, `prediction`, `top_k`, `class_info`, `description`, `gradcam`, `model`, `inference_ms`, dan `success`. Objek `consensus` memuat `prediction`, `label`, `title`, `english`, `count`, `total`, `percentage`, `unanimous`, `has_majority`, `summary`, `display_summary`, dan `distribution`.

Kode status kesalahan umum: `400` untuk format/isi gambar tidak valid, field kosong/tidak valid, arsitektur tidak dikenal, atau daftar model perbandingan tidak valid; `404` untuk sample atau endpoint tidak ditemukan; `413` untuk file melebihi 10 MB; `503` jika model yang diminta tidak tersedia (atau semua model perbandingan tidak tersedia) dan model default tidak dapat diunduh; `500` untuk kegagalan internal atau seluruh model perbandingan gagal diinferensi.

### 2.11 Struktur Proyek

```text
weather-image-classification-dl/
├── artifacts/
│   ├── figures/                  # 8 grafik PNG hasil eksperimen
│   ├── metrics/                  # CSV/JSON/MD metrik (tidak diubah aplikasi)
│   │   ├── experiment_results.csv
│   │   ├── experiment_results.json
│   │   ├── classification_report_best.json
│   │   ├── confusion_matrix_best.csv
│   │   ├── dataset_summary.json
│   │   ├── class_names.json
│   │   ├── data_split.csv
│   │   ├── test_predictions.csv
│   │   ├── analysis.md
│   │   └── corrupt_files.csv / ambiguous_duplicates.csv
│   └── models/
│       ├── best_model_info.json            # metadata model terbaik
│       ├── <arsitektur>_<skenario>.keras   # 10 file kanonik (tidak di-commit)
│       └── best_model.keras                # fallback default (tidak di-commit)
├── dataset/                      # dataset mentah per kelas, tidak di-commit
├── src/
│   ├── app.py                    # backend Flask, registry + cache LRU, API, metrik
│   ├── gradcam.py                # inferensi + Grad-CAM per arsitektur
│   └── train_weather_classification.ipynb
├── static/
│   ├── app.js                    # logika landing, prediksi, perbandingan, analitik
│   ├── style.css                 # tema terang/gelap responsif
│   └── samples/                  # 11 contoh gambar bawaan
├── templates/
│   ├── base.html                 # shell navigasi, tema, lightbox
│   ├── landing.html              # halaman landing
│   ├── predict.html              # halaman uji model dan perbandingan
│   └── analytics.html            # dashboard analisis
├── tests/
│   └── test_app.py               # 26 pengujian endpoint, validasi, perbandingan
├── Dockerfile
├── .dockerignore
├── gunicorn.conf.py
├── pyproject.toml
├── pdm.lock
├── requirements.txt
├── .gitignore
└── README.md
```

### 2.12 Catatan Deployment

- Atur `MODEL_URL` sebagai environment variable/secret di platform deployment, lalu pastikan file model default dapat diunduh publik. Jika platform menyediakan persistent volume, simpan model di `artifacts/models/` agar tidak diunduh berulang saat restart. Untuk fitur perbandingan multi-arsitektur, sediakan file kanonik `<arsitektur>_<skenario>.keras` di folder tersebut (model non-default tidak diunduh otomatis oleh `MODEL_URL`).
- Platform seperti Hugging Face Spaces (Docker), Railway, Render, atau VPS dapat memakai `Dockerfile` yang tersedia. Untuk VPS dengan Gunicorn, jalankan `gunicorn --config gunicorn.conf.py src.app:app` di balik reverse proxy (Nginx/Caddy) dan arahkan domain ke port aplikasi.
- Jalankan health check ke `/health`. Respons `200` dengan `"status": "ok"` menandakan model default tersedia atau sudah ada model termuat; `"status": "degraded"` berarti model default belum ada dan belum termuat. Field `loaded_models`, `gradcam_available`, dan `cache` menunjukkan kondisi cache model LRU.
- Model dimuat secara malas pada request pertama jika memakai Gunicorn, sehingga request pertama bisa lebih lama (mengunduh model default bila perlu, lalu memuat dan melakukan tracing Grad-CAM). Timeout Gunicorn diset 180 detik. Sesuaikan `MODEL_CACHE_LIMIT` (default 2) dengan kapasitas RAM server.
- Jangan meng-commit file `.keras`, dataset, atau `.env` ke repositori publik.

---

## 3. Model Description

### 3.1 Pembersihan Data dan Split Anti-Leakage

1. Semua gambar diperiksa dengan Pillow dan `tf.io.decode_image`; file rusak dicatat di `artifacts/metrics/corrupt_files.csv` (hasil: 0 file rusak).
2. MD5 dihitung untuk setiap file. Gambar dengan MD5 sama tetapi label berbeda ditandai sebagai duplikat ambigu (1 gambar, dicatat di `ambiguous_duplicates.csv`) dan dikeluarkan. Duplikat lainnya dihapus, total 189 gambar dihapus.
3. Split dilakukan **setelah** deduplikasi menggunakan stratified split 70% train, 15% validasi, 15% test dengan `random_state=42`. Tidak ada MD5 yang sama antar split (diverifikasi dengan assertion).
4. Class weight dihitung dengan `compute_class_weight("balanced")` **hanya dari data train**. Nilainya berkisar dari 0,533 untuk `rime` (kelas mayoritas) hingga 2,671 untuk `rainbow` (kelas minoritas).
5. Augmentasi hanya diterapkan pada data train secara on-the-fly, bukan pada validasi atau test, sehingga tidak terjadi kebocoran data.

### 3.2 Preprocessing dan Augmentasi

Alur `tf.data`: decode gambar RGB -> resize antialias ke ukuran input -> pembulatan dan clip ke rentang 0-255 (uint8) -> cache ke disk -> shuffle (train) -> batch 32 -> augmentasi (khusus train `with_aug`) -> `preprocess_input` sesuai arsitektur -> prefetch.

| Arsitektur | Ukuran input | Preprocessing |
|---|---:|---|
| Custom CNN | 224 x 224 | Skala ke [0, 1] |
| ResNet50, VGG16 | 224 x 224 | RGB ke BGR, dikurangi mean ImageNet |
| MobileNetV2 | 224 x 224 | Skala ke [-1, 1] |
| InceptionV3 | 299 x 299 | Skala ke [-1, 1] |

Augmentasi (hanya train, `with_aug`) terdiri dari `RandomFlip("horizontal")`, `RandomRotation(0.15)`, `RandomZoom(0.15)`, `RandomContrast(0.15)`, dan `RandomBrightness(0.15, value_range=(0, 255))`, diterapkan pada piksel 0-255 sebelum preprocessing. Inferensi memakai preprocessing yang sama persis: resize antialias ke `input_size`, clip/round ke 0-255, lalu `preprocess_input` arsitektur terkait.

### 3.3 Arsitektur yang Diuji

- **Custom CNN (baseline)**: 4 blok `Conv2D -> BatchNormalization -> ReLU -> MaxPooling2D -> Dropout(0.15)` dengan filter 32, 64, 128, 256; dilanjutkan `GlobalAveragePooling2D -> Dense(256, ReLU) -> Dropout(0.4) -> Dense(11, softmax)`. Dilatih dari nol.
- **ResNet50**: koneksi residual (skip connection) yang memudahkan training jaringan dalam. Backbone ImageNet `include_top=False`, dilanjutkan `GlobalAveragePooling2D -> Dropout(0.3) -> Dense(11, softmax)`.
- **VGG16**: tumpukan konvolusi 3x3 yang sederhana, dengan head yang sama seperti transfer learning lain.
- **InceptionV3**: konvolusi multi-skala paralel; input 299 x 299.
- **MobileNetV2**: depthwise separable convolution dan inverted residual; ringan untuk deployment.

### 3.4 Skema Training

- **Reproducibility**: seed 42 untuk Python, NumPy, dan Keras; batch size 32; optimizer Adam; loss `sparse_categorical_crossentropy`; bobot awal ImageNet.
- **Transfer learning dua tahap**:
  1. **Stage 1**: base dibekukan, melatih head dengan `learning_rate=1e-3`, maksimal 15 epoch.
  2. **Stage 2**: membuka 30 layer terakhir base (BatchNorm tetap dibekukan/di-inference mode) dengan `learning_rate=1e-5`, maksimal 10 epoch. Bobot Stage 2 hanya dipertahankan jika `val_loss` lebih baik daripada akhir Stage 1; jika tidak, bobot Stage 1 dipulihkan.
- **Custom CNN**: dilatih langsung maksimal 40 epoch dengan `learning_rate=1e-3` tanpa tahap fine-tuning.
- **Callbacks**: `EarlyStopping` memantau `val_loss` (patience 5, restore best weights) dan `ReduceLROnPlateau` (faktor 0.3, patience 2).
- **Class weighting**: bobot kelas seimbang dari data train diberikan pada fungsi loss saat `model.fit`.
- **Pemilihan model terbaik**: berdasarkan **Macro F1 pada data validasi** (`val_f1_macro`), bukan test set, untuk menjaga test set tetap independen. Test set hanya dipakai untuk evaluasi akhir.
- Total 10 eksperimen dijalankan: 5 arsitektur x 2 mode (`no_aug` dan `with_aug`).

### 3.5 Model Terbaik: `resnet50_with_aug`

| Atribut | Nilai |
|---|---|
| Eksperimen | `resnet50_with_aug` |
| Arsitektur | ResNet50 (ImageNet, `include_top=False`) |
| Input | 224 x 224 x 3 |
| Head | `GlobalAveragePooling2D -> Dropout(0.3) -> Dense(11, softmax)` |
| Fine-tuning | Ya (Stage 1 + Stage 2, 30 layer terakhir) |
| Jumlah epoch berjalan | 25 |
| Kriteria seleksi | Macro F1 validasi (0,9069) |
| Akurasi test | **0,8971 (89,71%)** |
| Macro F1 test | **0,9017 (90,17%)** |
| Weighted F1 test | 0,8960 |
| Test loss | 0,3279 |
| Waktu training | 1.921,6 detik |
| Ukuran file model | 200,97 MB |
| File model | `artifacts/models/resnet50_with_aug.keras` (fallback: `best_model.keras`) |
| Metadata | `artifacts/models/best_model_info.json` |

### 3.6 Grad-CAM (Explainable AI)

- **Layer target**: `conv5_block3_out` pada base ResNet50 (feature map 7 x 7 x 2048), yaitu aktivasi blok konvolusi terakhir. Untuk arsitektur lain, implementasi mencari layer `Conv2D` terakhir secara rekursif sebagai fallback.
- **Cara kerja**: prediksi dijalankan dalam `tf.GradientTape`; gradien skor kelas prediksi terhadap feature map konvolusi dirata-ratakan secara global (`GAP` atas dimensi spasial) menjadi bobot kanal. Peta aktivasi kelas dihitung sebagai `ReLU(sum(channel * weight))`, lalu dinormalisasi ke rentang 0-1.
- **Visualisasi**: heatmap `JET` 448 x 448; overlay dibuat dengan mencampur gambar asli dan heatmap (`alpha=0,45`) lalu di-resize mengikuti resolusi gambar asli (maksimal sisi 1024 untuk respons JSON). Respons API berisi data URL base64 untuk `original`, `heatmap`, dan `overlay`.
- **Konsistensi**: model Grad-CAM dibangun dengan menyambungkan kembali base model dan head di Keras 3 sehingga output prediksinya identik dengan model utama (selisih sekitar 1e-7).
- **Optimasi CPU**: modul `src/gradcam.py` menetapkan `TF_ENABLE_ONEDNN_OPTS=0` sebelum TensorFlow diimpor. Pada beberapa build TensorFlow 2.22, GradientTape dengan oneDNN di CPU bisa sangat lambat; setelah warmup, satu prediksi + Grad-CAM berjalan sekitar 0,2 detik pada CPU mesin pengembangan.
- Grad-CAM dihitung untuk kelas dengan probabilitas tertinggi (predicted class), dan bila proses Grad-CAM gagal, API tetap mengembalikan prediksi dengan `gradcam.available=false` beserta alasannya.

---

## 4. Results and Analysis

Semua angka di bawah ini berasal dari artefak eksperimen yang tersimpan di `artifacts/metrics/` dan tidak diubah oleh aplikasi web. Nilai pada README dibulatkan 4 desimal; nilai lengkap tersedia di `experiment_results.csv`, `experiment_results.json`, `classification_report_best.json`, dan `confusion_matrix_best.csv`.

### 4.1 Ringkasan Metrik Model Terbaik

Model terbaik `resnet50_with_aug` dievaluasi pada 1.001 gambar test (stratified, tidak pernah dilihat saat training maupun pemilihan model):

| Metrik | Test | Validasi |
|---|---:|---:|
| Accuracy | 0,8971 | 0,8991 |
| Macro Precision | 0,9021 | 0,9068 |
| Macro Recall | 0,9025 | 0,9072 |
| Macro F1 | **0,9017** | **0,9069** |
| Weighted F1 | 0,8960 | 0,8990 |
| Loss | 0,3279 | - |

Model mencapai Macro F1 di atas 0,90, yang berarti kinerja rata-rata antar 11 kelas seimbang dan tidak hanya didorong kelas mayoritas.

### 4.2 Perbandingan 10 Eksperimen

Diurutkan berdasarkan Macro F1 validasi (kriteria pemilihan model terbaik):

| # | Eksperimen | Augmentasi | Input | Epoch | Fine-tune | Val Macro F1 | Test Acc | Test Macro F1 | Weighted F1 | Test Loss | Waktu (dtk) | Ukuran (MB) |
|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `resnet50_with_aug` | Ya | 224 | 25 | Ya | 0.9069 | 0.8971 | 0.9017 | 0.8960 | 0.3279 | 1921.6 | 200.97 |
| 2 | `vgg16_with_aug` | Ya | 224 | 25 | Ya | 0.8921 | 0.8811 | 0.8879 | 0.8811 | 0.3452 | 2241.0 | 168.57 |
| 3 | `mobilenetv2_no_aug` | Tidak | 224 | 24 | Ya | 0.8868 | 0.8701 | 0.8808 | 0.8694 | 0.3892 | 251.7 | 20.87 |
| 4 | `resnet50_no_aug` | Tidak | 224 | 21 | Tidak | 0.8837 | 0.8841 | 0.8935 | 0.8842 | 0.3401 | 471.3 | 200.97 |
| 5 | `inceptionv3_no_aug` | Tidak | 299 | 25 | Ya | 0.8713 | 0.8761 | 0.8836 | 0.8766 | 0.3660 | 816.6 | 123.81 |
| 6 | `mobilenetv2_with_aug` | Ya | 224 | 25 | Ya | 0.8708 | 0.8561 | 0.8578 | 0.8528 | 0.4227 | 1623.9 | 20.87 |
| 7 | `vgg16_no_aug` | Tidak | 224 | 23 | Ya | 0.8658 | 0.8801 | 0.8878 | 0.8805 | 0.3740 | 1144.9 | 168.57 |
| 8 | `inceptionv3_with_aug` | Ya | 299 | 25 | Ya | 0.8622 | 0.8751 | 0.8804 | 0.8753 | 0.3658 | 3164.9 | 123.81 |
| 9 | `custom_cnn_no_aug` | Tidak | 224 | 33 | Tidak | 0.7374 | 0.7792 | 0.7699 | 0.7774 | 0.7013 | 486.3 | 5.33 |
| 10 | `custom_cnn_with_aug` | Ya | 224 | 25 | Tidak | 0.6772 | 0.7143 | 0.6951 | 0.7075 | 0.8492 | 1625.6 | 5.33 |

Temuan utama:

- Seluruh model transfer learning mengungguli baseline Custom CNN. Dibanding `custom_cnn_no_aug`, `resnet50_with_aug` menaikkan akurasi test dari 0,7792 ke 0,8971 (+0,1179) dan Macro F1 dari 0,7699 ke 0,9017 (+0,1318), dengan loss turun dari 0,7013 ke 0,3279.
- `resnet50_with_aug` adalah satu-satunya model dengan Macro F1 test di atas 0,90.
- Waktu training dipengaruhi jumlah epoch, fine-tuning, dan overhead augmentasi on-the-fly. Eksperimen dengan augmentasi tidak selalu lebih lama karena early stopping dan jumlah epoch berjalan dapat berbeda; perbandingan waktu sebaiknya dibaca sebagai indikasi, bukan benchmark perangkat keras yang ketat.
- Pada `resnet50_no_aug`, fine-tuning tidak dipertahankan karena tidak memperbaiki `val_loss`, sehingga model kembali ke bobot Stage 1. Ini menunjukkan mekanisme pengaman Stage 2 bekerja sesuai rancangan.

### 4.3 Pengaruh Augmentasi

Tabel pengaruh augmentasi terhadap Macro F1 test (dari `artifacts/metrics/analysis.md`):

| Arsitektur | `no_aug` | `with_aug` | Selisih |
|---|---:|---:|---:|
| `custom_cnn` | 0,7699 | 0,6951 | -0,0748 |
| `resnet50` | 0,8935 | 0,9017 | +0,0082 |
| `vgg16` | 0,8878 | 0,8879 | +0,0000 |
| `inceptionv3` | 0,8836 | 0,8804 | -0,0032 |
| `mobilenetv2` | 0,8808 | 0,8578 | -0,0230 |

Analisis:

- Augmentasi menaikkan Macro F1 pada **2 dari 5** arsitektur. Peningkatan paling jelas terjadi pada ResNet50 (+0,0082), sedangkan VGG16 relatif tidak berubah (+0,00004, dibulatkan +0,0000).
- Augmentasi justru menurunkan performa Custom CNN (-0,0748), MobileNetV2 (-0,0230), dan InceptionV3 (-0,0032) dalam konfigurasi ini. Untuk Custom CNN, augmentasi membuat training lebih sulit sehingga model baseline yang berkapasitas lebih kecil tidak sempat konvergen dengan baik; untuk MobileNetV2, augmentasi on-the-fly menambah waktu training sangat besar (251,7 menjadi 1.623,9 detik) tanpa meningkatkan hasil.
- Kesimpulan praktis: augmentasi bukan jaminan perbaikan untuk semua arsitektur. Efeknya bergantung pada kapasitas model, jumlah epoch, dan interaksi dengan fine-tuning. Keputusan model akhir harus berdasarkan validasi, seperti yang dilakukan di proyek ini.

### 4.4 Kinerja per Kelas

Classification report `resnet50_with_aug` pada test set (1.001 gambar):

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `dew` | 0,9515 | 0,9608 | 0,9561 | 102 |
| `fogsmog` | 0,9280 | 0,9431 | 0,9355 | 123 |
| `frost` | 0,7838 | 0,8286 | 0,8056 | 70 |
| `glaze` | 0,7895 | 0,6818 | 0,7317 | 88 |
| `hail` | 0,9759 | 0,9529 | 0,9643 | 85 |
| `lightning` | 0,9825 | 1,0000 | 0,9912 | 56 |
| `rain` | 0,9024 | 0,9487 | 0,9250 | 78 |
| `rainbow` | 0,9706 | 0,9706 | 0,9706 | 34 |
| `rime` | 0,8571 | 0,8772 | 0,8671 | 171 |
| `sandstorm` | 0,9429 | 0,9612 | 0,9519 | 103 |
| `snow` | 0,8391 | 0,8022 | 0,8202 | 91 |
| **Macro Avg** | **0,9021** | **0,9025** | **0,9017** | **1.001** |
| **Weighted Avg** | **0,8960** | **0,8971** | **0,8960** | **1.001** |

- Kelas termudah: `lightning` (F1 0,9912, recall 1,0000), diikuti `rainbow` (0,9706) dan `hail` (0,9643). Ciri visual ketiga kelas ini sangat khas dan kontras.
- Kelas tersulit: `glaze` (F1 0,7317, recall 0,6818), lalu `frost` (0,8056) dan `snow` (0,8202). Kelas-kelas ini melibatkan permukaan es atau salju dengan warna dan tekstur yang mirip.
- Kelas dengan support terbesar, `rime` (171 gambar test), mencapai F1 0,8671; kelas dengan support terkecil, `rainbow` (34 gambar), justru mencapai F1 0,9706. Class weighting membantu menjaga recall kelas kecil seperti `rainbow` dan `lightning`.

### 4.5 Confusion Matrix dan Kesalahan Tersering

Kesalahan prediksi terbanyak pada test set:

| Aktual | Prediksi | Jumlah |
|---|---|---:|
| `snow` | `rime` | 10 |
| `rime` | `glaze` | 10 |
| `glaze` | `rime` | 10 |

Tiga kesalahan teratas seluruhnya terjadi antar kelas berlapis es: `snow` tertukar dengan `rime`, dan `glaze` tertukar dengan `rime` (dua arah). Secara visual, ketiganya dapat memiliki palet putih/biru dan tekstur kristal yang mirip, terutama saat resolusi gambar rendah atau latar belakang tidak jelas. Confusion matrix lengkap 11 x 11 tersedia di `artifacts/metrics/confusion_matrix_best.csv` dan divisualisasikan di dashboard serta galeri di bawah.

### 4.6 Trade-off Akurasi dan Efisiensi

- **Akurasi tertinggi**: `resnet50_with_aug` (Macro F1 0,9017; 200,97 MB; 1.921,6 detik).
- **Alternatif ringan**: `mobilenetv2_no_aug` (Macro F1 0,8808; hanya 20,87 MB dan 251,7 detik, sekitar 10% ukuran ResNet50 dengan selisih Macro F1 ~0,021). Cocok untuk perangkat dengan penyimpanan/RAM terbatas.
- **Alternatif akurasi tinggi tanpa augmentasi**: `resnet50_no_aug` (Macro F1 0,8935; 471,3 detik, 200,97 MB) cukup kompetitif dan lebih cepat dilatih.
- **VGG16 with_aug**: Macro F1 0,8879, tetapi model lebih kecil dari ResNet50 (168,57 MB) dan waktu training paling lama (2.241,0 detik) pada percobaan ini.
- Untuk deployment web ini dipilih ResNet50 dengan augmentasi karena memberikan performa test terbaik dan tetap dapat berjalan di CPU setelah model dimuat.

### 4.7 Visualisasi Hasil

Semua gambar di bawah dihasilkan dari notebook training dan tersimpan di `artifacts/figures/`. Delapan gambar yang sama juga ditampilkan di tab **Analisis** pada Custom Web AI.

**1. Distribusi kelas setelah pembersihan data**

<img src="artifacts/figures/class_distribution.png" alt="Distribusi kelas dataset" width="760">

**2. Contoh gambar tiap kelas**

<img src="artifacts/figures/sample_images_grid.png" alt="Contoh gambar per kelas" width="720">

**3. Pratinjau augmentasi**

<img src="artifacts/figures/augmentation_preview.png" alt="Pratinjau augmentasi" width="760">

**4. Perbandingan no-augmentasi vs augmentasi**

<img src="artifacts/figures/comparison_bar_noaug_vs_aug.png" alt="Perbandingan no augmentasi vs augmentasi" width="760">

**5. Kurva training model terbaik**

<img src="artifacts/figures/training_curves_best_model.png" alt="Kurva training model terbaik" width="760">

**6. Confusion matrix model terbaik**

<img src="artifacts/figures/confusion_matrix_best.png" alt="Confusion matrix model terbaik" width="760">

**7. F1-score per kelas**

<img src="artifacts/figures/per_class_f1_best.png" alt="F1 score per kelas" width="760">

**8. Contoh prediksi benar dan salah**

<img src="artifacts/figures/prediction_samples_best.png" alt="Contoh hasil prediksi" width="720">

### 4.8 Keterbatasan

- Seluruh hasil berasal dari **satu split dan satu seed** (seed 42). Selisih kecil antar model, misalnya VGG16 dengan vs tanpa augmentasi, belum tentu signifikan secara statistik. Untuk klaim yang lebih kuat diperlukan evaluasi multi-seed atau k-fold cross-validation.
- Dataset hanya mencakup 11 kategori cuaca dan dapat mengandung bias pengambilan foto (lokasi, kamera, musim). Model berpotensi kurang generalisasi pada gambar di luar distribusi training.
- Confidence softmax belum dikalibrasi (tidak ada temperature scaling/Platt scaling), sehingga angka confidence tidak boleh ditafsirkan sebagai probabilitas kalibrasi sempurna.
- Grad-CAM bersifat kualitatif dan tidak memiliki ground-truth lokalisasi; peta panas membantu interpretasi tetapi bukan bukti kausal.
- Augmentasi diuji dengan satu konfigurasi tetap; kombinasi augmentasi lain atau jadwal learning rate berbeda dapat memberikan hasil berbeda.

### 4.9 Kesimpulan

1. Model terbaik adalah **`resnet50_with_aug`** yang dipilih berdasarkan Macro F1 validasi 0,9069, dengan hasil test Accuracy **0,8971**, Macro F1 **0,9017**, dan Weighted F1 **0,8960**.
2. Transfer learning terbukti jauh lebih efektif dibanding baseline Custom CNN pada dataset ini.
3. Class weighting dan augmentasi tidak otomatis meningkatkan semua arsitektur; augmentasi membantu ResNet50 tetapi menurunkan beberapa arsitektur lain, sehingga validasi eksperimental tetap diperlukan.
4. Kesalahan utama terkonsentrasi pada kelas berlapis es (`snow`, `rime`, `glaze`) yang secara visual mirip.
5. Custom Web AI berhasil mengintegrasikan model, penjelasan Grad-CAM, dan dashboard analisis dalam satu aplikasi Flask yang siap dijalankan lokal maupun dideploy.

---

## 5. Live Demo Link

Demo online dapat diakses pada alamat berikut setelah proses deployment (ganti placeholder dengan domain hasil deploy):

```text
https://weather.withnisya.my.id/
```

Untuk menjalankan demo secara lokal, gunakan `http://localhost:5000` setelah menjalankan `python src/app.py`. Setelah deployment, pastikan `https://<domain-deploy-kamu>/health` mengembalikan `"status": "ok"` dan model tersedia.
