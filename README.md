# RVM Aquahub — Training & Experimentation Notebooks (`pbl5b2-notebook`)

Repository khusus notebook training, eksperimen, dan dokumentasi model **YOLOv8n** 6 kelas (`HIJAU`, `L`, `M`, `S`, `TUTUP`, `XL`) untuk proyek PBL 5B2 (Reverse Vending Machine).

> **Catatan:** Folder dataset gambar (`Dataset V3/`, `datasets/`, `photo-dataset/`) serta bobot model (`*.pt`, `runs/`) sengaja di-ignore dari Git agar repo tetap ringan. Simpan arsip dataset di Google Drive / Hugging Face Private.

## Tautan Cepat
- [Dataset Google Drive (`Dataset V3` + Arsip)](https://drive.google.com/drive/folders/1mPpEMjiGfMVeQfmXKGEaZwpB874Ra-dE?usp=sharing) — download & ekstrak ke root repo sebagai `Dataset V3/`
- [Weights Google Drive (`best.pt` v2 & v3)](https://drive.google.com/drive/folders/1_0UrkWRgoKJpQxJdIXAyKnPKLJXlx5cR?usp=sharing) — arsip bobot model hasil training
- [Onboarding Label Studio](docs/ONBOARDING_LABEL_STUDIO.md) — setup, XML 6 kelas, aturan anotasi, & export `YOLO with Images`
- [Notebook Training Lokal (`train_local.ipynb`)](notebooks/local/train_local.ipynb) — pipeline v3 (`MD5` split + fine-tune + deep diagnostics)
- [Rangkuman Sistem RVM v1](docs/rangkuman_sistem_rvm_v1.md) — catatan arsitektur sistem

## Struktur Repo

```text
pbl5b2-notebook/
├── notebooks/
│   ├── local/
│   │   └── train_local.ipynb      # Pipeline v3: MD5 Open/Baki split + fine-tune + deep diagnostics
│   └── colab/
│       ├── train_colab.ipynb
│       ├── inference.ipynb
│       └── scrap.ipynb
├── docs/
│   ├── ONBOARDING_LABEL_STUDIO.md   # Panduan setup, aturan anotasi & export YOLO Label Studio
│   ├── aturan_konversi_poin_mesin_rvm.xlsx
│   └── rangkuman_sistem_rvm_v1.md
├── requirements.txt
└── .gitignore
```

## Setup Lokal (Windows / GPU NVIDIA)

1. Clone repository:
   ```powershell
   git clone https://github.com/ikchan52/pbl5b2-notebook.git
   cd pbl5b2-notebook
   ```
2. Buat virtual environment & install dependency:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   *(Untuk GPU NVIDIA, pastikan `torch` terpasang versi CUDA.)*
3. Taruh folder dataset hasil export Label Studio (**`YOLO with Images`**) di root repo sebagai `Dataset V3/` (`images/`, `labels/`, `classes.txt`), serta opsional arsip `photo-dataset/{Open,Baki}` untuk pemetaan MD5 otomatis.
4. Buka `notebooks/local/train_local.ipynb`, pilih kernel `.venv`, lalu jalankan cell 1 sampai 6.

## Ringkasan Pipeline `train_local.ipynb` (v3)
1. **Cek GPU & Environment** — verifikasi PyTorch CUDA (`RTX 4050`).
2. **Verifikasi Dataset (`Dataset V3/`)** — cek pasangan `images/` ↔ `labels/` & distribusi 6 kelas + `BG`.
3. **Stratified Split v3** — pencocokan **MD5** ke `photo-dataset/` (fallback resolusi `800×348` → `Baki`); **`100% Open → train`**, **`Baki → 4:1:1`** (`datasets/split_v3/data.yaml`).
4. **Fine-Tune YOLOv8n v3** — `epochs=120`, `patience=25`, `imgsz=640`, `batch=16`, `cache=True`, `hsv_h=0.01`, `hsv_v=0.5`, `close_mosaic=10`.
5. **Evaluasi Standar & Per-Class Metrics** pada `test` split (`100% Baki`).
6. **Deep Diagnostics** — Confusion Matrix, PR/F1 Curve, training curves, audit FP/FN (`BG` included), galeri error, cek threshold produksi `0.80`, dan benchmark kecepatan inferensi.

## Deploy Model ke Engine Inferensi
Setelah training selesai, salin `runs/rvm_yolov8n_v3/weights/best.pt` ke repo engine (`pbl-aiengine/best.pt`), backup model lama terlebih dahulu, lalu restart `python server.py`.
