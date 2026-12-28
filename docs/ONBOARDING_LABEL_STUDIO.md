# Onboarding Label Studio — Proyek RVM Aquahub (PBL 5B2)

Panduan singkat dari instalasi sampai export **`YOLO with Images`** yang siap dipakai di `notebooks/local/train_local.ipynb`.

---

## 1. Instalasi & Menjalankan Label Studio

Disarankan memakai virtual environment terpisah atau venv proyek:

```powershell
pip install label-studio
label-studio start
```

Buka browser ke **`http://localhost:8080`**, buat akun lokal, lalu klik **`Create Project`** (contoh nama: `PBL 5B2`).

---

## 2. Konfigurasi Labeling Interface (6 Kelas Wajib)

Masuk ke **`Settings → Labeling Interface → Code`**, lalu tempel XML ini **tanpa mengubah urutan/nama kelas**:

```xml
<View>
  <Header value="RVM Aquahub — 6 Kelas Botol PET"/>
  <Image name="image" value="$image" zoom="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="HIJAU" background="#16a085"/>
    <Label value="L" background="#f59e0b"/>
    <Label value="M" background="#3b82f6"/>
    <Label value="S" background="#22c55e"/>
    <Label value="TUTUP" background="#ef4444"/>
    <Label value="XL" background="#8b5cf6"/>
  </RectangleLabels>
</View>
```

Urutan ID kelas yang dipakai model (`classes.txt`):

| ID | Kelas | Kriteria |
|---:|---|---|
| `0` | **`HIJAU`** | Semua botol **berbahan plastik hijau** (bertutup maupun tanpa tutup) |
| `1` | **`L`** | Botol bening `750 – 1000 mL` **tanpa tutup** |
| `2` | **`M`** | Botol bening `450 – 600 mL` **tanpa tutup** |
| `3` | **`S`** | Botol bening `250 – 390 mL` **tanpa tutup** |
| `4` | **`TUTUP`** | Semua botol bening yang **masih bertutup** (ukuran apa pun) |
| `5` | **`XL`** | Botol bening `1500 mL` **tanpa tutup** |

---

## 3. Upload Foto ke Project

1. Klik **`Import`** di dalam project.
2. Upload maksimal **100 foto per batch** (batas aman *direct upload* Label Studio).
   - Jika fotonya > 100, pecah menjadi `batch_1`, `batch_2`, dst.
3. Tidak perlu khawatir dengan prefix *hash* acak Label Studio (contoh: `8141ebbc-BG_026.jpg`). Skrip split di `train_local.ipynb` mengenali domain `Open` vs `Baki` lewat **sidik jari MD5** & resolusi `800×348`.

---

## 4. Aturan Anotasi Wajib (Jangan Sampai Salah!)

### Prioritas Kelas
**`HIJAU` > `TUTUP` > Ukuran (`S` / `M` / `L` / `XL`)**

- Botol **hijau bertutup** → tetap beri label **`HIJAU`** *(bukan `TUTUP`)*.
- Botol **bening berlabel hijau** (contoh: `Frestea`, `Sprite` bening) → beri label **ukuran aslinya** (`S`/`M`/`L`), **bukan** `HIJAU`.
- Botol **bening tanpa tutup** yang masih ada **cincin segel leher** (ring biru/putih/hijau) → beri label **ukuran aslinya**, **bukan** `TUTUP`.

### Aturan Bounding Box
- **1 botol = 1 kotak saja** (pastikan tidak ada kotak titik kecil nyasar!).
- Selimuti **seluruh bodi botol** dari dasar sampai ujung mulut/tutup botol (jangan kotaki tutupnya saja).
- Jika ujung tutup sedikit terpotong di tepi layar tetapi masih terlihat, tetap beri label **`TUTUP`** dan tarik kotak sampai tepi frame.

### Aturan Foto Kosong / Non-Botol (`BG`)
- **JANGAN klik `Skip`!** *(Task yang di-`Skip` bisa hilang saat export.)*
- Biarkan **tanpa kotak**, lalu klik **`Submit`** kosong agar file `.txt` kosong (`0 byte`) ikut ter-export sebagai *negative sample*.

### Shortcut Cepat
- **`1`–`6`** → pilih kelas label
- **`Ctrl + Enter`** → `Submit` & lanjut foto berikutnya
- **`Backspace` / `Delete`** → hapus kotak yang salah
- **Saat mengedit label lama:** wajib klik tombol biru **`Update`** di kanan bawah agar perubahan tersimpan ke database!

---

## 5. Export Dataset Siap Training

1. Pastikan seluruh task sudah di-`Submit` (tidak ada yang menggantung di `Skip`).
2. Klik **`Export`** → pilih format **`YOLO with Images`** *(jangan `YOLO` saja tanpa gambar)*.
3. Ekstrak `.zip` ke root repo sebagai `Dataset V3/` (atau `Dataset V4/`):
   ```text
   Dataset V3/
   ├── classes.txt
   ├── images/
   └── labels/
   ```
4. Simpan 1 salinan `.zip` asli ke Google Drive / Hugging Face Private sebagai backup berversi.

---

## 6. Checklist QC Cepat Sebelum Training
- [ ] Urutan `classes.txt` persis: `HIJAU`, `L`, `M`, `S`, `TUTUP`, `XL`.
- [ ] Jumlah file `images/` = jumlah file `labels/`.
- [ ] Tidak ada gambar dengan `> 1` kotak pada 1 botol.
- [ ] Tidak ada foto `BG` yang berisi kotak.
- [ ] Semua botol `HIJAU` bertutup tetap berlabel `HIJAU` (bukan `TUTUP`).
- [ ] Semua botol bening `uncapped` dengan ring segel tetap berlabel `S`/`M`/`L`/`XL` (bukan `TUTUP`).
