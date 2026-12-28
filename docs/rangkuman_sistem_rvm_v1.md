# Rangkuman Lengkap: Finalisasi Hybrid RVM Inference Engine

Dokumen ini merangkum seluruh proses pengujian, *debugging*, refaktorisasi kode, kalibrasi, dan keputusan arsitektur yang telah dikerjakan untuk sistem *Reverse Vending Machine* (RVM).

---

## 1. Arsitektur Hybrid Inference Engine

Sistem menggabungkan dua model berbasis **YOLOv8n** yang berjalan paralel dengan konfigurasi tanpa `agnostic_nms` (`iou=0.45`) agar deteksi tutup dan ukuran botol tidak saling menghapus:

* **Primary Engine (`best.pt`):** Model *custom-trained* (resolusi `640×640`) dengan 5 kelas spesifik yang terurut secara alfabetis di dalam metadata `model.names`:
  * `{0: 'L', 1: 'M', 2: 'S', 3: 'TUTUP', 4: 'XL'}`
  * *Catatan:* Urutan alfabetis ini 100% sinkron dengan file label `.txt` dan telah tervalidasi melalui distribusi luas *bounding box* dataset. File `classes.txt` tidak diperlukan saat *inference* karena metadata sudah tertanam di `best.pt`.
* **Fallback Engine (`yolov8n.pt`):** Model *pretrained* COCO yang difilter khusus untuk *class ID* `39` (`bottle`). Berfungsi sebagai jangkar objek fisik dan pengukur dimensi geometris ketika `Primary Engine` hanya mendeteksi `TUTUP` atau saat menemukan botol di luar dataset.

---

## 2. Kalibrasi & Parameter Sistem

### A. Asymmetric Thresholding
Ambang batas keyakinan (*confidence threshold*) dirancang asimetris demi keamanan mekanisme pencacah (*fail-safe*):

| Parameter | Nilai | Fungsi |
| :--- | :--- | :--- |
| `CONF_RAW` | `0.10` | Menarik seluruh kandidat prediksi mentah untuk log `[RAW DIAGNOSTIC]`. |
| `CONF_CAP_MIN` | `0.25` | Ambang rendah/sensitif agar tutup botol tetap tertangkap dan ditolak. |
| `CONF_SIZE_MIN` | `0.30` | Ambang minimum pembacaan kandidat kelas ukuran (`S`, `M`, `L`, `XL`). |
| `CONF_FALLBACK` | `0.35` | Ambang deteksi botol umum pada `Fallback Engine` (COCO). |
| `CONF_ACCEPT_MIN` | `0.85` | Ambang ketat (*fail-safe*) sebelum mengeluarkan perintah `open_gate`. |

### B. Kalibrasi Ukuran Geometris (`area_ratio = w_norm × h_norm`)
Digunakan pada fungsi `estimasi_ukuran_bbox()` untuk menentukan ukuran botol dari proporsi luas *bounding box*:
* **S (*Small*):** `< 0.1744` (rata-rata dataset: `0.1403`)
* **M (*Medium*):** `0.1744 – 0.2423` (rata-rata dataset: `0.2084`)
* **L (*Large*):** `0.2423 – 0.3568` (rata-rata dataset: `0.2761`)
* **XL (*Extra Large*):** `> 0.3568` (rata-rata dataset: `0.4376`)

---

## 3. Aturan Bisnis & Alur *State Machine*

Setiap *frame* diproses secara berurutan melalui logika berikut:

1. **IoU Deduplication (`bottle_count`):** Menggabungkan kotak ukuran `Primary Engine` (`>= 0.30`) dan kotak `Fallback Engine` (`>= 0.35`) menggunakan *Intersection over Union* (IoU) agar 1 botol fisik yang terdeteksi oleh kedua model tetap dihitung sebagai 1 botol.
2. **Validasi Ruang Kosong & *Anti-Cheat*:**
   * `bottle_count == 0` $\rightarrow$ **`reject`** (`no_bottle_detected`).
   * `bottle_count > 1` $\rightarrow$ **`reject`** (`multiple_bottles_detected`).
3. **Prioritas Tutup (*Cap-First Rule*):**
   * Jika label `TUTUP` terdeteksi (`>= 0.25`) $\rightarrow$ **`reject`** (`cap_detected`), `has_cap = true`.
   * Nilai `bottle_size` diambil dari rasio luas kotak `Fallback Engine` (atau beralih ke `Primary Engine` jika *Fallback* kosong), sedangkan `confidence` diisi skor `TUTUP` tertinggi.
4. **Validasi Kelayakan (*Fail-Safe Gate*):**
   * Jika tidak ada tutup dan `Primary Engine` mendeteksi ukuran dengan `confidence >= 0.85` $\rightarrow$ **`accept`**, `action = "open_gate"`.
   * Jika `0.30 <= confidence < 0.85` $\rightarrow$ **`reject`** (`low_confidence_uncertain`).
5. **Penanganan Botol Asing (*Unverified Fallback*):**
   * Jika botol hanya terdeteksi oleh `Fallback Engine` tanpa konfirmasi `Primary Engine` $\rightarrow$ **`reject`** (`unverified_bottle_fallback`).

---

## 4. Kontrak Data (*JSON Contract Payload*)

Output akhir dikemas dalam format JSON standar untuk integrasi ke aplikasi web dan mikrokontroler ESP32:

```json
{
  "timestamp": "2026-12-07T02:32:00Z",
  "bottle_detected": true,
  "bottle_count": 1,
  "bottle_size": "M",
  "has_cap": false,
  "detection_type": "primary_engine",
  "decision": "accept",
  "action": "open_gate",
  "confidence": 0.9245,
  "reject_reason": null
}
```

---

## 5. Temuan Pengujian & Perbaikan Kode di Colab

* **Perbaikan Bug Skrip Inference:**
  * Memperbaiki `NameError: kandidat_botol` dengan menyatukan daftar kotak visualisasi ke variabel `kotak_visual` / `boxes_to_draw`.
  * Memperbaiki *unpacking tuple* pada `ukur_dari_bbox()` agar `bottle_size` di JSON selalu berupa *string* murni.
  * Merefaktor kode menjadi **4 fungsi modular** (`estimasi_ukuran_bbox`, `jalankan_deteksi`, `evaluasi_keputusan_rvm`, `tampilkan_hasil`) beserta *docstring* agar mudah dibaca dan dijelaskan saat presentasi dosen.
* **Temuan Tes Gambar Katalog (`images (13).jpg` — Le Minerale):**
  * Latar putih polos (`#FFFFFF`) dan warna tutup biru muda membuat kontras tutup rendah sehingga skor `TUTUP` tidak terdeteksi (`< 10%`).
  * Sistem **tetap berhasil mengamankan mesin** karena mekanisme *fail-safe* menahan skor ukuran `M` (`76.46%`) sebagai `REJECT (low_confidence_uncertain)`.
* **Temuan Tes Foto Fisik (`IMG_20261205_173304.jpg`):**
  * Deteksi tutup sangat akurat (`TUTUP: 92.98%`) dan memicu `REJECT (cap_detected)`.
  * Alur *fallback* dimensi berjalan mulus (`area_ratio = 0.1510` $\rightarrow$ `bottle_size: "S"` karena jarak foto lebih jauh dari posisi tripod dataset).

---

## 6. Infrastruktur & Rekomendasi Perangkat Keras

* **Docker Label Studio:** Sudah selesai digunakan dan telah dimatikan (`docker stop`) untuk menghemat RAM/CPU saat menjalankan web dan model YOLO di PyCharm. *Volume* data tetap dipertahankan jika suatu saat butuh membuat Dataset V2.
* **Rekomendasi Pengecatan Ruang Pindai RVM:** Gunakan **cat semprot akrilik hitam *doff* (*flat/matte black*)** untuk bagian dalam kompartemen botol. Warna hitam *doff* mencegah pantulan cahaya lampu LED (*glare*) dan memberikan kontras tepi maksimal bagi botol bening maupun tutup warna terang.