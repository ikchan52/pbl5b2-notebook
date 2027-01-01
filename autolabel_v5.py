import csv
import re
import shutil
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

APP_ROOT = Path(r"C:\Project\utsaipbl")
NB_ROOT = Path(r"C:\Project\pbl5b2-notebook")
DRAFT_DIR = NB_ROOT / "datasets" / "dataset_v5_draft"
IMG_DIR = DRAFT_DIR / "images"
LBL_DIR = DRAFT_DIR / "labels"
BAK_DIR = DRAFT_DIR / "labels_v4_draft_backup"
CLASSES_PATH = DRAFT_DIR / "classes.txt"
MANIFEST_PATH = DRAFT_DIR / "manifest.csv"
REPORT_PATH = DRAFT_DIR / "autolabel_report.csv"
MODEL_PATH = APP_ROOT / "best.pt"

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SIZE_CLASSES = {"S", "M", "L", "XL"}

CAP_P1_MIN = 0.50
CAP_P2_MIN = 0.60
GREEN_P1_MIN = 0.25
SIZE_P1_MIN = 0.30
FALLBACK_MIN = 0.15
CLAHE_CLIP_LIMIT = 3.0

GREEN_HSV_H_MIN = 35
GREEN_HSV_H_MAX = 85
GREEN_HSV_S_MIN = 35
GREEN_HSV_V_MIN = 35
GREEN_VERIFY_FULL_MIN = 40.0
GREEN_VERIFY_CORE_MIN = 15.0


def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_out = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_out, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def is_true_green_bottle(img, xyxy):
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, int(round(xyxy[0]))))
    y1 = max(0, min(h - 1, int(round(xyxy[1]))))
    x2 = max(x1 + 1, min(w, int(round(xyxy[2]))))
    y2 = max(y1 + 1, min(h, int(round(xyxy[3]))))
    crop = img[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 3 or crop.shape[1] < 3:
        return True, 100.0, 100.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= GREEN_HSV_H_MIN)
        & (hsv[:, :, 0] <= GREEN_HSV_H_MAX)
        & (hsv[:, :, 1] >= GREEN_HSV_S_MIN)
        & (hsv[:, :, 2] >= GREEN_HSV_V_MIN)
    )
    ch, cw = mask.shape[:2]
    if cw >= ch:
        t1 = max(1, cw // 3)
        t2 = max(t1 + 1, (2 * cw) // 3)
        my1 = int(ch * 0.2)
        my2 = max(my1 + 1, int(ch * 0.8))
        core = mask[my1:my2, :]
        parts = (core[:, :t1], core[:, t1:t2], core[:, t2:])
    else:
        t1 = max(1, ch // 3)
        t2 = max(t1 + 1, (2 * ch) // 3)
        mx1 = int(cw * 0.2)
        mx2 = max(mx1 + 1, int(cw * 0.8))
        core = mask[:, mx1:mx2]
        parts = (core[:t1, :], core[t1:t2, :], core[t2:, :])
    core_ratios = [float(p.mean()) * 100.0 if p.size else 0.0 for p in parts]
    full_pct = float(mask.mean()) * 100.0 if mask.size else 0.0
    min_core_pct = min(core_ratios)
    is_green = not (full_pct < GREEN_VERIFY_FULL_MIN and min_core_pct < GREEN_VERIFY_CORE_MIN)
    return is_green, full_pct, min_core_pct


def estimate_size_from_long_frac(long_frac):
    if long_frac >= 0.93:
        return "XL"
    if long_frac >= 0.74:
        return "L"
    if long_frac >= 0.66:
        return "M"
    return "S"


def extract_sid(stem):
    m = re.search(r"scan_(\d+)_raw", stem, re.I)
    return int(m.group(1)) if m else -1


def to_sec(hms):
    parts = str(hms or "").strip().split(":")
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return None


def load_group_map():
    gmap = {}
    if not MANIFEST_PATH.exists():
        return gmap
    with MANIFEST_PATH.open("r", encoding="utf-8-sig") as f:
        mrows = list(csv.DictReader(f))
    groups = []
    for r in mrows:
        sid = int(r["scan_id"]) if str(r.get("scan_id", "")).isdigit() else -1
        sec = to_sec(r.get("time", ""))
        if not groups or sid < 0 or sec is None:
            groups.append([r])
            continue
        prev = groups[-1][-1]
        psid = int(prev["scan_id"]) if str(prev.get("scan_id", "")).isdigit() else -1
        psec = to_sec(prev.get("time", ""))
        gap_t = (sec - psec) if (psec is not None and sec >= psec) else 999
        gap_id = (sid - psid) if (psid >= 0 and sid >= psid) else 999
        if gap_t <= 45 and gap_id <= 6:
            groups[-1].append(r)
        else:
            groups.append([r])
    for idx, grp in enumerate(groups, 1):
        gname = f"G{idx:02d}"
        for r in grp:
            fn = str(r.get("filename", "")).strip()
            if fn:
                gmap[fn] = gname
    return gmap


def predict_dets(model, names, img, dev, unflip_w=None):
    res = model.predict(source=img, conf=0.10, imgsz=640, device=dev, verbose=False)[0]
    dets = []
    if res.boxes is None:
        return dets
    for b in res.boxes:
        cid = int(b.cls[0].item())
        conf = float(b.conf[0].item())
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
        if unflip_w is not None:
            x1, x2 = float(unflip_w) - x2, float(unflip_w) - x1
        dets.append((conf, str(names[cid]), x1, y1, x2, y2))
    dets.sort(key=lambda x: -x[0])
    return dets


def main():
    if not IMG_DIR.exists() or not LBL_DIR.exists():
        raise SystemExit(f"Folder draft tidak lengkap: {DRAFT_DIR}")

    classes = [
        ln.strip()
        for ln in CLASSES_PATH.read_text(encoding="utf-8-sig").splitlines()
        if ln.strip()
    ]
    name_to_id = {c: i for i, c in enumerate(classes)}

    if not BAK_DIR.exists():
        shutil.copytree(LBL_DIR, BAK_DIR)
        print(f"Backup label lama tersimpan ke: {BAK_DIR}")
    else:
        print(f"INFO: Backup lama sudah ada di: {BAK_DIR}")

    dev = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(MODEL_PATH))
    raw_names = model.names
    names = (
        {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, dict)
        else {i: str(v) for i, v in enumerate(raw_names)}
    )
    gmap = load_group_map()

    img_files = sorted(
        (p for p in IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS),
        key=lambda p: (extract_sid(p.stem) if extract_sid(p.stem) >= 0 else 999999, p.name),
    )

    before_cnt = Counter()
    after_cnt = Counter()
    grp_after = {}
    changed = 0
    report_rows = []

    print(f"Menjalankan auto-label 3-pass + GREEN-VERIFY pada {len(img_files)} foto (device={dev})...")

    for p in img_files:
        lbl_p = LBL_DIR / f"{p.stem}.txt"
        old_raw = lbl_p.read_text(encoding="utf-8-sig").strip() if lbl_p.exists() else ""
        if old_raw:
            old_cid = int(old_raw.splitlines()[0].split()[0])
            old_cls = classes[old_cid] if 0 <= old_cid < len(classes) else str(old_cid)
        else:
            old_cls = "BG"
        before_cnt[old_cls] += 1

        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]

        p1 = predict_dets(model, names, im, dev)
        pc = predict_dets(model, names, apply_clahe(im), dev)
        pf = predict_dets(model, names, cv2.flip(im, 1), dev, unflip_w=w)

        p1_cap = [d for d in p1 if d[1] == "TUTUP" and d[0] >= CAP_P1_MIN]
        c_cap = [d for d in pc if d[1] == "TUTUP" and d[0] >= CAP_P2_MIN]
        f_cap = [d for d in pf if d[1] == "TUTUP" and d[0] >= CAP_P2_MIN]

        p1_grn_true, p1_grn_false = [], []
        for d in p1:
            if d[1] == "HIJAU" and d[0] >= GREEN_P1_MIN:
                ok_g, gf, gm = is_true_green_bottle(im, d[2:6])
                if ok_g:
                    p1_grn_true.append((d, gf, gm))
                else:
                    p1_grn_false.append((d, gf, gm))

        c_grn_true = [
            (d, *is_true_green_bottle(im, d[2:6])[1:])
            for d in pc
            if d[1] == "HIJAU" and d[0] >= GREEN_P1_MIN and is_true_green_bottle(im, d[2:6])[0]
        ]
        f_grn_true = [
            (d, *is_true_green_bottle(im, d[2:6])[1:])
            for d in pf
            if d[1] == "HIJAU" and d[0] >= GREEN_P1_MIN and is_true_green_bottle(im, d[2:6])[0]
        ]

        p1_sz = [d for d in p1 if d[1] in SIZE_CLASSES and d[0] >= SIZE_P1_MIN]

        chosen_cls = "BG"
        chosen_box = None
        src_rule = "no_det"
        conf_used = 0.0

        cap_cands = (
            [(d, "P1-cap") for d in p1_cap]
            + [(d, "CLAHE-cap") for d in c_cap]
            + [(d, "FLIP-cap") for d in f_cap]
        )
        grn_cands = (
            [(item[0], f"P1-green({item[1]:.1f}/{item[2]:.1f})") for item in p1_grn_true]
            + [(item[0], f"CLAHE-green({item[1]:.1f}/{item[2]:.1f})") for item in c_grn_true]
            + [(item[0], f"FLIP-green({item[1]:.1f}/{item[2]:.1f})") for item in f_grn_true]
        )

        if cap_cands:
            best_d, src_rule = max(cap_cands, key=lambda x: x[0][0])
            chosen_cls = "TUTUP"
            chosen_box = best_d[2:6]
            conf_used = best_d[0]
        elif grn_cands:
            best_d, src_rule = max(grn_cands, key=lambda x: x[0][0])
            chosen_cls = "HIJAU"
            chosen_box = best_d[2:6]
            conf_used = best_d[0]
        elif p1_sz:
            best_d = p1_sz[0]
            chosen_cls = best_d[1]
            chosen_box = best_d[2:6]
            conf_used = best_d[0]
            src_rule = "P1-size"
        elif p1_grn_false:
            best_d, gf, gm = max(p1_grn_false, key=lambda x: x[0][0])
            x1, y1, x2, y2 = best_d[2:6]
            bw_px = max(0.0, min(float(w), x2) - max(0.0, x1))
            bh_px = max(0.0, min(float(h), y2) - max(0.0, y1))
            lf = max(bw_px, bh_px) / max(1.0, float(max(w, h)))
            chosen_cls = estimate_size_from_long_frac(lf)
            chosen_box = best_d[2:6]
            conf_used = best_d[0]
            src_rule = f"green-verify->geo(lf={lf:.2f},full={gf:.1f},min={gm:.1f})"
        else:
            p1_low = [d for d in p1 if d[1] in SIZE_CLASSES and d[0] >= FALLBACK_MIN]
            if p1_low:
                best_d = p1_low[0]
                chosen_cls = best_d[1]
                chosen_box = best_d[2:6]
                conf_used = best_d[0]
                src_rule = "low-conf-size"

        if chosen_box is None or chosen_cls == "BG":
            out_txt = ""
            chosen_cls = "BG"
        else:
            x1 = max(0.0, min(float(w), chosen_box[0]))
            y1 = max(0.0, min(float(h), chosen_box[1]))
            x2 = max(0.0, min(float(w), chosen_box[2]))
            y2 = max(0.0, min(float(h), chosen_box[3]))
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            bw = (x2 - x1) / float(w)
            bh = (y2 - y1) / float(h)
            if bw <= 0.002 or bh <= 0.002:
                out_txt = ""
                chosen_cls = "BG"
            else:
                cx = ((x1 + x2) / 2.0) / float(w)
                cy = ((y1 + y2) / 2.0) / float(h)
                cid = name_to_id[chosen_cls]
                out_txt = f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"

        tmp = lbl_p.with_suffix(".txt.tmp")
        tmp.write_text(out_txt, encoding="utf-8")
        tmp.replace(lbl_p)

        after_cnt[chosen_cls] += 1
        grp = gmap.get(p.name, "NEW")
        grp_after.setdefault(grp, Counter())[chosen_cls] += 1
        if old_cls != chosen_cls:
            changed += 1

        report_rows.append({
            "group": grp,
            "filename": p.name,
            "old_cls": old_cls,
            "new_cls": chosen_cls,
            "changed": "YES" if old_cls != chosen_cls else "NO",
            "conf": round(conf_used, 4),
            "rule": src_rule,
        })

    with REPORT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        wcsv = csv.DictWriter(
            f, fieldnames=["group", "filename", "old_cls", "new_cls", "changed", "conf", "rule"]
        )
        wcsv.writeheader()
        wcsv.writerows(report_rows)

    print(f"\n=== HASIL AUTO-LABEL ({changed} / {len(img_files)} label berubah) ===")
    print("SEBELUM:", dict(sorted(before_cnt.items())))
    print("SESUDAH:", dict(sorted(after_cnt.items())))
    print("\n=== SEBARAN BARU PER GRUP ===")
    for g in sorted(grp_after):
        print(f"  {g}: {dict(sorted(grp_after[g].items()))}")
    print(f"\nLaporan detail: {REPORT_PATH}")


if __name__ == "__main__":
    main()