import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

NB_ROOT = Path(r"C:\Project\pbl5b2-notebook")
SPLIT_V3 = NB_ROOT / "datasets" / "split_v3"
DRAFT_DIR = NB_ROOT / "datasets" / "dataset_v5_draft"
SPLIT_V5 = NB_ROOT / "datasets" / "split_v5"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

SIZE_CLASSES = {"S", "M", "L", "XL"}


def extract_sid(stem: str) -> int:
    m = re.search(r"scan_(\d+)_raw", stem, re.I)
    return int(m.group(1)) if m else -1


def to_sec(hms: str):
    parts = str(hms or "").strip().split(":")
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return None


def load_group_map(manifest_path: Path, state_map: dict) -> dict:
    gmap = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8-sig") as f:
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

    for fn, st in state_map.items():
        if isinstance(st, dict) and st.get("group"):
            gmap[fn] = str(st["group"])
    return gmap


def read_gt_class(lbl_path: Path, names_map: dict) -> tuple[str, int]:
    if not lbl_path.exists():
        return "BG", 0
    raw = lbl_path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not raw:
        return "BG", 0
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    cid = int(lines[0].split()[0])
    return names_map.get(cid, str(cid)), len(lines)


def split_live_groups(items: list[dict]):
    by_grp = defaultdict(list)
    for it in items:
        by_grp[it["group"]].append(it)

    grp_cls = {}
    grp_size = {}
    total_cls = Counter()
    for g, glist in sorted(by_grp.items()):
        c = Counter(x["cls"] for x in glist)
        grp_cls[g] = c
        grp_size[g] = len(glist)
        total_cls.update(c)

    n_total = len(items)
    target_test = max(6, round(n_total * 0.15)) if n_total >= 18 else 0
    target_val = max(6, round(n_total * 0.15)) if n_total >= 18 else 0

    train_rem_cls = Counter(total_cls)
    assigned = {}

    def can_hold_out(gname: str) -> bool:
        if grp_size[gname] > 9:
            return False
        for c, cnt in grp_cls[gname].items():
            if total_cls[c] < 2:
                return False
            # Sisakan minimal 50% dan minimal 1 gambar per kelas di train_live
            if train_rem_cls[c] - cnt < max(1, (total_cls[c] + 1) // 2):
                return False
        return True

    def pick_bucket(bucket_name: str, target_sz: int):
        picked = []
        cur_sz = 0
        covered = set()
        while cur_sz < target_sz:
            rem_need = target_sz - cur_sz
            cands = []
            for g in sorted(by_grp):
                if g in assigned:
                    continue
                gsz = grp_size[g]
                if gsz > rem_need + 3:
                    continue
                if not can_hold_out(g):
                    continue
                new_cls = len(set(grp_cls[g].keys()) - covered)
                cands.append((new_cls, -abs(rem_need - gsz), -gsz, g))
            if not cands:
                break
            cands.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
            best_g = cands[0][3]
            assigned[best_g] = bucket_name
            picked.append(best_g)
            cur_sz += grp_size[best_g]
            covered.update(grp_cls[best_g].keys())
            for c, cnt in grp_cls[best_g].items():
                train_rem_cls[c] -= cnt
        return picked

    test_grps = pick_bucket("test_live", target_test) if target_test > 0 else []
    val_grps = pick_bucket("val_live", target_val) if target_val > 0 else []
    train_grps = [g for g in sorted(by_grp) if g not in assigned]
    return train_grps, val_grps, test_grps, by_grp


def find_weights(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def eval_model_on_split(tag: str, model_path: Path, data_yaml: Path | None, img_dir: Path, lbl_dir: Path, dev):
    model = YOLO(str(model_path))
    names = model.names
    map50 = map5095 = prec = rec = None
    if data_yaml is not None and data_yaml.is_file():
        try:
            m = model.val(
                data=str(data_yaml),
                split="test",
                imgsz=640,
                device=dev,
                workers=0,
                verbose=False,
                project=str((NB_ROOT / "runs" / "eval_v5").resolve()),
                name=tag.replace(" ", "_").replace(":", "_"),
                exist_ok=True,
            )
            map50 = float(m.box.map50)
            map5095 = float(m.box.map)
            prec = float(m.box.mp)
            rec = float(m.box.mr)
        except Exception as exc:
            print(f"  [WARN val()] {tag}: {exc}")

    ok_80 = total_sz = ok_special = total_special = misclass = fn = bg_fp = 0
    issues = []
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in VALID_EXTS) if img_dir.exists() else []
    for p in imgs:
        tp = lbl_dir / f"{p.stem}.txt"
        txt = tp.read_text(encoding="utf-8-sig", errors="replace").strip() if tp.exists() else ""
        gt = [str(names[int(ln.split()[0])]) for ln in txt.splitlines() if ln.strip()] if txt else ["BG"]
        res = model.predict(source=str(p), conf=0.10, imgsz=640, device=dev, verbose=False)[0]
        preds = []
        if res.boxes is not None:
            preds = sorted(
                [(str(names[int(b.cls[0].item())]), float(b.conf[0].item())) for b in res.boxes],
                key=lambda x: -x[1],
            )
        if gt == ["BG"]:
            if any(c >= 0.25 for _, c in preds):
                bg_fp += 1
                issues.append(f"[BG_FP] {p.name} | Pred={[(l, round(c, 3)) for l, c in preds]}")
            continue

        if gt[0] in SIZE_CLASSES:
            total_sz += 1
            if preds and preds[0][0] == gt[0] and preds[0][1] >= 0.80:
                ok_80 += 1
        elif gt[0] in {"TUTUP", "HIJAU"}:
            total_special += 1
            if preds and preds[0][0] == gt[0]:
                ok_special += 1

        if not preds:
            fn += 1
            issues.append(f"[FN] {p.name} | GT={gt[0]}")
        elif preds[0][0] != gt[0]:
            misclass += 1
            p_str = ", ".join(f"{l}:{c:.3f}" for l, c in preds[:4])
            issues.append(f"[MISCLASS] {p.name} | GT={gt[0]} | Pred=[{p_str}]")
        elif gt[0] in SIZE_CLASSES and preds[0][1] < 0.80:
            p_str = ", ".join(f"{l}:{c:.3f}" for l, c in preds[:4])
            issues.append(f"[LOW_CONF] {p.name} | GT={gt[0]} | Pred=[{p_str}]")

    print(f"\n--- {tag} ({len(imgs)} foto) ---")
    if map50 is not None:
        print(f"  mAP50={map50:.4f} | mAP50-95={map5095:.4f} | P={prec:.4f} | R={rec:.4f}")
    print(
        f"  Misclass={misclass} | FN={fn} | BG_FP={bg_fp} | "
        f"Accept>=0.80={ok_80}/{total_sz} | TUTUP/HIJAU={ok_special}/{total_special}"
    )
    for ln in issues[:20]:
        print("  ", ln)
    if len(issues) > 20:
        print(f"   ... ({len(issues) - 20} baris lain)")


def main():
    if not SPLIT_V3.exists():
        raise SystemExit(f"split_v3 tidak ditemukan: {SPLIT_V3}")
    if not (DRAFT_DIR / "images").exists():
        raise SystemExit(f"dataset_v5_draft tidak ditemukan: {DRAFT_DIR}")

    v3_cfg = yaml.safe_load((SPLIT_V3 / "data.yaml").read_text(encoding="utf-8-sig"))
    raw_names = v3_cfg["names"]
    names_map = (
        {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, dict)
        else {i: str(v) for i, v in enumerate(raw_names)}
    )

    state_path = DRAFT_DIR / "review_state.json"
    state_map = {}
    if state_path.exists():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                state_map = loaded
        except Exception:
            state_map = {}

    gmap = load_group_map(DRAFT_DIR / "manifest.csv", state_map)

    draft_imgs = sorted(
        (p for p in (DRAFT_DIR / "images").iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS),
        key=lambda p: (extract_sid(p.stem) if extract_sid(p.stem) >= 0 else 999999, p.name),
    )

    active_items = []
    skipped_cnt = 0
    verified_cnt = 0
    multi_cnt = 0

    for p in draft_imgs:
        st = state_map.get(p.name, {})
        if isinstance(st, dict) and st.get("skipped", False):
            skipped_cnt += 1
            continue
        if isinstance(st, dict) and st.get("verified", False):
            verified_cnt += 1
        lp = DRAFT_DIR / "labels" / f"{p.stem}.txt"
        cls_name, nlines = read_gt_class(lp, names_map)
        if nlines > 1:
            multi_cnt += 1
        active_items.append({
            "img": p,
            "lbl": lp,
            "cls": cls_name,
            "group": gmap.get(p.name, "NEW"),
        })

    if not active_items:
        raise SystemExit("Tidak ada foto aktif di dataset_v5_draft (semua ter-skip?).")

    print("=== 1. RINGKASAN DATASET LIVE 800x600 ===")
    print(f"Total foto draft : {len(draft_imgs)} | Aktif: {len(active_items)} | Skip: {skipped_cnt} | Verified: {verified_cnt} | Multi-box: {multi_cnt}")
    if verified_cnt < len(active_items):
        print(f"CATATAN: {len(active_items) - verified_cnt} foto aktif belum ditandai OK di labeler; memakai label saat ini di labels/.")
    print("Sebaran kelas    :", dict(sorted(Counter(x["cls"] for x in active_items).items())))

    train_grps, val_grps, test_grps, by_grp = split_live_groups(active_items)

    # Bangun ulang folder split_v5 dengan aman (hanya split_v5 yang disentuh)
    if SPLIT_V5.exists():
        shutil.rmtree(SPLIT_V5)
    for sub in ("live_all", "val_live", "test_live"):
        (SPLIT_V5 / sub / "images").mkdir(parents=True, exist_ok=True)
        (SPLIT_V5 / sub / "labels").mkdir(parents=True, exist_ok=True)

    train_live_paths = []
    val_live_paths = []
    test_live_paths = []
    bucket_cls = {"train_live": Counter(), "val_live": Counter(), "test_live": Counter()}

    def copy_pair(it: dict, sub: str) -> str:
        dst_img = SPLIT_V5 / sub / "images" / it["img"].name
        dst_lbl = SPLIT_V5 / sub / "labels" / f"{it['img'].stem}.txt"
        shutil.copy2(it["img"], dst_img)
        if it["lbl"].exists():
            shutil.copy2(it["lbl"], dst_lbl)
        else:
            dst_lbl.write_text("", encoding="utf-8")
        return str(dst_img.resolve())

    for g in train_grps:
        for it in by_grp[g]:
            train_live_paths.append(copy_pair(it, "live_all"))
            bucket_cls["train_live"][it["cls"]] += 1

    for g in val_grps:
        for it in by_grp[g]:
            val_live_paths.append(copy_pair(it, "val_live"))
            bucket_cls["val_live"][it["cls"]] += 1

    for g in test_grps:
        for it in by_grp[g]:
            test_live_paths.append(copy_pair(it, "test_live"))
            bucket_cls["test_live"][it["cls"]] += 1

    print("\n=== 2. PEMBAGIAN GRUP ANTI-LEAKAGE (split_v5) ===")
    print(f"  train_live ({len(train_live_paths):>2}): grup={train_grps} | cls={dict(sorted(bucket_cls['train_live'].items()))}")
    print(f"  val_live   ({len(val_live_paths):>2}): grup={val_grps} | cls={dict(sorted(bucket_cls['val_live'].items()))}")
    print(f"  test_live  ({len(test_live_paths):>2}): grup={test_grps} | cls={dict(sorted(bucket_cls['test_live'].items()))}")

    # Susun train.txt: Open (1x) + Baki 800x348 (3x) + Live 800x600 (4x)
    train_lines = []
    open_cnt = baki_cnt = 0
    for img_p in sorted((SPLIT_V3 / "train" / "images").iterdir()):
        if img_p.suffix.lower() not in VALID_EXTS:
            continue
        im = cv2.imread(str(img_p))
        abs_p = str(img_p.resolve())
        if im is not None and (im.shape[1], im.shape[0]) == (800, 348):
            baki_cnt += 1
            train_lines.extend([abs_p] * 3)
        else:
            open_cnt += 1
            train_lines.append(abs_p)

    for abs_p in train_live_paths:
        train_lines.extend([abs_p] * 4)

    train_txt = SPLIT_V5 / "train.txt"
    train_txt.write_text("\n".join(train_lines) + "\n", encoding="utf-8")

    v3_val_paths = [
        str(p.resolve())
        for p in sorted((SPLIT_V3 / "val" / "images").iterdir())
        if p.suffix.lower() in VALID_EXTS
    ]
    v3_test_paths = [
        str(p.resolve())
        for p in sorted((SPLIT_V3 / "test" / "images").iterdir())
        if p.suffix.lower() in VALID_EXTS
    ]

    val_txt = SPLIT_V5 / "val.txt"
    val_txt.write_text("\n".join(v3_val_paths + val_live_paths) + "\n", encoding="utf-8")

    test_baki_txt = SPLIT_V5 / "test_baki.txt"
    test_baki_txt.write_text("\n".join(v3_test_paths) + "\n", encoding="utf-8")

    test_live_txt = SPLIT_V5 / "test_live.txt"
    if test_live_paths:
        test_live_txt.write_text("\n".join(test_live_paths) + "\n", encoding="utf-8")

    v5_yaml = SPLIT_V5 / "data.yaml"
    v5_yaml.write_text(
        yaml.dump(
            {
                "path": str(SPLIT_V5.resolve()),
                "train": str(train_txt.resolve()),
                "val": str(val_txt.resolve()),
                "test": str(test_baki_txt.resolve()),
                "nc": v3_cfg["nc"],
                "names": v3_cfg["names"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    test_baki_yaml = SPLIT_V5 / "data_test_baki.yaml"
    test_baki_yaml.write_text(
        yaml.dump(
            {
                "path": str(SPLIT_V3.resolve()),
                "train": str(train_txt.resolve()),
                "val": str(test_baki_txt.resolve()),
                "test": str(test_baki_txt.resolve()),
                "nc": v3_cfg["nc"],
                "names": v3_cfg["names"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    test_live_yaml = SPLIT_V5 / "data_test_live.yaml"
    if test_live_paths:
        test_live_yaml.write_text(
            yaml.dump(
                {
                    "path": str(SPLIT_V5.resolve()),
                    "train": str(train_txt.resolve()),
                    "val": str(test_live_txt.resolve()),
                    "test": str(test_live_txt.resolve()),
                    "nc": v3_cfg["nc"],
                    "names": v3_cfg["names"],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    (SPLIT_V5 / "split_meta.json").write_text(
        json.dumps(
            {
                "train_groups": train_grps,
                "val_groups": val_grps,
                "test_groups": test_grps,
                "counts": {
                    "open_1x": open_cnt,
                    "baki_3x": baki_cnt,
                    "live_train_4x": len(train_live_paths),
                    "total_train_entries": len(train_lines),
                    "val_baki": len(v3_val_paths),
                    "val_live": len(val_live_paths),
                    "test_baki": len(v3_test_paths),
                    "test_live": len(test_live_paths),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\ntrain.txt siap : {open_cnt} Open (1x) + {baki_cnt} Baki (3x) + "
        f"{len(train_live_paths)} Live (4x) = {len(train_lines)} entri"
    )
    print(f"val.txt siap   : {len(v3_val_paths)} Baki + {len(val_live_paths)} Live = {len(v3_val_paths) + len(val_live_paths)} foto")

    best_v4_path = find_weights([
        NB_ROOT / "runs" / "detect" / "runs" / "rvm_yolov8n_v4" / "weights" / "best.pt",
        NB_ROOT / "runs" / "rvm_yolov8n_v4" / "weights" / "best.pt",
    ])
    base_w = best_v4_path or find_weights([
        NB_ROOT / "runs" / "rvm_yolov8n_v3" / "weights" / "best.pt",
        NB_ROOT / "runs" / "detect" / "runs" / "rvm_yolov8n_v3" / "weights" / "best.pt",
    ])
    if base_w is None:
        raise SystemExit("Bobot dasar v4/v3 tidak ditemukan di runs/.")

    dev = 0 if torch.cuda.is_available() else "cpu"
    print(f"\n=== 3. TRAINING YOLOv8n v5 (base={base_w.relative_to(NB_ROOT)}, device={dev}) ===")
    model = YOLO(str(base_w))
    results = model.train(
        data=str(v5_yaml),
        epochs=60,
        patience=20,
        imgsz=640,
        batch=16,
        device=dev,
        workers=0,
        cache=True,
        optimizer="AdamW",
        lr0=0.0005,
        lrf=0.05,
        seed=42,
        project=str((NB_ROOT / "runs").resolve()),
        name="rvm_yolov8n_v5",
        exist_ok=True,
        flipud=0.0,
        fliplr=0.5,
        degrees=3.0,
        translate=0.08,
        scale=0.10,
        hsv_h=0.01,
        hsv_s=0.35,
        hsv_v=0.45,
        erasing=0.08,
        mosaic=0.20,
        close_mosaic=20,
    )

    save_dir = Path(
        getattr(results, "save_dir", None)
        or getattr(getattr(model, "trainer", None), "save_dir", NB_ROOT / "runs" / "rvm_yolov8n_v5")
    )
    best_v5_path = save_dir / "weights" / "best.pt"
    if not best_v5_path.is_file():
        hits = sorted((NB_ROOT / "runs").rglob("rvm_yolov8n_v5/weights/best.pt"), key=lambda p: p.stat().st_mtime)
        if not hits:
            raise SystemExit(f"best.pt v5 tidak ditemukan di {save_dir}")
        best_v5_path = hits[-1]

    print(f"\n=== 4. PERBANDINGAN v4 vs v5 (best_v5={best_v5_path}) ===")
    if best_v4_path is not None:
        eval_model_on_split("v4_test_baki", best_v4_path, test_baki_yaml, SPLIT_V3 / "test" / "images", SPLIT_V3 / "test" / "labels", dev)
    eval_model_on_split("v5_test_baki", best_v5_path, test_baki_yaml, SPLIT_V3 / "test" / "images", SPLIT_V3 / "test" / "labels", dev)

    if test_live_paths:
        if best_v4_path is not None:
            eval_model_on_split("v4_test_live", best_v4_path, test_live_yaml, SPLIT_V5 / "test_live" / "images", SPLIT_V5 / "test_live" / "labels", dev)
        eval_model_on_split("v5_test_live", best_v5_path, test_live_yaml, SPLIT_V5 / "test_live" / "images", SPLIT_V5 / "test_live" / "labels", dev)

    print("\n=== SELESAI ===")
    print(f"File model v5 : {best_v5_path}")
    print("Belum disalin ke C:\\Project\\utsaipbl\\best.pt (tunggu cek hasil v4 vs v5 dulu).")


if __name__ == "__main__":
    main()