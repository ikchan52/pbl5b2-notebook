from pathlib import Path
import cv2
import yaml
from ultralytics import YOLO

if __name__ == "__main__":
    root = Path(".")
    split_v3 = root / "datasets" / "split_v3"
    split_v4 = root / "datasets" / "split_v4"
    split_v4.mkdir(parents=True, exist_ok=True)

    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}

    # 1. Buat train.txt dengan oversampling 3x khusus domain Baki (800x348)
    train_lines = []
    baki_count = open_count = 0
    for img_p in sorted((split_v3 / "train" / "images").iterdir()):
        if img_p.suffix.lower() not in valid_exts:
            continue
        im = cv2.imread(str(img_p))
        is_baki = im is not None and (im.shape[1], im.shape[0]) == (800, 348)
        abs_p = str(img_p.resolve())
        if is_baki:
            baki_count += 1
            train_lines.extend([abs_p] * 3)
        else:
            open_count += 1
            train_lines.append(abs_p)

    train_txt = split_v4 / "train.txt"
    train_txt.write_text("\n".join(train_lines), encoding="utf-8")
    print(f"Split v4 train.txt siap: {open_count} Open (1x) + {baki_count} Baki (3x) = {len(train_lines)} entries")

    # 2. Buat data.yaml (val & test tetap 100% sama dengan split_v3 agar adil)
    v3_cfg = yaml.safe_load((split_v3 / "data.yaml").read_text(encoding="utf-8"))
    v4_cfg = {
        "path": str(split_v3.resolve()),
        "train": str(train_txt.resolve()),
        "val": "val/images",
        "test": "test/images",
        "nc": v3_cfg["nc"],
        "names": v3_cfg["names"],
    }
    v4_yaml = split_v4 / "data.yaml"
    v4_yaml.write_text(yaml.dump(v4_cfg, sort_keys=False), encoding="utf-8")

    # 3. Fine-tune dari best.pt v3 -> simpan terpisah ke runs/rvm_yolov8n_v4
    base_w = root / "runs" / "rvm_yolov8n_v3" / "weights" / "best.pt"
    model = YOLO(str(base_w))
    model.train(
        data=str(v4_yaml),
        epochs=60,
        patience=20,
        imgsz=640,
        batch=16,
        device=0,
        workers=0,
        cache=True,
        lr0=0.001,
        lrf=0.05,
        project=str(root / "runs"),
        name="rvm_yolov8n_v4",
        exist_ok=True,
        flipud=0.0,
        fliplr=0.5,
        degrees=3.0,
        translate=0.08,
        scale=0.08,
        hsv_h=0.01,
        hsv_v=0.4,
        erasing=0.1,
        mosaic=0.25,
        close_mosaic=20,
    )

    # 4. Evaluasi cepat v4 di test split yang sama
    best_v4 = YOLO(str(root / "runs" / "rvm_yolov8n_v4" / "weights" / "best.pt"))
    metrics = best_v4.val(data=str(v4_yaml), split="test", imgsz=640, device=0, project=str(root / "runs"), name="val_v4", exist_ok=True)
    print("\n=== METRIK TEST v4 ===")
    print(f"mAP50     : {metrics.box.map50:.4f}")
    print(f"mAP50-95  : {metrics.box.map:.4f}")
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")

    # 5. Audit detail v4 (bandingkan langsung dengan v3)
    img_dir = split_v3 / "test" / "images"
    lbl_dir = split_v3 / "test" / "labels"
    ok_80 = total_sz = misclass = fn = bg_fp = 0
    print("\n=== DETAIL PREDIKSI TEST v4 (conf >= 0.10) ===")
    for img_p in sorted(img_dir.iterdir()):
        if img_p.suffix.lower() not in valid_exts:
            continue
        txt = (lbl_dir / f"{img_p.stem}.txt").read_text(encoding="utf-8").strip()
        gt = [best_v4.names[int(l.split()[0])] for l in txt.splitlines()] if txt else ["BG"]
        res = best_v4.predict(source=str(img_p), conf=0.10, imgsz=640, device=0, verbose=False)[0]
        preds = sorted([(best_v4.names[int(b.cls.item())], float(b.conf.item())) for b in res.boxes], key=lambda x: -x[1])
        if gt == ["BG"]:
            if any(c >= 0.25 for _, c in preds):
                bg_fp += 1
                print(f"[BG_FP] {img_p.name} | Pred={preds}")
            continue
        if gt[0] in {"S", "M", "L", "XL"}:
            total_sz += 1
            if preds and preds[0][0] == gt[0] and preds[0][1] >= 0.80:
                ok_80 += 1
        if not preds:
            fn += 1
            print(f"[FN] {img_p.name} | GT={gt}")
        elif preds[0][0] != gt[0]:
            misclass += 1
            p_str = ", ".join(f"{l}:{c:.3f}" for l, c in preds)
            print(f"[MISCLASS] {img_p.name} | GT={gt} | Pred=[{p_str}]")
        elif sum(1 for _, c in preds if c >= 0.25) > 1 or (gt[0] in {"S","M","L","XL"} and preds[0][1] < 0.80):
            p_str = ", ".join(f"{l}:{c:.3f}" for l, c in preds)
            print(f"[CHECK] {img_p.name} | GT={gt} | Pred=[{p_str}]")

    print(f"\nRINGKASAN v4: Misclass={misclass}, FN={fn}, BG_FP={bg_fp}, Lolos Accept (>=0.80)={ok_80}/{total_sz}")