from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":
    best_v4_path = Path(r"runs\detect\runs\rvm_yolov8n_v4\weights\best.pt")
    v4_yaml = Path(r"datasets\split_v4\data.yaml")
    split_v3 = Path(r"datasets\split_v3")
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}

    best_v4 = YOLO(str(best_v4_path))
    metrics = best_v4.val(
        data=str(v4_yaml),
        split="test",
        imgsz=640,
        device=0,
        workers=0,
        project="runs",
        name="val_v4",
        exist_ok=True,
    )
    print("\n=== METRIK TEST v4 ===")
    print(f"mAP50     : {metrics.box.map50:.4f}")
    print(f"mAP50-95  : {metrics.box.map:.4f}")
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")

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