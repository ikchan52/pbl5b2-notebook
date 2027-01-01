import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from ultralytics import YOLO

NB_ROOT = Path(r"C:\Project\pbl5b2-notebook")
APP_ROOT = Path(r"C:\Project\utsaipbl")
SPLIT_V3 = NB_ROOT / "datasets" / "split_v3"
SPLIT_V5 = NB_ROOT / "datasets" / "split_v5"
OUT_DIR = NB_ROOT / "runs" / "cap_clf_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
OPEN_CLASSES = {"S", "M", "L", "XL"}
CAP_CLASSES = {"TUTUP"}

FRAC_EVAL = 0.33
PAD_EVAL = 0.05
STRIP_W = 256
STRIP_H = 128
EPOCHS = 25
BATCH_SIZE = 32
SEED = 42

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def letterbox_rect(bgr, tw=STRIP_W, th=STRIP_H, pad_color=(20, 20, 20)):
    h, w = bgr.shape[:2]
    if h == 0 or w == 0:
        return np.full((th, tw, 3), pad_color, dtype=np.uint8)
    scale = min(tw / float(w), th / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)
    out = np.full((th, tw, 3), pad_color, dtype=np.uint8)
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = resized
    return out


def make_end_pair(bgr, xyxy, frac=FRAC_EVAL, pad=PAD_EVAL, swap=False, hflip_each=False, vflip=False):
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px, py = bw * pad, bh * pad
    cx1 = max(0, int(round(x1 - px)))
    cy1 = max(0, int(round(y1 - py)))
    cx2 = min(w, int(round(x2 + px)))
    cy2 = min(h, int(round(y2 + py)))
    if cx2 <= cx1 or cy2 <= cy1:
        return np.full((STRIP_H * 2, STRIP_W, 3), 20, dtype=np.uint8)
    crop = bgr[cy1:cy2, cx1:cx2]
    if crop.shape[0] > crop.shape[1]:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    ch, cw = crop.shape[:2]
    sw = max(2, min(cw, int(round(cw * frac))))
    left = crop[:, :sw]
    right = crop[:, max(0, cw - sw):]
    if hflip_each:
        left = cv2.flip(left, 1)
        right = cv2.flip(right, 1)
    if swap:
        left, right = right, left
    pair = np.vstack([letterbox_rect(left), letterbox_rect(right)])
    if vflip:
        pair = cv2.flip(pair, 0)
    return pair


def read_single_gt(img_p, lbl_d, names_map):
    lp = lbl_d / f"{img_p.stem}.txt"
    if not lp.is_file():
        return None
    raw = lp.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not raw:
        return None
    parts = raw.splitlines()[0].split()
    if len(parts) < 5:
        return None
    cid = int(parts[0])
    cname = names_map.get(cid, "")
    if cname in OPEN_CLASSES:
        y = 0
    elif cname in CAP_CLASSES:
        y = 1
    else:
        return None
    cx, cy, bw, bh = map(float, parts[1:5])
    return y, cname, (cx, cy, bw, bh)


def collect_samples(img_d, lbl_d, names_map, domain, exclude_names=None):
    out = []
    skipped = 0
    if not img_d.is_dir():
        return out, skipped
    ex = exclude_names or set()
    for p in sorted(img_d.iterdir()):
        if p.suffix.lower() not in VALID_EXTS:
            continue
        if p.name in ex:
            skipped += 1
            continue
        info = read_single_gt(p, lbl_d, names_map)
        if info is None:
            continue
        y, cname, norm_box = info
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        cx, cy, bw, bh = norm_box
        xyxy = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        out.append({
            "path": p,
            "im": im,
            "xyxy": xyxy,
            "y": y,
            "cls": cname,
            "domain": domain,
            "wh": (w, h),
        })
    return out, skipped


class EndPairDataset(Dataset):
    def __init__(self, samples, is_train=False):
        self.samples = samples
        self.is_train = is_train
        if is_train:
            self.tf = transforms.Compose([
                transforms.ColorJitter(brightness=0.35, contrast=0.30, saturation=0.25, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        if self.is_train:
            frac = random.uniform(0.28, 0.38)
            pad = random.uniform(0.02, 0.08)
            swap = random.random() < 0.5
            hflip = random.random() < 0.5
            vflip = random.random() < 0.3
            pair = make_end_pair(s["im"], s["xyxy"], frac=frac, pad=pad, swap=swap, hflip_each=hflip, vflip=vflip)
        else:
            pair = make_end_pair(s["im"], s["xyxy"], frac=FRAC_EVAL, pad=PAD_EVAL)
        pil = Image.fromarray(cv2.cvtColor(pair, cv2.COLOR_BGR2RGB))
        return self.tf(pil), torch.tensor([float(s["y"])], dtype=torch.float32)


def predict_cap_prob_tta(model, eval_tf, im, xyxy, dev):
    p_a = make_end_pair(im, xyxy, frac=FRAC_EVAL, pad=PAD_EVAL, swap=False, hflip_each=False)
    p_b = make_end_pair(im, xyxy, frac=FRAC_EVAL, pad=PAD_EVAL, swap=True, hflip_each=True)
    xa = eval_tf(Image.fromarray(cv2.cvtColor(p_a, cv2.COLOR_BGR2RGB)))
    xb = eval_tf(Image.fromarray(cv2.cvtColor(p_b, cv2.COLOR_BGR2RGB)))
    batch = torch.stack([xa, xb], dim=0).to(dev)
    with torch.no_grad():
        probs = torch.sigmoid(model(batch)).squeeze(1).cpu().numpy()
    return float(probs.mean()), float(probs[0]), float(probs[1])


def eval_samples(tag, model, eval_tf, samples, dev, thr=0.50, verbose_all=False, highlight=()):
    open_ok = open_tot = cap_ok = cap_tot = 0
    misses = []
    hl = []
    for s in samples:
        pm, pa, pb = predict_cap_prob_tta(model, eval_tf, s["im"], s["xyxy"], dev)
        pred_cap = pm >= thr
        if s["y"] == 0:
            open_tot += 1
            if not pred_cap:
                open_ok += 1
            else:
                misses.append(f"  [FP_CAP] {s['path'].name} ({s['cls']}) -> P(cap)={pm:.3f} (a={pa:.3f}, b={pb:.3f})")
        else:
            cap_tot += 1
            if pred_cap:
                cap_ok += 1
            else:
                misses.append(f"  [FN_CAP] {s['path'].name} ({s['cls']}) -> P(cap)={pm:.3f} (a={pa:.3f}, b={pb:.3f})")
        if any(k in s["path"].name for k in highlight):
            hl.append(f"  [CASE] {s['path'].name} (GT={s['cls']}) -> P(cap)={pm:.3f} (a={pa:.3f}, b={pb:.3f})")
        if verbose_all:
            gt_s = "CAP" if s["y"] == 1 else f"OPEN({s['cls']})"
            mark = "OK" if (pred_cap == (s["y"] == 1)) else "MISS"
            print(f"  [{mark}] {s['path'].name:<38} GT={gt_s:<8} P(cap)={pm:.3f} (a={pa:.3f}, b={pb:.3f})")
    print(f"\n--- {tag} ({len(samples)} foto, thr={thr}) --- OPEN={open_ok}/{open_tot} | CAP={cap_ok}/{cap_tot}")
    for ln in misses:
        print(ln)
    for ln in hl:
        print(ln)


def main():
    seed_all(SEED)
    cfg = yaml.safe_load((SPLIT_V3 / "data.yaml").read_text(encoding="utf-8-sig"))
    raw_names = cfg["names"]
    names_map = {int(k): str(v) for k, v in raw_names.items()} if isinstance(raw_names, dict) else {i: str(v) for i, v in enumerate(raw_names)}

    va_baki, _ = collect_samples(SPLIT_V3 / "val" / "images", SPLIT_V3 / "val" / "labels", names_map, "baki_val")
    te_baki, _ = collect_samples(SPLIT_V3 / "test" / "images", SPLIT_V3 / "test" / "labels", names_map, "baki_test")
    va_live, _ = collect_samples(SPLIT_V5 / "val_live" / "images", SPLIT_V5 / "val_live" / "labels", names_map, "live_val")
    te_live, _ = collect_samples(SPLIT_V5 / "test_live" / "images", SPLIT_V5 / "test_live" / "labels", names_map, "live_test")

    val_test_live_names = {s["path"].name for s in va_live + te_live}
    val_test_baki_names = {s["path"].name for s in va_baki + te_baki}

    live_src = SPLIT_V5 / "train_live" if (SPLIT_V5 / "train_live" / "images").is_dir() else SPLIT_V5 / "live_all"
    tr_live, leaked_live = collect_samples(live_src / "images", live_src / "labels", names_map, "live", exclude_names=val_test_live_names)
    tr_v3, leaked_v3 = collect_samples(SPLIT_V3 / "train" / "images", SPLIT_V3 / "train" / "labels", names_map, "v3", exclude_names=val_test_baki_names)

    print("=== AUDIT ANTI-LEAKAGE ===")
    print(f"Sumber live train : {live_src}")
    print(f"Overlap dibuang   : live={leaked_live} file | v3={leaked_v3} file")
    print(f"Raw bersih        : v3_train={len(tr_v3)}, live_train={len(tr_live)}, val_baki={len(va_baki)}, val_live={len(va_live)}, test_baki={len(te_baki)}, test_live={len(te_live)}")

    live_names = {s["path"].name for s in tr_live}
    assert not (live_names & val_test_live_names), "LEAKAGE live terdeteksi!"
    assert not ({s["path"].name for s in tr_v3} & val_test_baki_names), "LEAKAGE baki terdeteksi!"

    live_open_n = sum(1 for s in tr_live if s["y"] == 0)
    live_cap_n = sum(1 for s in tr_live if s["y"] == 1)
    print(f"Live train kelas  : OPEN={live_open_n}, CAP={live_cap_n}")

    weighted_train = []
    for s in tr_v3:
        rep = 2 if s["wh"] == (800, 348) else 1
        weighted_train.extend([s] * rep)
    for s in tr_live:
        rep = 6 if s["y"] == 1 else 3
        weighted_train.extend([s] * rep)

    n_open = sum(1 for s in weighted_train if s["y"] == 0)
    n_cap = sum(1 for s in weighted_train if s["y"] == 1)
    print(f"Train weighted    : total={len(weighted_train)} (OPEN={n_open}, CAP={n_cap})")

    val_all = va_baki + va_live
    train_loader = DataLoader(EndPairDataset(weighted_train, is_train=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(EndPairDataset(val_all, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training MobileNetV3-Small End-Pair v2 (anti-leakage) di device={dev} ...")
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
    model = model.to(dev)

    pos_w = min(2.0, max(0.8, n_open / max(1.0, float(n_cap))))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_score = -1.0
    best_loss = 999.0
    best_path = OUT_DIR / "best_cap_clf.pt"

    for ep in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item())
        sched.step()
        tr_loss /= max(1, len(train_loader))

        model.eval()
        vl_loss = 0.0
        open_ok = open_tot = cap_ok = cap_tot = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(dev), y.to(dev)
                logits = model(x)
                vl_loss += float(criterion(logits, y).item())
                preds = (torch.sigmoid(logits) >= 0.50).float()
                for pi, yi in zip(preds.view(-1), y.view(-1)):
                    if yi.item() == 0.0:
                        open_tot += 1
                        if pi.item() == 0.0: open_ok += 1
                    else:
                        cap_tot += 1
                        if pi.item() == 1.0: cap_ok += 1
        vl_loss /= max(1, len(val_loader))
        bal_acc = 0.5 * ((open_ok / max(1, open_tot)) + (cap_ok / max(1, cap_tot)))

        if (bal_acc > best_score + 1e-6) or (abs(bal_acc - best_score) <= 1e-6 and vl_loss < best_loss):
            best_score = bal_acc
            best_loss = vl_loss
            torch.save({
                "arch": "mobilenet_v3_small",
                "state_dict": model.state_dict(),
                "frac": FRAC_EVAL,
                "pad": PAD_EVAL,
                "strip_w": STRIP_W,
                "strip_h": STRIP_H,
                "mean": MEAN,
                "std": STD,
                "val_bal_acc": best_score,
                "val_loss": best_loss,
                "epoch": ep,
                "anti_leakage": True,
            }, best_path)

        if ep in (1, 5, 10, 15, 20, 25):
            print(f"  ep {ep:>2}/{EPOCHS} | tr_loss={tr_loss:.4f} | val_loss={vl_loss:.4f} | val_open={open_ok}/{open_tot} | val_cap={cap_ok}/{cap_tot} | bal_acc={bal_acc:.4f}")

    ckpt = torch.load(best_path, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"\nBest v2 ckpt: epoch={ckpt['epoch']} | val_bal_acc={ckpt['val_bal_acc']:.4f} | val_loss={ckpt['val_loss']:.4f}")

    deploy_dst = APP_ROOT / "best_cap_clf.pt"
    shutil.copy2(best_path, deploy_dst)
    print(f"Disalin ke  : {deploy_dst}")

    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    eval_samples("test_baki (UNSEEN)", model, eval_tf, te_baki, dev, highlight=("a66f6520", "93c1ac37"))
    eval_samples("test_live (UNSEEN)", model, eval_tf, te_live, dev, verbose_all=True)

    print("\n--- SCAN LIVE UNSEEN #156-#167 (pakai bbox YOLO v5 aktif) ---")
    yolo = YOLO(str(APP_ROOT / "best.pt"))
    snap = APP_ROOT / "logs" / "snapshots"
    for sid in range(156, 168):
        p = snap / f"scan_{sid}_raw.jpg"
        if not p.is_file():
            continue
        im = cv2.imread(str(p))
        res = yolo.predict(source=im, conf=0.10, imgsz=640, device=0 if torch.cuda.is_available() else "cpu", verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            print(f"  #{sid}: no box")
            continue
        b = max(res.boxes, key=lambda x: float((x.xyxy[0][2]-x.xyxy[0][0])*(x.xyxy[0][3]-x.xyxy[0][1])))
        xyxy = tuple(float(v) for v in b.xyxy[0].tolist())
        pm, pa, pb = predict_cap_prob_tta(model, eval_tf, im, xyxy, dev)
        top_lbl = yolo.names[int(b.cls[0].item())]
        top_cf = float(b.conf[0].item())
        print(f"  #{sid:>3} | YOLO={top_lbl}:{top_cf:.2f} | cap_clf_v2 P(cap)={pm:.3f} (a={pa:.3f}, b={pb:.3f})")


if __name__ == "__main__":
    main()