import csv
import json
import mimetypes
import re
import threading
import webbrowser
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2

NB_ROOT = Path(r"C:\Project\pbl5b2-notebook")
DRAFT_DIR = NB_ROOT / "datasets" / "dataset_v5_draft"
IMG_DIR = DRAFT_DIR / "images"
LBL_DIR = DRAFT_DIR / "labels"
MANIFEST_PATH = DRAFT_DIR / "manifest.csv"
CLASSES_PATH = DRAFT_DIR / "classes.txt"
STATE_PATH = DRAFT_DIR / "review_state.json"

DEFAULT_CLASSES = ["HIJAU", "L", "M", "S", "TUTUP", "XL"]
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
PORT = 8765

state_lock = threading.Lock()
dim_cache = {}


def load_classes():
    if CLASSES_PATH.exists():
        lines = [
            ln.strip()
            for ln in CLASSES_PATH.read_text(encoding="utf-8-sig").splitlines()
            if ln.strip()
        ]
        if lines:
            return lines
    return list(DEFAULT_CLASSES)


CLASSES = load_classes()


def load_state():
    if not STATE_PATH.exists():
        return {}
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_state_atomic(data):
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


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


def load_manifest_and_groups():
    meta = {}
    if not MANIFEST_PATH.exists():
        return meta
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
                meta[fn] = {
                    "scan_id": int(r["scan_id"]) if str(r.get("scan_id", "")).isdigit() else -1,
                    "time": str(r.get("time", "")),
                    "luma": str(r.get("luma", "")),
                    "glare_pct": str(r.get("glare_pct", "")),
                    "v4_decision": str(r.get("v4_decision", "")),
                    "v4_reason": str(r.get("v4_reason", "")),
                    "v4_size": str(r.get("v4_size", "")),
                    "v4_note": str(r.get("v4_note", "")),
                    "group": gname,
                }
    return meta


def get_dims(img_path):
    key = str(img_path)
    if key in dim_cache:
        return dim_cache[key]
    im = cv2.imread(key)
    if im is None:
        return 800, 600
    h, w = im.shape[:2]
    dim_cache[key] = (w, h)
    return w, h


def read_yolo_box(lbl_path, img_w, img_h):
    if not lbl_path.exists():
        return None, False
    raw = lbl_path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not raw:
        return None, False
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    multi = len(lines) > 1
    parts = lines[0].split()
    if len(parts) < 5:
        return None, multi
    try:
        cid = int(parts[0])
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    except ValueError:
        return None, multi
    if cid < 0 or cid >= len(CLASSES):
        return None, multi
    x1 = max(0.0, min(float(img_w), (cx - bw / 2.0) * img_w))
    y1 = max(0.0, min(float(img_h), (cy - bh / 2.0) * img_h))
    x2 = max(0.0, min(float(img_w), (cx + bw / 2.0) * img_w))
    y2 = max(0.0, min(float(img_h), (cy + bh / 2.0) * img_h))
    if x2 <= x1 or y2 <= y1:
        return None, multi
    return {"cls": cid, "x1": round(x1, 2), "y1": round(y1, 2), "x2": round(x2, 2), "y2": round(y2, 2)}, multi


def write_yolo_box_atomic(lbl_path, box, img_w, img_h):
    LBL_DIR.mkdir(parents=True, exist_ok=True)
    if box is None:
        content = ""
    else:
        cid = int(box["cls"])
        if cid < 0 or cid >= len(CLASSES):
            raise ValueError(f"Invalid class id: {cid}")
        x1 = max(0.0, min(float(img_w), float(box["x1"])))
        y1 = max(0.0, min(float(img_h), float(box["y1"])))
        x2 = max(0.0, min(float(img_w), float(box["x2"])))
        y2 = max(0.0, min(float(img_h), float(box["y2"])))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        bw = (x2 - x1) / float(img_w)
        bh = (y2 - y1) / float(img_h)
        if bw <= 0.002 or bh <= 0.002:
            content = ""
        else:
            cx = ((x1 + x2) / 2.0) / float(img_w)
            cy = ((y1 + y2) / 2.0) / float(img_h)
            content = f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
    tmp = lbl_path.with_suffix(".txt.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(lbl_path)


def build_items_payload():
    meta_map = load_manifest_and_groups()
    st_map = load_state()
    files = sorted(
        (p for p in IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS),
        key=lambda p: (extract_sid(p.stem) if extract_sid(p.stem) >= 0 else 999999, p.name),
    )
    items = []
    for p in files:
        w, h = get_dims(p)
        lbl_p = LBL_DIR / f"{p.stem}.txt"
        box, multi = read_yolo_box(lbl_p, w, h)
        m = meta_map.get(p.name, {})
        st = st_map.get(p.name, {})
        items.append({
            "filename": p.name,
            "w": w,
            "h": h,
            "scan_id": m.get("scan_id", extract_sid(p.stem)),
            "group": st.get("group") or m.get("group") or "NEW",
            "time": m.get("time", ""),
            "luma": m.get("luma", ""),
            "glare_pct": m.get("glare_pct", ""),
            "v4_decision": m.get("v4_decision", ""),
            "v4_reason": m.get("v4_reason", ""),
            "v4_size": m.get("v4_size", ""),
            "v4_note": m.get("v4_note", ""),
            "box": box,
            "multi_warn": multi,
            "verified": bool(st.get("verified", False)),
            "skipped": bool(st.get("skipped", False)),
        })
    return {"classes": CLASSES, "draft_dir": str(DRAFT_DIR), "items": items}


HTML_PAGE = r"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>RVM v5 Quick Labeler</title>
<style>
  :root {
    --bg: #0b1220; --panel: #111a2e; --card: #18233c; --line: #263554;
    --ink: #e5edf8; --muted: #93a4c3; --ok: #22c55e; --warn: #f59e0b; --bad: #ef4444;
    --accent: #3b82f6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, Segoe UI, sans-serif;
    background: var(--bg); color: var(--ink); height: 100vh; display: flex; flex-direction: column;
  }
  header {
    padding: 8px 14px; background: var(--panel); border-bottom: 1px solid var(--line);
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; font-size: 12px;
  }
  .title { font-weight: 700; font-size: 14px; margin-right: 6px; }
  .pill {
    padding: 3px 8px; border-radius: 99px; background: var(--card); border: 1px solid var(--line);
    font-variant-numeric: tabular-nums;
  }
  .pill b { color: #fff; }
  .wrap { flex: 1; display: flex; min-height: 0; }
  aside {
    width: 300px; background: var(--panel); border-right: 1px solid var(--line);
    display: flex; flex-direction: column; min-height: 0;
  }
  .filters {
    padding: 10px; border-bottom: 1px solid var(--line); display: flex; flex-direction: column; gap: 8px;
  }
  .tabs { display: flex; flex-wrap: wrap; gap: 4px; }
  .tabs button {
    font-size: 11px; padding: 4px 8px; border-radius: 6px; border: 1px solid var(--line);
    background: var(--card); color: var(--muted); cursor: pointer;
  }
  .tabs button.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  select {
    background: var(--card); color: var(--ink); border: 1px solid var(--line);
    border-radius: 6px; padding: 5px 8px; font-size: 12px; width: 100%;
  }
  .list { flex: 1; overflow-y: auto; padding: 6px; display: flex; flex-direction: column; gap: 4px; }
  .item {
    padding: 6px 8px; border-radius: 7px; border: 1px solid transparent; cursor: pointer;
    display: flex; align-items: center; gap: 8px; font-size: 12px; background: rgba(255,255,255,0.02);
  }
  .item:hover { background: var(--card); }
  .item.active { border-color: var(--accent); background: #1c2c4d; }
  .item.skipped { opacity: 0.45; }
  .dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
  .imeta { min-width: 0; flex: 1; }
  .iname { font-family: Consolas, monospace; font-size: 11px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .isub { color: var(--muted); font-size: 10px; display: flex; gap: 6px; }
  .badge {
    font-size: 10px; padding: 1px 6px; border-radius: 99px; font-weight: 600;
    background: #334155; color: #fff; flex-shrink: 0;
  }
  .badge.ok { background: #15803d; }
  .badge.skip { background: #7f1d1d; }
  main { flex: 1; display: flex; flex-direction: column; min-width: 0; padding: 10px 14px; gap: 10px; overflow: auto; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: var(--panel); padding: 8px 12px; border-radius: 10px; border: 1px solid var(--line);
    font-size: 12px;
  }
  .topbar .fn { font-family: Consolas, monospace; font-weight: 600; }
  .note { color: var(--muted); font-size: 11px; width: 100%; margin-top: 2px; }
  .canvas-wrap {
    flex: 1; min-height: 260px; display: flex; align-items: center; justify-content: center;
    background: #060b14; border: 1px solid var(--line); border-radius: 10px; padding: 8px; overflow: hidden;
  }
  canvas {
    max-width: 100%; max-height: 62vh; width: auto; height: auto; display: block;
    cursor: crosshair; user-select: none; -webkit-user-select: none;
  }
  .controls {
    background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .btn-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  button.btn {
    padding: 7px 12px; border-radius: 7px; border: 1px solid var(--line);
    background: var(--card); color: var(--ink); cursor: pointer; font-size: 12px; font-weight: 600;
  }
  button.btn:hover { filter: brightness(1.15); }
  button.cls-btn { border-width: 2px; }
  button.cls-btn.sel { color: #050a12; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.ok-btn { background: #15803d; border-color: #16a34a; color: #fff; }
  button.danger { background: #7f1d1d; border-color: #b91c1c; color: #fff; }
  button.warn-btn { background: #78350f; border-color: #b45309; color: #fef3c7; }
  .help { font-size: 11px; color: var(--muted); line-height: 1.45; }
  .toast {
    position: fixed; right: 16px; bottom: 16px; background: #1e293b; border: 1px solid #475569;
    padding: 8px 14px; border-radius: 8px; font-size: 12px; opacity: 0; pointer-events: none;
    transition: opacity 0.18s;
  }
  .toast.show { opacity: 1; }
  .sep { color: var(--line); margin: 0 2px; }
</style>
</head>
<body>
<header id="header">
  <span class="title">RVM v5 Quick Labeler</span>
  <span class="pill" id="progPill">Memuat...</span>
  <span id="clsStats" style="display:flex;flex-wrap:wrap;gap:6px;"></span>
</header>

<div class="wrap">
  <aside>
    <div class="filters">
      <div class="tabs" id="filterTabs">
        <button data-f="all" class="active">Semua</button>
        <button data-f="todo">Belum Cek</button>
        <button data-f="done">OK</button>
        <button data-f="bg">BG</button>
        <button data-f="skip">Skip</button>
      </div>
      <select id="groupFilter"><option value="ALL">Semua Grup</option></select>
    </div>
    <div class="list" id="itemList"></div>
  </aside>

  <main>
    <div class="topbar" id="topbar">
      <span class="fn" id="curName">-</span>
      <span class="pill" id="curGroup">-</span>
      <span class="pill" id="curMeta">-</span>
      <span class="pill" id="curBoxInfo">-</span>
      <span class="note" id="curNote"></span>
    </div>

    <div class="canvas-wrap">
      <canvas id="cv" width="800" height="600"></canvas>
    </div>

    <div class="controls">
      <div class="btn-row" id="clsButtons"></div>
      <div class="btn-row">
        <button class="btn" id="btnPrev">&larr; Prev (Q)</button>
        <button class="btn ok-btn" id="btnVerifyNext">OK &amp; Lanjut (Enter / Space)</button>
        <button class="btn" id="btnNext">Next (&rarr;)</button>
        <span class="sep">|</span>
        <button class="btn" id="btnCopyPrev">Copy BBox Sebelumnya (C)</button>
        <button class="btn warn-btn" id="btnBulkGroup">Terapkan Kelas ke Grup Ini</button>
        <button class="btn danger" id="btnSkip">Skip / Buang (Del)</button>
        <button class="btn" id="btnReload">Reload Folder</button>
      </div>
      <div class="help">
        <b>Canvas:</b> drag di dalam kotak untuk geser &middot; drag 4 sudut untuk resize &middot; drag di luar kotak untuk gambar kotak baru.<br />
        <b>Shortcut:</b> <b>S</b>=S &middot; <b>M</b>=M &middot; <b>L</b>=L &middot; <b>X</b>=XL &middot; <b>T</b>=TUTUP &middot; <b>H</b>=HIJAU &middot; <b>0/B</b>=BG (hapus kotak) &middot; <b>Enter/Space</b>=OK &amp; lanjut &middot; <b>&larr;/&rarr;</b>=pindah &middot; <b>C</b>=copy bbox &middot; <b>Del</b>=skip. Semua perubahan tersimpan otomatis ke <code>labels/*.txt</code>.
      </div>
    </div>
  </main>
</div>
<div class="toast" id="toast"></div>

<script>
const COLOR_MAP = {
  HIJAU: "#14b8a6",
  L: "#818cf8",
  M: "#38bdf8",
  S: "#22c55e",
  TUTUP: "#ef4444",
  XL: "#f59e0b",
};
const BUTTON_ORDER = ["S", "M", "L", "XL", "TUTUP", "HIJAU"];
const KEY_MAP = { s: "S", m: "M", l: "L", x: "XL", t: "TUTUP", h: "HIJAU" };

let classes = [];
let items = [];
let visibleIdx = [];
let curPos = 0;
let curFilter = "all";
let curGroup = "ALL";
let activeCls = 3; // S default
let curImg = new Image();
let imgReady = false;
let drag = null;
let toastTimer = null;

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");

function colorOf(clsId) {
  const nm = classes[clsId] || "";
  return COLOR_MAP[nm] || "#e2e8f0";
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 1800);
}

function clsIdByName(name) {
  return classes.indexOf(name);
}

async function fetchData(keepName = null) {
  const res = await fetch("/api/items", { cache: "no-store" });
  const data = await res.json();
  classes = data.classes;
  items = data.items;
  const sIdx = clsIdByName("S");
  if (sIdx >= 0 && !items.length) activeCls = sIdx;
  buildClassButtons();
  buildGroupDropdown();
  rebuildVisible(keepName);
  renderStats();
  renderList();
  loadCurrent();
}

function buildClassButtons() {
  const row = document.getElementById("clsButtons");
  row.innerHTML = "";
  const ordered = BUTTON_ORDER.filter((n) => classes.includes(n))
    .concat(classes.filter((n) => !BUTTON_ORDER.includes(n)));
  for (const name of ordered) {
    const cid = clsIdByName(name);
    const keyHint = name === "XL" ? "X" : (name === "TUTUP" ? "T" : (name === "HIJAU" ? "H" : name));
    const btn = document.createElement("button");
    btn.className = "btn cls-btn";
    btn.dataset.cid = String(cid);
    btn.style.borderColor = COLOR_MAP[name] || "#94a3b8";
    btn.textContent = `${name} [${keyHint}]`;
    btn.onclick = () => assignClass(cid);
    row.appendChild(btn);
  }
  const bgBtn = document.createElement("button");
  bgBtn.className = "btn";
  bgBtn.id = "btnBg";
  bgBtn.textContent = "BG / Hapus Kotak [0/B]";
  bgBtn.onclick = () => setBackground();
  row.appendChild(bgBtn);
  updateActiveClassHighlight();
}

function updateActiveClassHighlight() {
  document.querySelectorAll("button.cls-btn").forEach((b) => {
    const cid = Number(b.dataset.cid);
    const col = colorOf(cid);
    if (cid === activeCls) {
      b.classList.add("sel");
      b.style.background = col;
    } else {
      b.classList.remove("sel");
      b.style.background = "var(--card)";
    }
  });
}

function buildGroupDropdown() {
  const sel = document.getElementById("groupFilter");
  const prev = sel.value;
  const groups = Array.from(new Set(items.map((x) => x.group))).sort();
  sel.innerHTML = '<option value="ALL">Semua Grup (' + items.length + ')</option>';
  for (const g of groups) {
    const cnt = items.filter((x) => x.group === g).length;
    const opt = document.createElement("option");
    opt.value = g;
    opt.textContent = `${g} (${cnt} foto)`;
    sel.appendChild(opt);
  }
  if (groups.includes(prev)) sel.value = prev;
  else { sel.value = "ALL"; curGroup = "ALL"; }
}

function itemMatches(it) {
  if (curGroup !== "ALL" && it.group !== curGroup) return false;
  if (curFilter === "todo") return !it.verified && !it.skipped;
  if (curFilter === "done") return it.verified && !it.skipped;
  if (curFilter === "bg") return !it.skipped && it.box === null;
  if (curFilter === "skip") return it.skipped;
  return true;
}

function rebuildVisible(keepName = null) {
  visibleIdx = [];
  for (let i = 0; i < items.length; i++) {
    if (itemMatches(items[i])) visibleIdx.push(i);
  }
  if (keepName) {
    const found = visibleIdx.findIndex((idx) => items[idx].filename === keepName);
    curPos = found >= 0 ? found : Math.min(curPos, Math.max(0, visibleIdx.length - 1));
  } else {
    curPos = Math.min(curPos, Math.max(0, visibleIdx.length - 1));
  }
}

function curItem() {
  if (!visibleIdx.length) return null;
  return items[visibleIdx[curPos]];
}

function renderStats() {
  const total = items.length;
  const skipped = items.filter((x) => x.skipped).length;
  const verified = items.filter((x) => x.verified && !x.skipped).length;
  const active = total - skipped;
  document.getElementById("progPill").innerHTML =
    `OK: <b>${verified}</b> / ${active} &middot; Skip: <b>${skipped}</b>`;

  const counts = {};
  for (const c of classes) counts[c] = 0;
  counts.BG = 0;
  for (const it of items) {
    if (it.skipped) continue;
    if (it.box === null) counts.BG++;
    else counts[classes[it.box.cls]] = (counts[classes[it.box.cls]] || 0) + 1;
  }
  const box = document.getElementById("clsStats");
  box.innerHTML = "";
  for (const key of BUTTON_ORDER.concat(["BG"])) {
    if (!(key in counts)) continue;
    const sp = document.createElement("span");
    sp.className = "pill";
    const col = key === "BG" ? "#94a3b8" : (COLOR_MAP[key] || "#e2e8f0");
    sp.innerHTML = `<span style="color:${col};font-weight:700">${key}</span>: <b>${counts[key]}</b>`;
    box.appendChild(sp);
  }
}

function renderList() {
  const el = document.getElementById("itemList");
  el.innerHTML = "";
  if (!visibleIdx.length) {
    el.innerHTML = '<div style="padding:12px;color:var(--muted);font-size:12px;">Tidak ada foto pada filter ini.</div>';
    return;
  }
  visibleIdx.forEach((idx, pos) => {
    const it = items[idx];
    const row = document.createElement("div");
    row.className = "item" + (pos === curPos ? " active" : "") + (it.skipped ? " skipped" : "");
    const col = it.box ? colorOf(it.box.cls) : "#64748b";
    const clsTxt = it.box ? classes[it.box.cls] : "BG";
    const bTxt = it.skipped ? "SKIP" : (it.verified ? "OK" : clsTxt);
    const bCls = it.skipped ? "badge skip" : (it.verified ? "badge ok" : "badge");
    row.innerHTML =
      `<span class="dot" style="background:${col}"></span>` +
      `<div class="imeta">` +
      `<div class="iname">#${it.scan_id >= 0 ? it.scan_id : "?"} ${it.filename}</div>` +
      `<div class="isub"><span>${it.group}</span><span>${clsTxt}</span><span>luma=${it.luma || "-"}</span></div>` +
      `</div>` +
      `<span class="${bCls}">${bTxt}</span>`;
    row.onclick = () => {
      curPos = pos;
      renderList();
      loadCurrent();
    };
    el.appendChild(row);
  });
  const activeEl = el.querySelector(".item.active");
  if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
}

function loadCurrent() {
  const it = curItem();
  if (!it) {
    document.getElementById("curName").textContent = "Kosong";
    document.getElementById("curGroup").textContent = "-";
    document.getElementById("curMeta").textContent = "-";
    document.getElementById("curBoxInfo").textContent = "-";
    document.getElementById("curNote").textContent = "";
    imgReady = false;
    ctx.clearRect(0, 0, cv.width, cv.height);
    return;
  }
  if (it.box) {
    activeCls = it.box.cls;
    updateActiveClassHighlight();
  }
  updateTopbar(it);
  imgReady = false;
  curImg = new Image();
  curImg.onload = () => {
    cv.width = curImg.naturalWidth;
    cv.height = curImg.naturalHeight;
    imgReady = true;
    drawCanvas();
  };
  curImg.src = `/img/${encodeURIComponent(it.filename)}`;
}

function updateTopbar(it) {
  const posStr = visibleIdx.length ? `[${curPos + 1}/${visibleIdx.length}] ` : "";
  document.getElementById("curName").textContent = `${posStr}${it.filename}`;
  document.getElementById("curGroup").textContent = `${it.group} | ${it.time || "-"}`;
  document.getElementById("curMeta").textContent =
    `${it.w}x${it.h} | luma=${it.luma || "-"} | glare=${it.glare_pct || "-"}%`;
  if (it.skipped) {
    document.getElementById("curBoxInfo").textContent = "SKIP";
  } else if (!it.box) {
    document.getElementById("curBoxInfo").textContent = "Kelas: BG (kosong)";
  } else {
    const bw = Math.round(it.box.x2 - it.box.x1);
    const bh = Math.round(it.box.y2 - it.box.y1);
    document.getElementById("curBoxInfo").textContent =
      `Kelas: ${classes[it.box.cls]} (${bw}x${bh} px)${it.multi_warn ? " [multi-box!]" : ""}`;
  }
  document.getElementById("curNote").textContent = it.v4_note ? `v4: ${it.v4_note}` : "";
}

function drawCanvas() {
  if (!imgReady) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(curImg, 0, 0, cv.width, cv.height);
  const it = curItem();
  if (!it) return;
  if (it.skipped) {
    ctx.fillStyle = "rgba(127, 29, 29, 0.35)";
    ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.fillStyle = "#fff";
    ctx.font = "bold 28px system-ui, sans-serif";
    ctx.fillText("SKIPPED (tidak masuk training)", 24, 48);
  }
  if (!it.box) return;
  const { cls, x1, y1, x2, y2 } = it.box;
  const col = colorOf(cls);
  const w = x2 - x1;
  const h = y2 - y1;

  ctx.save();
  ctx.lineWidth = 3;
  ctx.strokeStyle = col;
  ctx.fillStyle = col + "22";
  ctx.fillRect(x1, y1, w, h);
  ctx.strokeRect(x1, y1, w, h);

  // Corner handles
  const hs = 9;
  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = col;
  ctx.lineWidth = 2;
  for (const [hx, hy] of [[x1, y1], [x2, y1], [x1, y2], [x2, y2]]) {
    ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
    ctx.strokeRect(hx - hs / 2, hy - hs / 2, hs, hs);
  }

  // Label tag
  const lbl = `${classes[cls]} (id ${cls}) ${Math.round(w)}x${Math.round(h)}`;
  ctx.font = "bold 15px Consolas, monospace";
  const tw = ctx.measureText(lbl).width + 12;
  const ty = y1 >= 26 ? y1 - 24 : y1 + 4;
  ctx.fillStyle = col;
  ctx.fillRect(x1, ty, tw, 22);
  ctx.fillStyle = "#06101a";
  ctx.fillText(lbl, x1 + 6, ty + 16);
  ctx.restore();
}

function getCanvasPoint(e) {
  const r = cv.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(cv.width, (e.clientX - r.left) * (cv.width / r.width))),
    y: Math.max(0, Math.min(cv.height, (e.clientY - r.top) * (cv.height / r.height))),
    scale: cv.width / r.width,
  };
}

function hitHandle(p, box) {
  if (!box) return null;
  const hr = 12 * p.scale;
  const corners = [
    ["tl", box.x1, box.y1],
    ["tr", box.x2, box.y1],
    ["bl", box.x1, box.y2],
    ["br", box.x2, box.y2],
  ];
  for (const [name, hx, hy] of corners) {
    if (Math.abs(p.x - hx) <= hr && Math.abs(p.y - hy) <= hr) return name;
  }
  if (p.x >= box.x1 && p.x <= box.x2 && p.y >= box.y1 && p.y <= box.y2) return "move";
  return null;
}

cv.addEventListener("mousedown", (e) => {
  if (e.button !== 0 || !imgReady) return;
  const it = curItem();
  if (!it) return;
  const p = getCanvasPoint(e);
  const hit = hitHandle(p, it.box);
  if (hit) {
    drag = { mode: hit, start: p, orig: { ...it.box }, prevBox: { ...it.box } };
  } else {
    drag = {
      mode: "draw",
      start: p,
      prevBox: it.box ? { ...it.box } : null,
      temp: { cls: activeCls, x1: p.x, y1: p.y, x2: p.x, y2: p.y },
    };
  }
});

window.addEventListener("mousemove", (e) => {
  if (!imgReady) return;
  const it = curItem();
  if (!it) return;
  const p = getCanvasPoint(e);

  if (!drag) {
    const h = hitHandle(p, it.box);
    if (h === "tl" || h === "br") cv.style.cursor = "nwse-resize";
    else if (h === "tr" || h === "bl") cv.style.cursor = "nesw-resize";
    else if (h === "move") cv.style.cursor = "move";
    else cv.style.cursor = "crosshair";
    return;
  }

  if (drag.mode === "move") {
    let dx = p.x - drag.start.x;
    let dy = p.y - drag.start.y;
    const o = drag.orig;
    dx = Math.max(-o.x1, Math.min(cv.width - o.x2, dx));
    dy = Math.max(-o.y1, Math.min(cv.height - o.y2, dy));
    it.box = { cls: o.cls, x1: o.x1 + dx, y1: o.y1 + dy, x2: o.x2 + dx, y2: o.y2 + dy };
  } else if (drag.mode === "draw") {
    it.box = {
      cls: activeCls,
      x1: Math.min(drag.start.x, p.x),
      y1: Math.min(drag.start.y, p.y),
      x2: Math.max(drag.start.x, p.x),
      y2: Math.max(drag.start.y, p.y),
    };
  } else {
    const o = drag.orig;
    let nx1 = o.x1, ny1 = o.y1, nx2 = o.x2, ny2 = o.y2;
    if (drag.mode === "tl" || drag.mode === "bl") nx1 = p.x;
    if (drag.mode === "tr" || drag.mode === "br") nx2 = p.x;
    if (drag.mode === "tl" || drag.mode === "tr") ny1 = p.y;
    if (drag.mode === "bl" || drag.mode === "br") ny2 = p.y;
    it.box = {
      cls: o.cls,
      x1: Math.min(nx1, nx2),
      y1: Math.min(ny1, ny2),
      x2: Math.max(nx1, nx2),
      y2: Math.max(ny1, ny2),
    };
  }
  updateTopbar(it);
  drawCanvas();
});

window.addEventListener("mouseup", async () => {
  if (!drag) return;
  const it = curItem();
  const d = drag;
  drag = null;
  if (!it) return;
  if (d.mode === "draw" && it.box) {
    if ((it.box.x2 - it.box.x1) < 8 || (it.box.y2 - it.box.y1) < 8) {
      it.box = d.prevBox;
      updateTopbar(it);
      drawCanvas();
      return;
    }
  }
  it.verified = true;
  it.skipped = false;
  await persistItem(it, "Kotak tersimpan");
});

async function persistItem(it, msg = null) {
  const payload = {
    filename: it.filename,
    box: it.box,
    verified: Boolean(it.verified),
    skipped: Boolean(it.skipped),
    group: it.group,
  };
  const res = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    showToast("Gagal menyimpan!");
    return;
  }
  it.multi_warn = false;
  renderStats();
  updateTopbar(it);
  drawCanvas();
  renderList();
  if (msg) showToast(msg);
}

async function assignClass(cid) {
  if (cid < 0 || cid >= classes.length) return;
  activeCls = cid;
  updateActiveClassHighlight();
  const it = curItem();
  if (!it) return;
  if (!it.box) {
    showToast(`Kelas aktif: ${classes[cid]} - drag di foto untuk buat kotak`);
    return;
  }
  it.box.cls = cid;
  it.verified = true;
  it.skipped = false;
  await persistItem(it, `Tersimpan: ${classes[cid]}`);
}

async function setBackground() {
  const it = curItem();
  if (!it) return;
  it.box = null;
  it.verified = true;
  it.skipped = false;
  await persistItem(it, "Tersimpan: BG (kosong)");
}

async function verifyAndNext() {
  const it = curItem();
  if (!it) return;
  const keepName = it.filename;
  it.verified = true;
  await persistItem(it, "OK");
  if (curFilter === "todo") {
    rebuildVisible(null);
    renderList();
    loadCurrent();
  } else {
    stepItem(1);
    if (curItem() && curItem().filename === keepName) drawCanvas();
  }
}

async function toggleSkip() {
  const it = curItem();
  if (!it) return;
  it.skipped = !it.skipped;
  await persistItem(it, it.skipped ? "Ditandai SKIP" : "SKIP dibatalkan");
  if (curFilter !== "all") {
    rebuildVisible(null);
    renderList();
    loadCurrent();
  }
}

async function copyPrevBox() {
  const it = curItem();
  if (!it) return;
  const fullIdx = visibleIdx[curPos];
  if (fullIdx <= 0) {
    showToast("Tidak ada foto sebelumnya");
    return;
  }
  if (it.box) {
    showToast("Hapus kotak dulu (0/B) sebelum copy");
    return;
  }
  const prev = items[fullIdx - 1];
  if (!prev.box) {
    showToast("Foto sebelumnya adalah BG (tanpa kotak)");
    return;
  }
  it.box = { ...prev.box };
  it.verified = true;
  it.skipped = false;
  activeCls = it.box.cls;
  updateActiveClassHighlight();
  await persistItem(it, `Copy bbox ${classes[it.box.cls]} dari #${prev.scan_id}`);
}

async function bulkGroupClass() {
  const it = curItem();
  if (!it) return;
  const grp = it.group;
  const clsName = classes[activeCls];
  const targets = items.filter((x) => x.group === grp && !x.skipped && x.box !== null);
  if (!targets.length) {
    showToast(`Tidak ada foto berkotak di grup ${grp}`);
    return;
  }
  const ok = confirm(
    `Ubah kelas ${targets.length} foto berkotak di grup ${grp} menjadi "${clsName}"?\n` +
    `(Koordinat bounding box tiap foto tetap aman; foto BG/Skip tidak disentuh.)`
  );
  if (!ok) return;
  const res = await fetch("/api/bulk_group_class", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ group: grp, cls: activeCls }),
  });
  if (!res.ok) {
    showToast("Gagal bulk update!");
    return;
  }
  const out = await res.json();
  showToast(`${out.updated} foto di ${grp} -> ${clsName}`);
  await fetchData(it.filename);
}

function stepItem(delta) {
  if (!visibleIdx.length) return;
  const next = Math.max(0, Math.min(visibleIdx.length - 1, curPos + delta));
  if (next === curPos) return;
  curPos = next;
  renderList();
  loadCurrent();
}

document.getElementById("btnPrev").onclick = () => stepItem(-1);
document.getElementById("btnNext").onclick = () => stepItem(1);
document.getElementById("btnVerifyNext").onclick = verifyAndNext;
document.getElementById("btnCopyPrev").onclick = copyPrevBox;
document.getElementById("btnBulkGroup").onclick = bulkGroupClass;
document.getElementById("btnSkip").onclick = toggleSkip;
document.getElementById("btnReload").onclick = () => fetchData(curItem() ? curItem().filename : null);

document.getElementById("filterTabs").querySelectorAll("button").forEach((b) => {
  b.onclick = () => {
    document.getElementById("filterTabs").querySelectorAll("button").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    curFilter = b.dataset.f;
    rebuildVisible(curItem() ? curItem().filename : null);
    renderList();
    loadCurrent();
  };
});

document.getElementById("groupFilter").onchange = (e) => {
  curGroup = e.target.value;
  rebuildVisible(curItem() ? curItem().filename : null);
  renderList();
  loadCurrent();
};

window.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  const k = e.key.toLowerCase();
  if (["arrowleft", "arrowright", "arrowup", "arrowdown", " "].includes(k)) {
    e.preventDefault();
  }
  if (k in KEY_MAP) {
    const cid = clsIdByName(KEY_MAP[k]);
    if (cid >= 0) assignClass(cid);
  } else if (k === "0" || k === "b") {
    setBackground();
  } else if (k === "arrowleft" || k === "q") {
    stepItem(-1);
  } else if (k === "arrowright") {
    stepItem(1);
  } else if (k === "enter" || k === " ") {
    verifyAndNext();
  } else if (k === "delete" || k === "backspace") {
    e.preventDefault();
    toggleSkip();
  } else if (k === "c") {
    copyPrevBox();
  }
});

fetchData();
</script>
</body>
</html>
"""


class LabelerHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8-sig"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/items":
            with state_lock:
                payload = build_items_payload()
            self._send_json(200, payload)
            return

        if path.startswith("/img/"):
            fname = unquote(path[len("/img/"):])
            if fname != Path(fname).name:
                self.send_error(403)
                return
            fpath = IMG_DIR / fname
            if not fpath.is_file() or fpath.suffix.lower() not in VALID_EXTS:
                self.send_error(404)
                return
            ctype = mimetypes.guess_type(str(fpath))[0] or "image/jpeg"
            data = fpath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/save":
            try:
                body = self._read_json()
                fname = str(body.get("filename", ""))
                if fname != Path(fname).name:
                    self._send_json(400, {"error": "invalid filename"})
                    return
                fpath = IMG_DIR / fname
                if not fpath.is_file():
                    self._send_json(404, {"error": "image not found"})
                    return
                w, h = get_dims(fpath)
                lbl_p = LBL_DIR / f"{fpath.stem}.txt"
                with state_lock:
                    write_yolo_box_atomic(lbl_p, body.get("box"), w, h)
                    st = load_state()
                    st[fname] = {
                        "verified": bool(body.get("verified", True)),
                        "skipped": bool(body.get("skipped", False)),
                        "group": str(body.get("group", "NEW")),
                        "updated_at": datetime.now().isoformat(timespec="seconds"),
                    }
                    save_state_atomic(st)
                self._send_json(200, {"ok": True})
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return

        if path == "/api/bulk_group_class":
            try:
                body = self._read_json()
                group = str(body.get("group", ""))
                cid = int(body.get("cls"))
                if cid < 0 or cid >= len(CLASSES):
                    self._send_json(400, {"error": "invalid class"})
                    return
                updated = 0
                with state_lock:
                    data = build_items_payload()
                    st = load_state()
                    now_str = datetime.now().isoformat(timespec="seconds")
                    for it in data["items"]:
                        if it["group"] != group or it["skipped"] or it["box"] is None:
                            continue
                        fpath = IMG_DIR / it["filename"]
                        w, h = get_dims(fpath)
                        new_box = dict(it["box"])
                        new_box["cls"] = cid
                        write_yolo_box_atomic(LBL_DIR / f"{fpath.stem}.txt", new_box, w, h)
                        st[it["filename"]] = {
                            "verified": True,
                            "skipped": False,
                            "group": it["group"],
                            "updated_at": now_str,
                        }
                        updated += 1
                    save_state_atomic(st)
                self._send_json(200, {"ok": True, "updated": updated})
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return

        self.send_error(404)


def main():
    if not IMG_DIR.exists():
        raise SystemExit(f"Folder tidak ditemukan: {IMG_DIR}")
    LBL_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), LabelerHandler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"RVM v5 Quick Labeler aktif di {url}")
    print(f"Folder draft : {DRAFT_DIR}")
    print(f"Urutan kelas : {dict(enumerate(CLASSES))}")
    print("Tekan Ctrl+C untuk menutup setelah selesai melabeli.")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nLabeler ditutup. Semua perubahan sudah tersimpan.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()