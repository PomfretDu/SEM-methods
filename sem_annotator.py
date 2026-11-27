#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SEM 金纳米粒子 形状识别 / 可调参数聚类 / 交互式标注工具
=======================================================
输入   : JPG / PNG / BMP / TIFF(支持多页)
自动   : 高斯平滑 -> 膜二值化(Otsu/手动) -> 高亮核种子 -> 标记分水岭
         -> 粘连多峰 Voronoi 二次拆分 -> 开运算去尾 -> 碎片并入 -> 逐粒形状特征 -> KMeans 聚类
标注   : 每个粒子一个同尺寸彩色点(手工点与自动点外形一致); 不透明度滑杆为真透明合成
         数字键 1-9 添加/改判; 右键删除标记点; 按住标记点拖拽即可移动(自动点转为手工点)
视图   : 滚轮缩放(以光标为中心), 左键拖拽平移, F 适应窗口, Z 1:1, X 框选裁剪
统计   : 默认提速模式不实时计算, 点工具栏[统计]或按 T 再算; 左侧勾选"自动统计"恢复实时
导出   : 统计 CSV、逐粒 CSV、全分辨率标注图(PNG/TIFF/JPG)、工程 JSON(含参数与手工点)

运行:
    python sem_annotator.py [图片路径]
    python sem_annotator.py --selftest 图片路径 [--out 前缀]
    python sem_annotator.py --autoclose 4 图片路径
完整快捷键: 程序内 F1。
"""
import os
import csv
import json
import math
import time
import argparse
import traceback

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

# ============================================================================
# 默认配置
# ============================================================================
DEFAULT_CLASSES = [
    ("等轴/近圆", "#00c8ff"),
    ("近方/微拉长", "#2ca02c"),
    ("棒状", "#ff8c00"),
    ("不规则/团聚", "#c864dc"),
]
PALETTE = ["#00c8ff", "#2ca02c", "#ff8c00", "#c864dc", "#d62728", "#f1c40f",
           "#1f77b4", "#8c564b", "#17becf", "#9467bd", "#e377c2", "#b0b0b0"]
FEATURES = [
    ("d_eq", "等效直径", "nm"),
    ("aspect", "长径比", ""),
    ("roundness", "圆度", ""),
    ("solidity", "实心度", ""),
    ("extent", "矩形填充率", ""),
    ("perimeter", "周长", "nm"),
    ("area", "面积", "nm2"),
    ("vertices", "多边形顶点数", ""),
    ("mean_gray", "平均灰度", ""),
]
PARAMS = dict(
    # ---- 显示 ----
    marker_r=6, marker_alpha=1.0, show_markers=True, show_outlines=True, show_ids=False,
    auto_stats=False,
    scale=3.106,
    # ---- 分割 ----
    blur_k=5, thr_mode="百分位(推荐)", thr_offset=7.0, core_delta=28.0,
    film_pct=33.0, core_pct=57.0, close_r=1, open_r=1, hole_max=80,
    min_seed=25, min_area=120,
    peak_sep=9, peak_mind=5.0,
    split_factor=1.3, split_max_aspect=2.45, split_max_sol=0.93, split_min_round=0.58,
    clean_r=3, clean_min=150, frag_px=140,
    # ---- 聚类 ----
    k=4, feats=["d_eq", "aspect", "roundness", "solidity", "vertices"],
    use_log=True, use_zscore=True, use_pca=False, clip_sigma=3.0,
    repeats=8, seed=0, mode="KMeans",
)
CJK_FONTS = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\Deng.ttf"]


def hex2rgb(h):
    h = str(h).lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rgb_hex(t):
    return "#%02x%02x%02x" % tuple(int(v) for v in t)


def cjk_font(size=15):
    for p in CJK_FONTS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ============================================================================
# 核心算法
# ============================================================================
def load_image(path, page=0):
    """-> (gray float32 0..255, rgb uint8, n_pages)"""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        im = Image.open(path)
        n = int(getattr(im, "n_frames", 1))
        page = max(0, min(int(page), n - 1))
        im.seek(page)
        if im.mode not in ("L", "F", "LA", "I"):
            im = im.convert("L")
        arr = np.asarray(im, dtype=np.float32)
        im.close()
    else:
        b = cv2.imread(path, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
        if b is None:
            raise IOError("无法读取图片: %s" % path)
        arr = b.astype(np.float32)
        n = 1
    if arr.ndim == 3:
        arr = arr[:, :, :3].astype(np.float32).mean(axis=2)
    lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        arr = (arr - lo) / (hi - lo) * 255.0
    return arr, cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB), max(1, n)


def disk(r):
    r = max(0, int(round(r)))
    if r == 0:
        return np.ones((1, 1), np.uint8)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def relabel(lab):
    u = np.unique(lab[lab > 0])
    out = np.zeros_like(lab)
    for j, v in enumerate(u, start=1):
        out[lab == v] = j
    return out


def shape_stats(m):
    a = int(m.sum())
    if a == 0:
        return dict(area=0, solidity=0.0, roundness=0.0, aspect=1.0)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return dict(area=a, solidity=0.0, roundness=0.0, aspect=1.0)
    c = max(cs, key=cv2.contourArea)
    hi = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(hi, cv2.convexHull(c).astype(np.int32), 1)
    per = cv2.arcLength(c, True)
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    return dict(area=a, solidity=a / max(1, int(hi.sum())),
                roundness=4 * np.pi * a / max(1e-6, per * per),
                aspect=float(max(rw, rh) / max(1e-3, min(rw, rh))))


def peaks_of(dt, sep=9, mind=5.0):
    """距离变换的局部极大峰, 贪心抑制过近峰。"""
    sep = max(3, int(sep))
    mx = ndi.maximum_filter(dt, size=sep)
    cand = ((dt == mx) & (dt >= mind)).astype(np.uint8)
    n, cl, st, _ = cv2.connectedComponentsWithStats(cand, 8)
    pts = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > 4000:
            continue
        ys, xs = np.where(cl == i)
        pts.append((float(xs.mean()), float(ys.mean()), float(dt[ys, xs].max())))
    pts.sort(key=lambda t: -t[2])
    kept = []
    for x, y, w in pts:
        if all(math.hypot(x - a, y - b) >= sep for a, b, _ in kept):
            kept.append((x, y, w))
    return kept


def watershed_base(blur, P):
    """膜二值化 + 高亮核种子 + 标记分水岭。

    thr_mode:
      百分位      膜阈值 = film_pct 分位, 种子阈值 = core_pct 分位 (跨图最稳)
      Otsu+偏移   膜阈值 = Otsu + thr_offset, 种子 = 膜阈值 + core_delta
      手动 0-255  膜阈值 = thr_offset, 种子 = thr_offset + core_delta
    """
    k = max(1, int(P["blur_k"])) | 1
    f = cv2.GaussianBlur(blur.astype(np.float32), (k, k), 0)
    fu = np.clip(f, 0, 255).astype(np.uint8)
    mode = str(P["thr_mode"])
    if mode.startswith("百分位"):
        thr = float(np.percentile(f, float(P["film_pct"])))
        core_thr = float(np.percentile(f, float(P["core_pct"])))
    elif mode.startswith("Otsu"):
        t, _ = cv2.threshold(fu, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = float(t) + float(P["thr_offset"])
        core_thr = thr + float(P["core_delta"])
    else:
        thr = float(P["thr_offset"])
        core_thr = thr + float(P["core_delta"])
    core_thr = max(core_thr, thr + 1.0)
    film = (f > thr).astype(np.uint8)
    film = cv2.morphologyEx(film, cv2.MORPH_CLOSE, disk(P["close_r"]))
    film = cv2.morphologyEx(film, cv2.MORPH_OPEN, disk(P["open_r"]))
    nb, bl, st, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(film), 4)
    H, W = film.shape
    for i in range(1, nb):                                   # 填内孔
        x, y, w, h, a = st[i]
        if a <= float(P["hole_max"]) and not (x == 0 or y == 0 or x + w >= W or y + h >= H):
            film[bl == i] = 1
    core = ((f > core_thr).astype(np.uint8)) & film
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, disk(1))
    nc, cl, cst, _ = cv2.connectedComponentsWithStats(core, 8)
    mk = np.zeros(film.shape, np.int32)
    mk[film == 0] = 1
    valid = np.zeros(max(1, nc), np.uint8)
    if nc > 1:
        valid[1:] = cst[1:, cv2.CC_STAT_AREA] >= int(P["min_seed"])
    sel = valid[cl] > 0
    mk[sel] = cl[sel] + 1
    cv2.watershed(cv2.cvtColor(fu, cv2.COLOR_GRAY2BGR), mk)
    lab = np.where(mk > 1, mk, 0)
    lab[film == 0] = 0
    return relabel(lab), float(thr), float(core_thr), f


def split_fused(lab, P):
    """多峰粘连域按峰值 Voronoi 指派切开; 棒状(长径比大)保持完整。"""
    lab = lab.copy()
    sizes = np.bincount(lab.ravel())
    med = float(np.median(sizes[1:])) if len(sizes) > 1 else 0.0
    lim = med * float(P["split_factor"])
    min_piece = max(float(P["min_area"]), med * 0.5)
    nxt = int(lab.max())
    ns = 0
    for i in range(1, int(lab.max()) + 1):
        if sizes[i] < lim:
            continue
        m = (lab == i).astype(np.uint8)
        stt = shape_stats(m)
        if stt["area"] < lim or stt["aspect"] > float(P["split_max_aspect"]) \
                or stt["solidity"] > float(P["split_max_sol"]):
            continue
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        pk = peaks_of(dt, P["peak_sep"], P["peak_mind"])
        if len(pk) < 2:
            continue
        ys, xs = np.where(m > 0)
        cc = np.array([[p[0], p[1]] for p in pk], np.float32)
        d = ((np.stack([xs, ys], 1).astype(np.float32)[:, None, :] - cc[None, :, :]) ** 2).sum(-1)
        who = d.argmin(1)
        pieces = []
        for r in range(len(pk)):
            sel = who == r
            if int(sel.sum()) >= min_piece:
                pm = np.zeros(m.shape, np.uint8)
                pm[ys[sel], xs[sel]] = 1
                pieces.append(pm)
        if len(pieces) < 2:
            continue
        if not all(shape_stats(p)["roundness"] >= float(P["split_min_round"]) for p in pieces):
            continue
        lab[lab == i] = 0
        for p in pieces:
            nxt += 1
            lab[p > 0] = nxt
        ns += 1
    return relabel(lab), ns


def open_clean(lab, P):
    """逐粒开运算, 去掉粘连桥/细尾, 丢弃过小残块。"""
    k = disk(P["clean_r"])
    out = np.zeros(lab.shape, np.int32)
    nxt = 1
    for i in range(1, int(lab.max()) + 1):
        m = (lab == i).astype(np.uint8)
        if m.sum() == 0:
            continue
        o = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        n, cl, st, _ = cv2.connectedComponentsWithStats(o, 8)
        if n == 1:
            continue
        for j in np.where(st[1:, cv2.CC_STAT_AREA] >= int(P["clean_min"]))[0] + 1:
            out[cl == j] = nxt
            nxt += 1
    return out


def merge_frags(lab, min_area=140):
    """过小区域并入共享边界最长的邻域。"""
    lab = lab.copy()
    for _ in range(6):
        sizes = np.bincount(lab.ravel())
        todo = [i for i in range(1, len(sizes)) if 0 < sizes[i] < min_area]
        if not todo:
            break
        for i in todo:
            m = (lab == i).astype(np.uint8)
            ring = (cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0) & (m == 0) & (lab > 0)
            if ring.any():
                v, c = np.unique(lab[ring], return_counts=True)
                lab[m > 0] = int(v[c.argmax()])
            else:
                lab[m > 0] = 0
    return relabel(lab)


def segment(gray, P):
    """完整分割 -> labels(int32, 0=背景), 诊断信息"""
    lab, thr, core_thr, f = watershed_base(gray, P)
    lab, ns = split_fused(lab, P)
    lab = open_clean(lab, P)
    lab = merge_frags(lab, int(P["frag_px"]))
    sizes = np.bincount(lab.ravel())
    for i in range(1, len(sizes)):
        if sizes[i] < int(P["min_area"]):
            lab[lab == i] = 0
    return relabel(lab), dict(thr=thr, core_thr=core_thr, n_split=ns, blur=f)


def ferets(hull):
    """最大/最小 Feret 径 (px)"""
    pts = hull.reshape(-1, 2).astype(np.float64)
    if len(pts) < 3:
        return 0.0, 0.0
    mx = float(np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).max())
    mn = np.inf
    for i in range(len(pts)):
        v = pts[(i + 1) % len(pts)] - pts[i]
        L = math.hypot(float(v[0]), float(v[1]))
        if L < 1e-6:
            continue
        n = np.array([-v[1], v[0]]) / L
        pr = (pts - pts[i]) @ n
        mn = min(mn, float(pr.max() - pr.min()))
    return mx, (float(mn) if np.isfinite(mn) else mx)


def extract(blur, lab, scale):
    """逐粒测量 (含轮廓), blur 为平滑后灰度。"""
    H, W = blur.shape
    out = []
    for i in range(1, int(lab.max()) + 1):
        m = (lab == i).astype(np.uint8)
        a = int(m.sum())
        if a < 1:
            continue
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        hull = cv2.convexHull(c).astype(np.int32)
        hi = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(hi, hull, 1)
        per = float(cv2.arcLength(c, True))
        mx, mn = ferets(hull)
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        x, y, bw, bh = cv2.boundingRect(c)
        simp = cv2.approxPolyDP(c, max(0.6, 0.015 * per), True).reshape(-1, 2).astype(np.int32)
        out.append(dict(
            pid=i, area_px=a, area=a * scale * scale,
            d_eq=2.0 * math.sqrt(a / math.pi) * scale,
            major=mx * scale, minor=mn * scale,
            rect_long=float(max(rw, rh)) * scale, rect_short=float(min(rw, rh)) * scale,
            perimeter=per * scale,
            aspect=float(max(rw, rh) / max(1e-3, min(rw, rh))),
            aspect_feret=mx / max(1e-3, mn),
            roundness=4.0 * math.pi * a / max(1e-6, per * per),
            solidity=a / max(1, int(hi.sum())),
            extent=a / max(1, bw * bh),
            vertices=int(len(simp)),
            mean_gray=float(blur[m > 0].mean()),
            cx=float(x + bw / 2.0), cy=float(y + bh / 2.0),
            border=bool(x <= 1 or y <= 1 or x + bw >= W - 2 or y + bh >= H - 2),
            contour=c.reshape(-1, 2).astype(np.int32), simple=simp,
        ))
    return out


def build_matrix(parts, P):
    X = []
    for p in parts:
        row = []
        for k in P["feats"]:
            v = float(p.get(k, 0.0))
            if P["use_log"] and k in ("d_eq", "perimeter", "area"):
                v = math.log(max(v, 1e-6))
            row.append(v)
        X.append(row)
    X = np.asarray(X, float)
    if X.size == 0:
        return X
    if float(P["clip_sigma"]) > 0:
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-9] = 1.0
        X = np.clip((X - mu) / sd, -P["clip_sigma"], P["clip_sigma"])
    if P["use_zscore"]:
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-9] = 1.0
        X = (X - mu) / sd
    if P["use_pca"] and X.shape[1] >= 2:
        Xc = X - X.mean(0)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        X = Xc @ vt[:2].T
    return X


def _kpp(X, k, rng):
    """k-means++ 初始化"""
    n = len(X)
    cents = [X[int(rng.integers(n))]]
    d2 = ((X - cents[0]) ** 2).sum(1)
    for _ in range(1, k):
        tot = float(d2.sum())
        idx = int(rng.integers(n)) if tot <= 1e-12 else int(rng.choice(n, p=d2 / tot))
        cents.append(X[idx])
        d2 = np.minimum(d2, ((X - X[idx]) ** 2).sum(1))
    return np.asarray(cents, float)


def _lloyd(X, cents, iters=60):
    """标准 k-means 迭代, 返回 (labels, 组内平方和)"""
    kk = len(cents)
    lb = np.zeros(len(X), int)
    for _ in range(iters):
        d = ((X[:, None, :] - cents[None, :, :]) ** 2).sum(-1)
        lb = d.argmin(1)
        new = cents.copy()
        for j in range(kk):
            m = lb == j
            if m.any():
                new[j] = X[m].mean(0)
        if np.allclose(new, cents, atol=1e-9):
            cents = new
            break
        cents = new
    d = ((X[:, None, :] - cents[None, :, :]) ** 2).sum(-1)
    lb = d.argmin(1)
    return lb, float(d.min(1).sum())


def cluster(X, P):
    """-> 每行类别下标 (纯 numpy k-means++, 不依赖 scipy 版本差异)"""
    n = len(X)
    if n == 0:
        return np.zeros(0, int)
    k = int(max(1, min(int(P["k"]), n)))
    if str(P["mode"]).startswith("分位") or k <= 1:
        col = P["feats"].index("d_eq") if "d_eq" in P["feats"] else 0
        v = X[:, col]
        if k <= 1:
            return np.zeros(n, int)
        qs = np.quantile(v, np.linspace(0, 1, k + 1)[1:-1])
        return np.clip(np.digitize(v, qs), 0, k - 1)
    X = np.ascontiguousarray(X, float)
    rng = np.random.default_rng(max(0, int(P["seed"])))
    best, best_ss = None, np.inf
    for _ in range(max(1, int(P["repeats"]))):
        try:
            lb, ss = _lloyd(X, _kpp(X, k, rng))
        except Exception:
            continue
        if np.isfinite(ss) and ss < best_ss:
            best_ss, best = ss, lb
            if len(np.unique(lb)) == k:
                break
    if best is None:
        return np.zeros(n, int)
    return np.clip(best, 0, k - 1)


def suggest_shape(centroids, feats):
    idx = {k: i for i, k in enumerate(feats)}
    names = []
    for c in centroids:
        g = lambda key, d: float(c[idx[key]]) if key in idx else d
        asp, rnd = g("aspect", 1.2), g("roundness", 0.85)
        sol, ver = g("solidity", 0.92), g("vertices", 7)
        if asp >= 1.75:
            names.append("棒状")
        elif ver <= 4 and sol >= 0.94:
            names.append("立方/多面体")
        elif ver <= 4:
            names.append("三角/片状")
        elif rnd >= 0.86:
            names.append("等轴/近圆")
        else:
            names.append("不规则/团聚")
    dups = {n for n in names if names.count(n) > 1}
    for n in dups:
        js = sorted([i for i, x in enumerate(names) if x == n],
                    key=lambda j: float(centroids[j][idx["d_eq"]]) if "d_eq" in idx else j)
        tags = ["·小", "·中", "·大", "·特大", "·巨大", "·超", "·超2", "·超3", "·超4"]
        for r, j in enumerate(js):
            names[j] = n + (tags[r] if r < len(tags) else "#%d" % (r + 1))
    return names


def detect(gray, P):
    """分割 + 测量 + 聚类 -> (lab, parts, {pid:cls}, info)"""
    lab, info = segment(gray, P)
    parts = extract(info["blur"], lab, float(P["scale"]))
    X = build_matrix(parts, P)
    cl = cluster(X, P)
    return lab, parts, {p["pid"]: int(cl[i]) for i, p in enumerate(parts)}, info


def blend(color, bg, alpha):
    a = float(np.clip(alpha, 0.05, 1.0))
    c1, c2 = np.array(hex2rgb(color), float), np.array(hex2rgb(bg), float)
    return rgb_hex((c1 * a + c2 * (1 - a)).astype(int))


def cls_color(cl, classes):
    if cl is None:
        return "#808080"
    return classes[int(cl) % len(classes)]["color"]


def render_annotated(rgb, parts, manual, cls_of, classes, P, marker_r=6):
    """全分辨率标注图 + 图例 (RGB uint8)"""
    img = rgb.copy()
    if P["show_outlines"]:
        for q in parts:
            cv2.polylines(img, [q["contour"].reshape(-1, 1, 2)], True,
                          hex2rgb(cls_color(cls_of(q["pid"]), classes)), 1)
    dots = []
    for q in parts:
        cl = cls_of(q["pid"])
        if cl is None:
            continue
        dots.append(((int(round(q["cx"])), int(round(q["cy"]))), hex2rgb(cls_color(cl, classes))))
    for m in manual:
        dots.append(((int(round(m["x"])), int(round(m["y"]))), hex2rgb(cls_color(int(m["cls"]), classes))))
    a = float(np.clip(P.get("marker_alpha", 1.0), 0.05, 1.0))
    if a >= 0.999:
        for (x, y), col in dots:
            cv2.circle(img, (x, y), int(marker_r), col, -1)
            cv2.circle(img, (x, y), int(marker_r), (0, 0, 0), 1)
    else:
        layer = img.copy()
        mask = np.zeros(img.shape[:2], np.uint8)
        for (x, y), col in dots:
            cv2.circle(layer, (x, y), int(marker_r), col, -1)
            cv2.circle(mask, (x, y), int(marker_r), 255, -1)
        for (x, y), col in dots:
            cv2.circle(layer, (x, y), int(marker_r), (0, 0, 0), 1)
            cv2.circle(mask, (x, y), int(marker_r), 255, 1)
        img = np.where(mask[:, :, None] > 0,
                       cv2.addWeighted(layer, a, img, 1 - a, 0), img).astype(np.uint8)
    lh, pad, lw = 26, 14, 470
    H, W = img.shape[:2]
    canvas = np.full((H + pad * 2 + lh * len(classes), W + lw, 3), 255, np.uint8)
    canvas[pad:pad + H, :W] = img
    pim = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    dr = ImageDraw.Draw(pim)
    ft = cjk_font(17)
    tot, de = {}, {}
    for q in parts:
        c = cls_of(q["pid"])
        if c is None:
            continue
        c = int(c) % len(classes)
        tot[c] = tot.get(c, 0) + 1
        de.setdefault(c, []).append(q["d_eq"])
    for m in manual:
        c = int(m["cls"]) % len(classes)
        tot[c] = tot.get(c, 0) + 1
    n_all = max(1, sum(tot.values()))
    for i, c in enumerate(classes):
        y = pad + H + 6 + i * lh
        bgr = tuple(reversed(hex2rgb(c["color"])))
        dr.ellipse([W + 16, y, W + 30, y + 14], fill=bgr, outline=(0, 0, 0))
        d = np.array(de.get(i, [0.0]), float)
        dr.text((W + 40, y - 2), "%d %s  %d (%.1f%%)  d_eq %.1f±%.1f nm" %
                (i + 1, c["name"], tot.get(i, 0), 100.0 * tot.get(i, 0) / n_all,
                 d.mean(), d.std()), fill=(0, 0, 0), font=ft)
    return cv2.cvtColor(np.asarray(pim), cv2.COLOR_BGR2RGB)


def summarize(parts, cls_of, classes, manual=()):
    acc = {}
    for q in parts:
        cl = cls_of(q["pid"])
        if cl is None:
            continue
        acc.setdefault(int(cl) % len(classes), []).append(q)
    for m in manual:
        acc.setdefault(int(m["cls"]) % len(classes), []).append(None)
    tot = sum(len(v) for v in acc.values())
    lines = ["类别              N     占比    d_eq均值±SD nm    长径比   圆度", "-" * 68]
    stats = {}
    for cl in sorted(acc):
        v = [q for q in acc[cl] if q]
        nm = classes[cl]["name"]
        nm = nm[:12] + ".." if len(nm) > 14 else nm
        if not v:
            lines.append("%-16s %4d  %5.1f%%      (仅手工点)" % (nm, len(acc[cl]),
                                                                100.0 * len(acc[cl]) / max(1, tot)))
            continue
        de = np.array([q["d_eq"] for q in v], float)
        ap = np.array([q["aspect"] for q in v], float)
        rn = np.array([q["roundness"] for q in v], float)
        lines.append("%-16s %4d  %5.1f%%   %6.1f ±%5.1f     %4.2f    %4.2f" %
                     (nm, len(acc[cl]), 100.0 * len(acc[cl]) / max(1, tot),
                      de.mean(), de.std(), ap.mean(), rn.mean()))
        stats[cl] = dict(n=len(acc[cl]), d_eq_mean=float(de.mean()), d_eq_sd=float(de.std()),
                         d_eq_med=float(np.median(de)), aspect=float(ap.mean()),
                         roundness=float(rn.mean()), name=classes[cl]["name"])
    lines.append("-" * 68)
    allv = np.array([q["d_eq"] for q in parts if cls_of(q["pid"]) is not None], float)
    if len(allv):
        lines.append("总体 d_eq = %.1f ± %.1f nm   P5-P95 %.0f-%.0f   CV %.1f%%   n=%d" %
                     (allv.mean(), allv.std(), np.percentile(allv, 5), np.percentile(allv, 95),
                      100 * allv.std() / max(1e-9, allv.mean()), len(allv)))
    lines.append("检出 %d | 已标注 %d | 未分类 %d | 手工点 %d | 边界截断 %d" %
                 (len(parts), tot, len(parts) - sum(len([q for q in v if q]) for v in acc.values()),
                  len(manual), sum(1 for q in parts if q["border"])))
    return lines, stats


# ============================================================================
# GUI
# ============================================================================
HELP = """鼠标
  滚轮                以光标为中心缩放
  左键拖拽空白处      平移视图 (Shift+拖拽 = 强制平移)
  左键点击粒子/标记点  选中 (轮廓加粗 + 白圈); 双击 = 查看该粒子全部特征
  按住标记点拖拽      移动该标记点 (自动点会转为手工点, 原位置标记清除; 手工点直接移动)
  右键点击标记点      删除标记点 (手工点删除; 检出点清除其类别)

键盘
  1 2 3 4 5 6 7 8 9   在光标处添加该类别标记点; 光标落在检出粒子上则改判它; 类别不足时自动新增
  R / W               选中粒子类别 +1 / -1 循环
  Delete              删除光标处最近的标记点
  U                   撤销上一步标注
  Esc                 取消选中
  + / -               标记点半径增减 (所有标记保持同一大小)
  M                   显示/隐藏标记点      O 显示/隐藏轮廓      I 显示/隐藏编号
  T                   计算统计 (与工具栏 [统计] 同; 未勾选"自动统计"时按 T 一次性算)
  A                   重新分割+测量+聚类    P 只重新聚类        C 清空手工点与改判
  K                   标尺定标 (点两点输入 nm)
  X / V               框选裁剪 / 恢复全图
  F / Z               适应窗口 / 1:1        S / L / E  保存 / 载入 / 导出标注图
  F1                  本帮助
可调聚类参数 (左侧面板)
  类别数 K
  参与特征: 等效直径 / 长径比 / 圆度 / 实心度 / 矩形填充率 / 周长 / 面积 / 多边形顶点数 / 平均灰度
  尺寸特征取 log;  z-score 标准化;  PCA 降 2 维;  离群裁剪 σ 倍数;  kmeans 重启次数;  随机种子
  算法: KMeans 或 按等效直径分位数分档
可调分割参数
  高斯平滑核;  阈值模式(百分位 / Otsu+偏移 / 手动 0-255)及各自的分位数、偏移量;
  种子最小面积;  闭/开运算半径;  填孔上限;  粒子最小面积
  分水岭峰最小间距 / 峰最小厚度;  粘连拆分面积倍数 / 最大长径比 / 最大实心度 / 最小圆度
  开运算去尾半径 / 残块下限;  碎片并入阈值

统计与导出
  默认提速模式: 统计不实时计算, 需要时点工具栏 [统计] 或按 T (左下角显示耗时)
  左侧勾选"自动统计"恢复每次标注后实时计算
  统计内容: 各类数量、占比、d_eq 均值±SD、长径比、圆度、总体 CV 与 P5-P95 (含手工标记点)
  导出统计CSV / 逐粒CSV / 标注图(PNG, TIFF, JPG) / 工程JSON(参数+手工点+改判)
  标记点: 自动检出点与手工点外形完全一致; "不透明度"滑杆为真透明合成(屏幕与导出均可见底层颗粒)
文件格式: JPG / PNG / BMP / TIFF — 多页 TIFF 用工具栏 上一页/下一页 切换
"""


def run_gui(path=None, autoclose=0, smoke=False):
    import tkinter as tk
    from tkinter import ttk, filedialog, colorchooser, simpledialog, messagebox
    from PIL import ImageTk

    class App:
        def __init__(self, root, img_path):
            self.root = root
            self.img_path = None
            self.n_pages, self.page = 1, 0
            self.gray0 = self.rgb0 = None
            self.gray = self.rgb = self.lab = None
            self.parts, self.clusters, self.manual, self.override = [], {}, [], {}
            self.undo_stack, self.sel_pid, self.sel_manual = [], None, None
            self.stats_dirty = True
            self.classes = [dict(name=n, color=c) for n, c in DEFAULT_CLASSES]
            self.P = dict(PARAMS)
            self.P["feats"] = list(PARAMS["feats"])
            self.zoom, self.cx, self.cy = 1.0, 0.0, 0.0
            self.cw, self.ch = 900, 620
            self.mouse_img = (0.0, 0.0)
            self.drag, self.dragging, self.photo = None, False, None
            self.move_ref = None
            self.calib_pts = None
            self.crop_mode = False
            self.crop_box = None
            self._build()
            if img_path and os.path.exists(img_path):
                self.open_path(img_path)

        # ---------------- 布局 ----------------
        def _build(self):
            bar = ttk.Frame(self.root)
            bar.pack(side="top", fill="x")
            for t, cmd in [("打开图", self.open_dialog), ("自动识别", self.autodetect),
                           ("仅重聚类", self.recluster), ("统计", self.refresh_stats),
                           ("撤销", self.undo),
                           ("清空手工点", self.clear_manual), ("添加类别", lambda: self.add_class()),
                           ("自动命名", self.auto_name), ("标尺定标", self.calibrate),
                           ("框选裁剪", self.crop_mode_on), ("恢复全图", self.uncrop),
                           ("适应窗口", self.fit), ("1:1", self.zoom100),
                           ("保存工程", self.save_proj), ("载入工程", self.load_proj),
                           ("导出标注图", self.export_img), ("导出统计CSV", self.export_csv),
                           ("导出逐粒CSV", self.export_rows), ("帮助F1", self.help_dialog)]:
                ttk.Button(bar, text=t, command=cmd).pack(side="left", padx=1, pady=3)
            self.pg = ttk.Frame(bar)
            self.pg.pack(side="left", padx=4)
            ttk.Button(self.pg, text="◀页", width=5, command=lambda: self.chpage(-1)).pack(side="left")
            self.pglbl = ttk.Label(self.pg, text="1/1")
            self.pglbl.pack(side="left")
            ttk.Button(self.pg, text="页▶", width=5, command=lambda: self.chpage(1)).pack(side="left")
            self.pg.state(["disabled"])

            pw = ttk.PanedWindow(self.root, orient="horizontal")
            pw.pack(fill="both", expand=True)
            left = ttk.Frame(pw, width=286)
            pw.add(left, weight=0)
            self.pcv = tk.Canvas(left, highlightthickness=0, width=284)
            vs = ttk.Scrollbar(left, orient="vertical", command=self.pcv.yview)
            self.pcv.configure(yscrollcommand=vs.set)
            vs.pack(side="right", fill="y")
            self.pcv.pack(side="left", fill="both", expand=True)
            self.pinner = ttk.Frame(self.pcv)
            self.pcv.create_window((0, 0), window=self.pinner, anchor="nw")
            self.pinner.bind("<Configure>", lambda e: self.pcv.configure(scrollregion=self.pcv.bbox("all")))
            self.pcv.bind("<Enter>", lambda e: self.pcv.bind("<MouseWheel>", self._pscroll))
            self.pcv.bind("<Leave>", lambda e: self.pcv.unbind("<MouseWheel>"))
            self._build_params()

            mid = ttk.Frame(pw)
            pw.add(mid, weight=1)
            self.canvas = tk.Canvas(mid, bg="#1e1e1e", highlightthickness=0)
            self.canvas.pack(fill="both", expand=True)
            b = self.canvas.bind
            b("<Configure>", self.on_configure)
            b("<MouseWheel>", self.on_wheel)
            b("<ButtonPress-1>", self.on_press)
            b("<B1-Motion>", self.on_drag)
            b("<ButtonRelease-1>", self.on_release)
            b("<Motion>", self.on_move)
            b("<Button-3>", self.on_right)
            b("<Double-Button-1>", self.on_double)
            self.canvas.bind("<Motion>", self.on_move)

            right = ttk.Frame(pw, width=336)
            pw.add(right, weight=0)
            ttk.Label(right, text="统计").pack(anchor="w", padx=4)
            self.stats = tk.Text(right, width=46, height=15, font=("Consolas", 9), state="disabled")
            self.stats.pack(fill="x", padx=4, pady=2)
            ttk.Label(right, text="标记类别 (键 1-9)").pack(anchor="w", padx=4)
            self.clsf = ttk.Frame(right)
            self.clsf.pack(fill="both", expand=True, padx=4)
            self.status = ttk.Label(self.root, text="就绪 — 打开图后自动识别; F1 查看快捷键",
                                    anchor="w", relief="sunken")
            self.status.pack(side="bottom", fill="x")

            for i in range(1, 10):
                self.root.bind(str(i), self._kb(lambda e, n=i: self.key_digit(n)))
            for k, fn in [("Escape", lambda e: self._select(None)), ("Delete", lambda e: self.key_delete()),
                          ("equal", lambda e: self.nudge_r(1)), ("plus", lambda e: self.nudge_r(1)),
                          ("KP_Add", lambda e: self.nudge_r(1)), ("minus", lambda e: self.nudge_r(-1)),
                          ("KP_Subtract", lambda e: self.nudge_r(-1)), ("underscore", lambda e: self.nudge_r(-1)),
                          ("a", lambda e: self.autodetect()), ("p", lambda e: self.recluster()),
                          ("u", lambda e: self.undo()), ("c", lambda e: self.clear_manual()),
                          ("k", lambda e: self.calibrate()), ("x", lambda e: self.crop_mode_on()),
                          ("v", lambda e: self.uncrop()), ("t", lambda e: self.refresh_stats()),
                          ("f", lambda e: self.fit()), ("z", lambda e: self.zoom100()),
                          ("m", lambda e: self.toggle("show_markers")), ("o", lambda e: self.toggle("show_outlines")),
                          ("i", lambda e: self.toggle("show_ids")), ("r", lambda e: self.rotate_sel(1)),
                          ("w", lambda e: self.rotate_sel(-1)), ("s", lambda e: self.save_proj()),
                          ("l", lambda e: self.load_proj()), ("e", lambda e: self.export_img()),
                          ("F1", lambda e: self.help_dialog())]:
                self.root.bind("<%s>" % k, self._kb(fn))

        def _kb(self, fn):
            """输入框内打字时不触发全局快捷键"""
            def h(e):
                w = None
                try:
                    w = self.root.focus_get()
                except Exception:
                    pass
                if w is not None and w.winfo_class() in (
                        "Entry", "Text", "TEntry", "TCombobox", "Listbox", "Spinbox", "TSpinbox",
                        "TNotebookTab", "Message"):
                    return None
                return fn(e)
            return h

        def _pscroll(self, e):
            self.pcv.yview_scroll(int(-e.delta / 60), "units")

        def chpage(self, d):
            if self.n_pages <= 1 or not self.img_path:
                return
            self.page = (self.page + d) % self.n_pages
            self.open_path(self.img_path)

        # ---------------- 参数面板 ----------------
        def _build_params(self):
            for w in self.pinner.winfo_children():
                w.destroy()
            P = self.P
            R = [0]

            def lab(w, span=3):
                w.grid(row=R[0], column=0, columnspan=span, sticky="w", padx=4)
                R[0] += 1

            def sec(title):
                ttk.Separator(self.pinner).grid(row=R[0], column=0, columnspan=3, sticky="ew", pady=3)
                R[0] += 1
                lab(ttk.Label(self.pinner, text=title, foreground="#0a7d3c",
                              font=("Microsoft YaHei", 9, "bold")))

            def slider(title, key, lo, hi, step, cb, fmt="%g"):
                lab(ttk.Label(self.pinner, text=title))
                var = tk.DoubleVar(value=float(P[key]))

                def commit(_=None):
                    try:
                        v = round(float(var.get()) / step) * step
                    except ValueError:
                        var.set(float(P[key]))
                        return
                    v = min(hi, max(lo, v))
                    var.set(v)
                    P[key] = int(round(v)) if step >= 1 else float(v)
                    cb()

                row = ttk.Frame(self.pinner)
                sc = ttk.Scale(row, from_=lo, to=hi, variable=var, orient="horizontal",
                               command=lambda z: var.set(round(float(z) / step) * step))
                sc.pack(side="left", fill="x", expand=True)
                en = ttk.Entry(row, width=6, textvariable=var, justify="right")
                en.pack(side="left", padx=3)
                en.bind("<Return>", commit)
                sc.bind("<ButtonRelease-1>", commit)
                grid = lambda e=None: row.grid(row=R[0], column=0, columnspan=2, sticky="ew", padx=4)
                grid()
                R[0] += 1
                lb2 = tk.Label(self.pinner, text=fmt % float(P[key]), width=5, anchor="e")
                lb2.grid(row=R[0] - 1, column=2, padx=1)

            def check(title, key, cb):
                var = tk.BooleanVar(value=bool(P[key]))

                def tog(_=None):
                    P[key] = bool(var.get())
                    cb()
                ttk.Checkbutton(self.pinner, text=title, variable=var, command=tog).grid(
                    row=R[0], column=0, columnspan=3, sticky="w", padx=8)
                R[0] += 1

            def combo(title, key, values, cb):
                lab(ttk.Label(self.pinner, text=title))
                var = tk.StringVar(value=str(P[key]))
                c = ttk.Combobox(self.pinner, values=values, textvariable=var, state="readonly", width=18)
                c.grid(row=R[0], column=0, columnspan=3, sticky="w", padx=8)
                c.bind("<<ComboboxSelected>>", lambda e: (P.__setitem__(key, var.get()), cb()))
                R[0] += 1

            self.pinner.columnconfigure(1, weight=1)
            D = lambda: self.redraw()
            AU = lambda: self.autodetect(silent=True)
            RC = lambda: self.recluster()

            sec("显示 / 标记")
            slider("标记点半径 px (所有标记同尺寸)", "marker_r", 2, 26, 1, D)
            slider("标记点不透明度", "marker_alpha", 0.15, 1.0, 0.05, D, "%.2f")
            entry = ttk.Frame(self.pinner)
            ttk.Label(entry, text="标定 nm/px").pack(side="left")
            sv = tk.StringVar(value="%.4f" % float(P["scale"]))
            se = ttk.Entry(entry, width=9, textvariable=sv, justify="right")
            se.pack(side="left", padx=4)

            def commit_scale(_=None):
                try:
                    v = float(sv.get())
                    if v > 0:
                        P["scale"] = v
                        self.autodetect(silent=True)
                except ValueError:
                    sv.set("%.4f" % float(P["scale"]))
            se.bind("<Return>", commit_scale)
            se.bind("<FocusOut>", commit_scale)
            lab(entry)
            check("显示标记点 (M)", "show_markers", D)
            check("显示粒子轮廓 (O)", "show_outlines", D)
            check("显示粒子编号 (I)", "show_ids", D)
            check("自动统计 (关闭则点 [统计] 或按 T 再算, 更流畅)", "auto_stats", lambda: self.refresh())

            sec("分割参数 (改完自动重跑)")
            slider("高斯平滑核 (奇数 px)", "blur_k", 1, 15, 2, AU)
            combo("二值化阈值模式", "thr_mode", ["百分位(推荐)", "Otsu+偏移", "手动 0-255"], AU)
            slider("膜阈值 分位 %", "film_pct", 1, 80, 1, AU)
            slider("种子阈值 分位 %", "core_pct", 5, 99, 1, AU)
            slider("Otsu偏移 / 手动阈值 (灰度)", "thr_offset", -100, 255, 1, AU)
            slider("种子相对膜亮度 +Δ (灰度)", "core_delta", 2, 120, 1, AU)
            slider("种子最小面积 (px)", "min_seed", 1, 400, 1, AU)
            slider("闭运算半径", "close_r", 0, 8, 1, AU)
            slider("开运算半径", "open_r", 0, 6, 1, AU)
            slider("填孔上限 (px)", "hole_max", 0, 2000, 10, AU)
            slider("粒子最小面积 (px)", "min_area", 5, 2000, 5, AU)
            slider("峰最小间距 (px)", "peak_sep", 3, 30, 1, AU)
            slider("峰最小厚度 (px)", "peak_mind", 0.5, 30, 0.5, AU)
            slider("粘连拆分: 面积倍数 ×中位", "split_factor", 1.0, 4.0, 0.1, AU, "%.1f")
            slider("粘连拆分: 最大长径比", "split_max_aspect", 1.2, 5.0, 0.05, AU, "%.2f")
            slider("粘连拆分: 最大实心度", "split_max_sol", 0.5, 1.0, 0.01, AU, "%.2f")
            slider("粘连拆分: 分块最小圆度", "split_min_round", 0.3, 0.95, 0.01, AU, "%.2f")
            slider("去尾开运算半径 (px)", "clean_r", 0, 8, 1, AU)
            slider("去尾残块下限 (px)", "clean_min", 0, 1200, 10, AU)
            slider("碎片并入阈值 (px)", "frag_px", 0, 900, 10, AU)

            sec("聚类参数")
            slider("类别数 K (同步增加类别)", "k", 1, 9, 1,
                   lambda: (self._ensure_k(), RC()))
            lab(ttk.Label(self.pinner, text="参与聚类的特征"))
            fr = ttk.Frame(self.pinner)
            fr.grid(row=R[0], column=0, columnspan=3, sticky="ew", padx=8)
            R[0] += 1
            for j, (key, name, unit) in enumerate(FEATURES):
                var = tk.BooleanVar(value=key in P["feats"])
                ttk.Checkbutton(fr, text=name, variable=var,
                                command=lambda k=key, v=var: self._toggle_feat(k, v.get())).grid(
                    row=j // 2, column=j % 2, sticky="w")
            check("尺寸类特征取 log", "use_log", RC)
            check("z-score 标准化", "use_zscore", RC)
            check("PCA 降到 2 维", "use_pca", RC)
            slider("离群裁剪 σ 倍数 (0=不裁)", "clip_sigma", 0, 6, 0.5, RC, "%.1f")
            slider("kmeans 重启次数", "repeats", 1, 30, 1, RC)
            slider("随机种子", "seed", 0, 50, 1, RC)
            combo("聚类算法", "mode", ["KMeans", "分位数(按等效直径)"], RC)
            ttk.Button(self.pinner, text="应用参数并重新识别 (A)", command=self.autodetect).grid(
                row=R[0], column=0, columnspan=3, sticky="ew", padx=4, pady=5)

        def _toggle_feat(self, key, on):
            fs = list(self.P["feats"])
            if on and key not in fs:
                fs.append(key)
            if (not on) and key in fs:
                fs.remove(key)
            self.P["feats"] = fs or ["d_eq"]
            self.recluster()

        # ---------------- 图像 / 视图 ----------------
        def open_dialog(self):
            p = filedialog.askopenfilename(
                title="选择 SEM 图",
                filetypes=[("SEM 图像", "*.tif *.tiff *.jpg *.jpeg *.png *.bmp"),
                           ("TIFF", "*.tif *.tiff"), ("所有文件", "*.*")])
            if p:
                self.open_path(p)

        def open_path(self, p):
            try:
                page = self.page if p == self.img_path else 0
                gray, rgb, n = load_image(p, page)
            except Exception as e:
                messagebox.showerror("读取失败", "%s\n\n%s" % (e, traceback.format_exc()[-500:]))
                return
            self.img_path, self.n_pages, self.page = p, n, page
            self.gray0, self.rgb0 = gray, rgb
            self.gray, self.rgb = gray, rgb
            self.crop_box = None
            self.parts, self.clusters, self.manual, self.override = [], {}, [], {}
            self.sel_pid = self.sel_manual = None
            self.pglbl.config(text="%d/%d" % (page + 1, n))
            self.root.title("SEM 粒子标注 — %s  %d×%d%s" %
                            (os.path.basename(p), gray.shape[1], gray.shape[0],
                             "  [页 %d/%d]" % (page + 1, n) if n > 1 else ""))
            self.fit()
            self.autodetect()

        def set_region(self, x0, y0, x1, y1):
            x0, y0 = max(0, int(x0)), max(0, int(y0))
            x1, y1 = min(self.gray0.shape[1], int(x1)), min(self.gray0.shape[0], int(y1))
            if x1 - x0 < 20 or y1 - y0 < 20:
                self.status.config(text="裁剪区域过小, 已忽略")
                return
            self.crop_box = (x0, y0, x1, y1)
            self.gray = self.gray0[y0:y1, x0:x1]
            self.rgb = self.rgb0[y0:y1, x0:x1]
            self.parts, self.clusters, self.manual, self.override = [], {}, [], {}
            self.sel_pid = self.sel_manual = None
            self.root.title("SEM 粒子标注 — %s  %d×%d  [已裁剪]" %
                            (os.path.basename(self.img_path or ""), self.gray.shape[1],
                             self.gray.shape[0]))
            self.fit()
            self.autodetect()

        def on_configure(self, e):
            if e.width > 2 and e.height > 2 and (e.width != self.cw or e.height != self.ch):
                self.cw, self.ch = e.width, e.height
                self.redraw()

        def fit(self):
            if self.gray is None:
                return
            self.zoom = min(self.cw / float(self.gray.shape[1]), self.ch / float(self.gray.shape[0]))
            self.cx, self.cy = self.gray.shape[1] / 2.0, self.gray.shape[0] / 2.0
            self.redraw()

        def zoom100(self):
            self.zoom = 1.0
            self.redraw()

        def to_disp(self, ix, iy):
            return ((ix - self.cx) * self.zoom + self.cw / 2.0,
                    (iy - self.cy) * self.zoom + self.ch / 2.0)

        def to_img(self, dx, dy):
            return ((dx - self.cw / 2.0) / self.zoom + self.cx,
                    (dy - self.ch / 2.0) / self.zoom + self.cy)

        def zoom_at(self, dx, dy, factor):
            if self.gray is None:
                return
            ix, iy = self.to_img(dx, dy)
            nz = float(np.clip(self.zoom * factor, 0.05, 60.0))
            factor = nz / self.zoom
            self.zoom = nz
            self.cx = ix + (self.cx - ix) / factor
            self.cy = iy + (self.cy - iy) / factor
            self.redraw()

        def on_wheel(self, e):
            self.zoom_at(e.x, e.y, 1.15 if e.delta > 0 else 1 / 1.15)

        # ---------------- 鼠标 ----------------
        def on_press(self, e):
            if self.gray is None:
                return
            if self.calib_pts is not None or self.crop_mode:
                return
            hit = self.marker_near(*self.to_img(e.x, e.y))
            self.drag = (e.x, e.y, self.cx, self.cy)
            self.dragging = False
            self.move_ref = None
            # 按住标记点拖动 = 移动该标记 (自动点与手工点同样处理); Shift+拖动 = 平移
            if hit and not (getattr(e, "state", 0) & 1):
                self._set_sel(hit)
                self.move_ref = hit

        def _set_sel(self, hit):
            kind, ref = hit
            self.sel_pid = ref if kind == "auto" else None
            self.sel_manual = ref if kind == "manual" else None

        def on_drag(self, e):
            if not self.drag:
                return
            x0, y0, cx0, cy0 = self.drag
            if abs(e.x - x0) + abs(e.y - y0) > 2:
                self.dragging = True
            if self.move_ref:
                ix, iy = self.to_img(e.x, e.y)
                kind, ref = self.move_ref
                if kind == "auto":
                    q = self._part(ref)
                    if q:
                        prev_cls = self.cls_of(ref)
                        self.override[ref] = None
                        self.manual.append(dict(x=ix, y=iy, cls=0 if prev_cls is None else prev_cls,
                                                pid=ref))
                        self.undo_stack.append(("move_auto", ref, "absent" if prev_cls is None else prev_cls,
                                                len(self.manual) - 1))
                        self.move_ref = ("manual", len(self.manual) - 1)
                        self.sel_pid = self.sel_manual = None
                        self.sel_manual = len(self.manual) - 1
                        self.refresh()
                        self.status.config(text="已把粒子 #%d 的标记移到 (%.0f, %.0f)" % (ref, ix, iy))
                        return
                elif ref < len(self.manual):
                    self.manual[ref]["x"], self.manual[ref]["y"] = ix, iy
                    self.redraw()
                    return
            self.cx = cx0 - (e.x - x0) / self.zoom
            self.cy = cy0 - (e.y - y0) / self.zoom
            self.redraw(light=self.dragging)

        def on_release(self, e):
            if self.drag and not self.dragging:
                self.select_at(e.x, e.y)
            self.drag, self.move_ref = None, None
            if self.dragging:
                self.dragging = False
                self.redraw()

        def on_move(self, e):
            ix, iy = self.to_img(e.x, e.y)
            self.mouse_img = (ix, iy)
            if self.gray is None:
                return
            pid = self.pid_at(ix, iy)
            hit = self.marker_near(ix, iy, tol=10.0)
            if pid:
                q = self._part(pid)
                cl = self.cls_of(pid)
                self.status.config(text="粒子 #%d  d_eq %.1f nm  长径比 %.2f  圆度 %.2f  →  %s" %
                                   (pid, q["d_eq"], q["aspect"], q["roundness"],
                                    self.classes[cl]["name"] if cl is not None else "未分类"))
            elif hit and hit[0] == "manual":
                m = self.manual[hit[1]]
                self.status.config(text="手工标记点 #%d → %s  (拖动可移动, 数字键改类, 右键删除)" %
                                   (hit[1] + 1, self.classes[int(m["cls"]) % len(self.classes)]["name"]))
            else:
                self.status.config(text="坐标 (%.0f, %.0f) px   缩放 %.2f×   %.3f nm/px   空白" %
                                   (ix, iy, self.zoom, float(self.P["scale"])))

        def on_double(self, e):
            pid = self.pid_at(*self.to_img(e.x, e.y))
            if pid:
                self.show_detail(pid)

        def on_right(self, e):
            if self.calib_pts is not None:
                self.calib_cancel()
                return
            self.remove_at(self.to_img(e.x, e.y))

        # ---------------- 命中 ----------------
        def pid_at(self, ix, iy):
            if self.lab is None:
                return None
            xi, yi = int(round(ix)), int(round(iy))
            if 0 <= xi < self.lab.shape[1] and 0 <= yi < self.lab.shape[0]:
                v = int(self.lab[yi, xi])
                return v if v > 0 else None
            return None

        def marker_near(self, ix, iy, tol=8.0):
            best, bd = None, max(tol, (float(self.P["marker_r"]) + 4) / max(self.zoom, 1e-6))
            for j, m in enumerate(self.manual):
                d = math.hypot(m["x"] - ix, m["y"] - iy)
                if d <= bd:
                    bd, best = d, ("manual", j)
            for q in self.parts:
                if self.cls_of(q["pid"]) is None:
                    continue
                d = math.hypot(q["cx"] - ix, q["cy"] - iy)
                if d <= bd:
                    bd, best = d, ("auto", q["pid"])
            return best

        def remove_at(self, xy):
            hit = self.marker_near(*xy)
            if hit is None:
                self.status.config(text="右键: 附近没有标记点")
                return
            kind, ref = hit
            if kind == "manual":
                self.undo_stack.append(("del_manual", ref, dict(self.manual[ref])))
                del self.manual[ref]
                self.status.config(text="已删除手工标记点 (U 撤销)")
            else:
                self.undo_stack.append(("override", ref, self.override.get(ref, "absent")))
                self.override[ref] = None
                self.status.config(text="已清除粒子 #%d 的标记 (U 撤销)" % ref)
            if self.sel_pid == ref or self.sel_manual == ref:
                self.sel_pid = self.sel_manual = None
            self.refresh()

        def select_at(self, dx, dy):
            ix, iy = self.to_img(dx, dy)
            hit = self.marker_near(ix, iy, tol=10.0)
            if hit:
                self._set_sel(hit)
            else:
                self._select(self.pid_at(ix, iy))
            self.redraw()

        def _select(self, pid):
            self.sel_pid = pid
            self.sel_manual = None
            self.redraw()

        def show_detail(self, pid):
            q = self._part(pid)
            if not q:
                return
            w = tk.Toplevel(self.root)
            w.title("粒子 #%d 特征" % pid)
            t = tk.Text(w, width=42, height=21, font=("Consolas", 9))
            t.insert("1.0", "\n".join("%-14s %s" % (k, ("%0.2f" % v) if isinstance(v, float) else v)
                                      for k, v in q.items() if k not in ("contour", "simple")))
            t.config(state="disabled")
            t.pack(fill="both", expand=True)

        # ---------------- 识别 / 聚类 ----------------
        def autodetect(self, silent=False):
            if self.gray is None:
                return
            try:
                self.status.config(text="分割与测量中…")
                self.root.update_idletasks()
                self.lab, self.parts, self.clusters, info = detect(self.gray, self.P)
                valid = {q["pid"] for q in self.parts}
                self.override = {k: v for k, v in self.override.items() if k in valid}
                self.refresh()
                self.status.config(text="阈值 %.0f/%.0f | 检出 %d 个粒子 | 粘连拆分 %d 处 | K=%d" %
                                   (info["thr"], info["core_thr"], len(self.parts),
                                    info["n_split"], int(self.P["k"])))
            except Exception as e:
                if silent:
                    self.status.config(text="参数无效: %s" % e)
                else:
                    messagebox.showerror("识别失败", traceback.format_exc()[-1200:])

        def recluster(self):
            if not self.parts:
                self.clusters = {}
                self.refresh()
                return
            try:
                X = build_matrix(self.parts, self.P)
                cl = cluster(X, self.P)
                self.clusters = {q["pid"]: int(cl[i]) for i, q in enumerate(self.parts)}
            except Exception as e:
                self.status.config(text="聚类失败: %s" % e)
                return
            self.refresh()

        def _part(self, pid):
            for q in self.parts:
                if q["pid"] == pid:
                    return q
            return None

        def cls_of(self, pid):
            if pid in self.override:
                v = self.override[pid]
                return None if v is None else int(v) % len(self.classes)
            c = self.clusters.get(pid)
            return None if c is None else int(c) % len(self.classes)

        def _ensure_k(self):
            while len(self.classes) < int(self.P["k"]):
                self._append_class()

        def _append_class(self):
            j = len(self.classes)
            self.classes.append(dict(name="类别%d" % (j + 1), color=PALETTE[j % len(PALETTE)]))

        # ---------------- 绘制 ----------------
        def redraw(self, light=False):
            c = self.canvas
            c.delete("all")
            if self.gray is None:
                return
            x0, y0 = self.to_img(0, 0)
            x1, y1 = self.to_img(self.cw, self.ch)
            ix0, iy0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
            ix1, iy1 = min(self.gray.shape[1], int(math.ceil(x1))), min(self.gray.shape[0], int(math.ceil(y1)))
            if ix1 <= ix0 or iy1 <= iy0:
                return
            im = Image.fromarray(self.rgb[iy0:iy1, ix0:ix1]).resize(
                (max(1, int(round((ix1 - ix0) * self.zoom))), max(1, int(round((iy1 - iy0) * self.zoom)))),
                Image.NEAREST if self.zoom >= 3 else Image.BILINEAR)
            dxf, dyf = self.to_disp(ix0, iy0)
            if not light and self.P["show_markers"]:
                im = self._bake(im, dxf, dyf)
            self.photo = ImageTk.PhotoImage(im)
            c.create_image(dxf, dyf, anchor="nw", image=self.photo, tags="view")
            if light:
                return
            if self.P["show_outlines"]:
                for q in self.parts:
                    if not self._in_view(q["cx"], q["cy"]):
                        continue
                    pts = q["simple"] if self.zoom < 5 else q["contour"]
                    xy = [v for a, b in pts for v in self.to_disp(float(a), float(b))]
                    if len(xy) < 6:
                        continue
                    c.create_polygon(xy, outline=self._color(self.cls_of(q["pid"])), fill="",
                                     width=3 if self.sel_pid == q["pid"] else 1, tags="line")
            if self.P["show_ids"] and self.P["show_markers"]:
                for q in self.parts:
                    if self.cls_of(q["pid"]) is None or not self._in_view(q["cx"], q["cy"]):
                        continue
                    px, py = self.to_disp(q["cx"], q["cy"])
                    c.create_text(px + self.P["marker_r"] + 9, py, text=str(q["pid"]),
                                  fill="#ffffff", font=("Arial", 8), tags="mk")
            self._sel_ring()
            self._scalebar()

        def _bake(self, im, ox, oy):
            """把标记点按不透明度合成进视图 (手工点与自动点外观完全一致)"""
            r = float(self.P["marker_r"])
            a = int(round(255 * min(1.0, max(0.05, float(self.P["marker_alpha"])))))
            ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
            dr = ImageDraw.Draw(ov)
            pts = [(q["cx"], q["cy"], self.cls_of(q["pid"])) for q in self.parts
                   if self.cls_of(q["pid"]) is not None and self._in_view(q["cx"], q["cy"])]
            pts += [(m["x"], m["y"], int(m["cls"])) for m in self.manual if self._in_view(m["x"], m["y"])]
            for ix, iy, cl in pts:
                px, py = self.to_disp(ix, iy)
                sx, sy = px - ox, py - oy
                col = hex2rgb(cls_color(cl, self.classes)) + (a,)
                dr.ellipse([sx - r, sy - r, sx + r, sy + r], fill=col, outline=(0, 0, 0, 255))
            out = im.convert("RGBA")
            out.alpha_composite(ov)
            return out.convert("RGB")

        def _sel_ring(self):
            """选中高亮: 粒子轮廓已加粗, 这里再套一个白圈"""
            pos = None
            if self.sel_pid is not None:
                q = self._part(self.sel_pid)
                if q:
                    pos = self.to_disp(q["cx"], q["cy"])
            elif self.sel_manual is not None and self.sel_manual < len(self.manual):
                m = self.manual[self.sel_manual]
                pos = self.to_disp(m["x"], m["y"])
            if pos is None or not self.P["show_markers"]:
                return
            r = float(self.P["marker_r"]) + 3
            self.canvas.create_oval(pos[0] - r, pos[1] - r, pos[0] + r, pos[1] + r,
                                    outline="#ffffff", width=2, tags="sel")

        def _color(self, cl):
            return cls_color(cl, self.classes)

        def _in_view(self, ix, iy):
            x0, y0 = self.to_img(0, 0)
            x1, y1 = self.to_img(self.cw, self.ch)
            return (x0 - 40 <= ix <= x1 + 40) and (y0 - 40 <= iy <= y1 + 40)

        def _scalebar(self):
            nm = None
            for cand in (500, 1000, 2000, 200, 100, 50, 20, 10, 5):
                px = cand / float(self.P["scale"]) * self.zoom
                if 55 <= px <= self.cw * 0.55:
                    nm, npx = cand, px
                    break
            if nm is None:
                return
            x1 = self.cw - 16
            x0 = x1 - npx
            y = self.ch - 20
            cv = self.canvas
            cv.create_rectangle(x0 - 12, y - 26, x1 + 12, y + 12, fill="#000000", outline="",
                                stipple="gray50")
            cv.create_line(x0, y, x1, y, fill="#ffffff", width=4)
            cv.create_line(x0, y - 7, x0, y + 7, fill="#ffffff", width=2)
            cv.create_line(x1, y - 7, x1, y + 7, fill="#ffffff", width=2)
            txt = "%.1f µm" % (nm / 1000.0) if nm >= 1000 else "%d nm" % nm
            cv.create_text((x0 + x1) / 2, y - 15, text=txt, fill="#ffffff",
                           font=("Microsoft YaHei", 9, "bold"))

        # ---------------- 统计 / 类别 ----------------
        def refresh(self):
            """重绘 + 类别计数; 统计面板按 auto_stats 决定是否即时计算"""
            self.redraw()
            self._legend()
            if self.P["auto_stats"]:
                self.refresh_stats()
            else:
                self.stats_dirty = True
                self.stats.config(state="normal")
                self.stats.delete("1.0", "end")
                self.stats.insert("1.0", "统计已暂停 (提速模式)\n\n点工具栏 [统计] 或按 T 计算\n"
                                         "也可在左侧勾选 自动统计 恢复实时计算")
                self.stats.config(state="disabled")

        def refresh_stats(self):
            t0 = time.time()
            lines, self.stat_rows = summarize(self.parts, self.cls_of, self.classes, self.manual)
            self.stats.config(state="normal")
            self.stats.delete("1.0", "end")
            self.stats.insert("1.0", "\n".join(lines))
            self.stats.config(state="disabled")
            self.stats_dirty = False
            self.status.config(text="统计完成 (%d 粒子, %.2f s)" % (len(self.parts), time.time() - t0))

        def _legend(self):
            for w in self.clsf.winfo_children():
                w.destroy()
            cnt = {}
            for q in self.parts:
                cl = self.cls_of(q["pid"])
                if cl is not None:
                    cnt[cl % len(self.classes)] = cnt.get(cl % len(self.classes), 0) + 1
            for m in self.manual:
                k = int(m["cls"]) % len(self.classes)
                cnt[k] = cnt.get(k, 0) + 1
            for i, cc in enumerate(self.classes):
                row = ttk.Frame(self.clsf)
                row.pack(fill="x", pady=1)
                sw = tk.Canvas(row, width=17, height=17, highlightthickness=1, bg=cc["color"])
                sw.pack(side="left", padx=3)
                sw.bind("<Button-1>", lambda e, x=i: self.color_class(x))
                ttk.Label(row, text="%d: %s" % (i + 1, cc["name"])).pack(side="left", padx=2)
                ttk.Label(row, text="%d" % cnt.get(i, 0), foreground="#06c").pack(side="left", padx=4)
                ttk.Button(row, text="名", width=3, command=lambda x=i: self.rename_class(x)).pack(side="right")
                ttk.Button(row, text="×", width=3, command=lambda x=i: self.del_class(x)).pack(side="right")
            ttk.Button(self.clsf, text="＋ 添加标记类别", command=lambda: self.add_class()).pack(anchor="w", pady=3)

        def add_class(self, n=1):
            for _ in range(max(1, int(n))):
                self._append_class()
            self.refresh()

        def del_class(self, i):
            if len(self.classes) <= 1:
                return
            if not messagebox.askyesno("删除类别", "删除类别 %d (%s)? 原属该类的粒子会并入相邻类别。"
                                       % (i + 1, self.classes[i]["name"])):
                return
            self.classes.pop(i)
            def fix(v):
                if v is None:
                    return None
                v = int(v)
                return v - 1 if v >= i else v
            self.override = {k: (None if v is None else max(0, fix(v))) for k, v in self.override.items()}
            self.manual = [dict(m, cls=max(0, fix(int(m["cls"])))) for m in self.manual
                           if int(m["cls"]) != i]
            self.P["k"] = max(1, int(self.P["k"]) - 1)
            self._build_params()
            self.refresh()

        def rename_class(self, i):
            v = simpledialog.askstring("重命名类别", "类别 %d 名称:" % (i + 1),
                                       initialvalue=self.classes[i]["name"], parent=self.root)
            if v:
                self.classes[i]["name"] = v.strip()
                self.refresh()

        def color_class(self, i):
            col = colorchooser.askcolor(color=self.classes[i]["color"], parent=self.root)
            if col and col[1]:
                self.classes[i]["color"] = col[1]
                self.refresh()

        def auto_name(self):
            acc = {}
            for q in self.parts:
                cl = self.cls_of(q["pid"])
                if cl is not None:
                    acc.setdefault(cl % len(self.classes), []).append(q)
            if not acc:
                return
            feats = self.P["feats"]
            cents = [[float(np.mean([q[k] for q in acc[i]])) for k in feats] for i in sorted(acc)]
            names = suggest_shape(cents, feats)
            for j, i in enumerate(sorted(acc)):
                if i < len(self.classes):
                    self.classes[i]["name"] = names[j]
            self.refresh()
            self.status.config(text="自动命名: " + ", ".join(names))

        # ---------------- 交互动作 ----------------
        def key_digit(self, n):
            if self.gray is None:
                return
            i = int(n) - 1
            while len(self.classes) <= i:
                self._append_class()
            ix, iy = self.mouse_img
            pid = self.pid_at(ix, iy)
            hit = self.marker_near(ix, iy, tol=10.0)
            if pid is None and hit and hit[0] == "auto":
                pid = hit[1]
            if pid is None and hit and hit[0] == "manual":
                j = hit[1]
                self.undo_stack.append(("manual_cls", j, int(self.manual[j]["cls"])))
                self.manual[j]["cls"] = i
                self.sel_manual = j
                self.status.config(text="手工标记点 #%d → 类别 %d (%s)" %
                                   (j + 1, n, self.classes[i]["name"]))
            elif pid:
                self.undo_stack.append(("override", pid, self.override.get(pid, "absent")))
                self.override[pid] = i
                self.status.config(text="粒子 #%d → 类别 %d (%s)" % (pid, n, self.classes[i]["name"]))
            else:
                self.undo_stack.append(("add_manual", len(self.manual)))
                self.manual.append(dict(x=ix, y=iy, cls=i))
                self.status.config(text="添加手工标记点 类别%d (%s) @ (%.0f, %.0f)" %
                                   (n, self.classes[i]["name"], ix, iy))
            self.refresh()

        def key_delete(self):
            self.remove_at(self.mouse_img)

        def rotate_sel(self, d):
            if self.sel_manual is not None and self.sel_manual < len(self.manual):
                m = self.manual[self.sel_manual]
                self.undo_stack.append(("manual_cls", self.sel_manual, int(m["cls"])))
                m["cls"] = (int(m["cls"]) + d) % len(self.classes)
                self.status.config(text="手工标记点 → 类别 %d (%s)" %
                                   (m["cls"] + 1, self.classes[m["cls"]]["name"]))
                self.refresh()
                return
            if self.sel_pid is None:
                self.status.config(text="先点选一个标记点, 再用 R/W 切换类别")
                return
            cur = self.cls_of(self.sel_pid)
            self.override[self.sel_pid] = (0 if cur is None else cur) + d
            self.refresh()

        def nudge_r(self, dd):
            self.P["marker_r"] = int(np.clip(int(self.P["marker_r"]) + dd, 2, 26))
            self.redraw()
            self.status.config(text="标记点半径 = %d px (所有标记同尺寸)" % self.P["marker_r"])

        def toggle(self, key):
            self.P[key] = not self.P[key]
            self._build_params()
            self.redraw()

        def clear_manual(self):
            self.manual, self.override, self.undo_stack = [], {}, []
            self.sel_pid = self.sel_manual = None
            self.refresh()
            self.status.config(text="已清空手工标记点与全部改判")

        def undo(self):
            if not self.undo_stack:
                self.status.config(text="没有可撤销的操作")
                return
            op = self.undo_stack.pop()
            if op[0] == "add_manual":
                if len(self.manual) > op[1]:
                    del self.manual[op[1]]
            elif op[0] == "del_manual":
                self.manual.insert(min(len(self.manual), op[1]), op[2])
            elif op[0] == "override":
                if op[2] == "absent":
                    self.override.pop(op[1], None)
                else:
                    self.override[op[1]] = op[2]
            elif op[0] == "move_auto":
                if op[3] < len(self.manual):
                    del self.manual[op[3]]
                if op[2] == "absent":
                    self.override.pop(op[1], None)
                else:
                    self.override[op[1]] = op[2]
            elif op[0] == "manual_cls":
                if op[1] < len(self.manual):
                    self.manual[op[1]]["cls"] = op[2]
            self.refresh()
            self.status.config(text="已撤销")

        # ---------------- 定标 / 裁剪 ----------------
        def calibrate(self):
            if self.gray is None:
                return
            self.calib_pts = []
            self.canvas.unbind("<ButtonPress-1>")
            self.canvas.unbind("<B1-Motion>")
            self.canvas.unbind("<ButtonRelease-1>")
            self.canvas.bind("<ButtonPress-1>", self._calib_click)
            self.status.config(text="定标: 点击标尺一端 → 另一端 (右键取消)")

        def _calib_click(self, e):
            ix, iy = self.to_img(e.x, e.y)
            self.calib_pts.append((ix, iy))
            self.canvas.create_oval(e.x - 4, e.y - 4, e.x + 4, e.y + 4, outline="#ffff00", width=2,
                                    tags="tool")
            if len(self.calib_pts) == 1:
                self.status.config(text="定标: 再点击标尺另一端")
                return
            a, b = self.calib_pts
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            v = simpledialog.askfloat("标尺定标", "这两点之间 = 多少 nm?  (%.1f px)" % d,
                                      initialvalue=500, parent=self.root)
            if v and d > 0:
                self.P["scale"] = float(v) / d
                self.status.config(text="定标完成: %.3f nm/px" % self.P["scale"])
                self.autodetect(silent=True)
            self.calib_cancel()

        def calib_cancel(self):
            self.calib_pts = None
            self.canvas.unbind("<ButtonPress-1>")
            self.canvas.bind("<ButtonPress-1>", self.on_press)
            self.canvas.bind("<B1-Motion>", self.on_drag)
            self.canvas.bind("<ButtonRelease-1>", self.on_release)
            self.redraw()
            return "break"

        def crop_mode_on(self):
            if self.gray is None:
                return
            self.crop_mode = True
            self.status.config(text="裁剪: 按住左键拖出矩形, 松开即裁 (右键取消)")
            self.canvas.unbind("<ButtonPress-1>")
            self.canvas.unbind("<B1-Motion>")
            self.canvas.unbind("<ButtonRelease-1>")
            self.canvas.bind("<ButtonPress-1>", self._crop_press)
            self.canvas.bind("<B1-Motion>", self._crop_drag)
            self.canvas.bind("<ButtonRelease-1>", self._crop_release)

        def _crop_press(self, e):
            self._crop_a = (e.x, e.y)
            self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="#ffff00", width=2, tags="tool")

        def _crop_drag(self, e):
            self.canvas.delete("tool")
            self.canvas.create_rectangle(self._crop_a[0], self._crop_a[1], e.x, e.y,
                                         outline="#ffff00", width=2, tags="tool")

        def _crop_release(self, e):
            x0, y0 = self.to_img(*self._crop_a)
            x1, y1 = self.to_img(e.x, e.y)
            self.crop_cancel()
            bx0, bx1 = sorted([int(round(x0)), int(round(x1))])
            by0, by1 = sorted([int(round(y0)), int(round(y1))])
            bx0, by0 = max(0, bx0), max(0, by0)
            bx1 = min(self.gray0.shape[1], bx1)
            by1 = min(self.gray0.shape[0], by1)
            if bx1 - bx0 < 20 or by1 - by0 < 20:
                self.status.config(text="裁剪框太小, 已取消")
                return
            self.set_region(bx0, by0, bx1, by1)

        def crop_cancel(self, _=None):
            self.crop_mode = False
            self.canvas.unbind("<ButtonPress-1>")
            self.canvas.unbind("<B1-Motion>")
            self.canvas.unbind("<ButtonRelease-1>")
            self.canvas.bind("<ButtonPress-1>", self.on_press)
            self.canvas.bind("<B1-Motion>", self.on_drag)
            self.canvas.bind("<ButtonRelease-1>", self.on_release)
            self.redraw()
            return "break"

        def uncrop(self):
            if self.gray0 is None or self.crop_box is None:
                self.status.config(text="当前已是全图")
                return
            self.set_region(0, 0, self.gray0.shape[1], self.gray0.shape[0])
            self.crop_box = None
            self.root.title("SEM 粒子标注 — %s  %d×%d" %
                            (os.path.basename(self.img_path), self.gray.shape[1], self.gray.shape[0]))

        # ---------------- 文件 ----------------
        def save_proj(self):
            if not self.img_path:
                return
            p = filedialog.asksaveasfilename(defaultextension=".json", initialfile="project.json",
                                             filetypes=[("标注工程", "*.json")])
            if not p:
                return
            data = dict(image=self.img_path, page=self.page, params=self.P, classes=self.classes,
                        manual=self.manual, override={str(k): v for k, v in self.override.items()},
                        crop=list(self.crop_box) if self.crop_box else None)
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=1)
            self.status.config(text="工程已保存: " + p)

        def load_proj(self):
            p = filedialog.askopenfilename(filetypes=[("标注工程", "*.json"), ("所有文件", "*.*")])
            if not p:
                return
            try:
                d = json.load(open(p, encoding="utf-8"))
            except Exception as e:
                messagebox.showerror("载入失败", str(e))
                return
            src = dict(d.get("params", {}))
            for k in self.P:
                if k in src:
                    self.P[k] = src[k]
            self.P["feats"] = list(src.get("feats", self.P["feats"]))
            self.classes = d.get("classes", self.classes)
            self.manual = d.get("manual", [])
            self.override = {int(k): v for k, v in d.get("override", {}).items()}
            self._build_params()
            img = d.get("image")
            if img and os.path.exists(img):
                self.page = d.get("page", 0)
                self.open_path(img)
                if d.get("crop"):
                    self.set_region(*d["crop"])
            else:
                self.refresh()
            self.status.config(text="工程已载入: " + p)

        def _row_data(self):
            cols = ["pid", "类别号", "类别名", "来源", "面积_px", "d_eq_nm", "长轴_nm", "短轴_nm",
                    "矩形长边_nm", "矩形短边_nm", "周长_nm", "长径比", "Feret长径比", "圆度",
                    "实心度", "矩形填充率", "顶点数", "平均灰度", "边界截断"]
            rows = []
            for q in self.parts:
                cl = self.cls_of(q["pid"])
                rows.append([q["pid"], "" if cl is None else cl,
                             "" if cl is None else self.classes[cl]["name"],
                             "手工改判" if q["pid"] in self.override else "自动聚类",
                             q["area_px"], q["d_eq"], q["major"], q["minor"], q["rect_long"],
                             q["rect_short"], q["perimeter"], q["aspect"], q["aspect_feret"],
                             q["roundness"], q["solidity"], q["extent"], q["vertices"],
                             q["mean_gray"], "是" if q["border"] else "否"])
            for j, m in enumerate(self.manual):
                cl = int(m["cls"]) % len(self.classes)
                rows.append(["M%d" % (j + 1), cl, self.classes[cl]["name"], "手工标记",
                             "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""])
            return cols, rows

        def export_rows(self):
            if not self.parts and not self.manual:
                messagebox.showinfo("导出", "尚无数据")
                return
            p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="particles.csv",
                                             filetypes=[("CSV", "*.csv")])
            if not p:
                return
            cols, rows = self._row_data()
            with open(p, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(cols)
                for r in rows:
                    w.writerow(["%.3f" % v if isinstance(v, float) else v for v in r])
            self.status.config(text="逐粒 CSV 已导出: " + p)

        def export_csv(self):
            if not self.parts and not self.manual:
                messagebox.showinfo("导出", "尚无数据")
                return
            p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="stats.csv",
                                             filetypes=[("CSV", "*.csv")])
            if not p:
                return
            acc = {}
            for q in self.parts:
                cl = self.cls_of(q["pid"])
                if cl is not None:
                    acc.setdefault(cl % len(self.classes), []).append(q)
            for m in self.manual:
                acc.setdefault(int(m["cls"]) % len(self.classes), []).append(None)
            tot = max(1, sum(len(v) for v in acc.values()))
            with open(p, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(["类别", "N", "占比%", "d_eq均值_nm", "d_eq标准差", "d_eq中位数",
                            "d_eq_P5", "d_eq_P95", "长轴均值_nm", "短轴均值_nm", "长径比均值", "圆度均值"])
                for cl in sorted(acc):
                    v = [q for q in acc[cl] if q]
                    nm = self.classes[cl]["name"]
                    if not v:
                        w.writerow([nm, len(acc[cl]), "%.1f" % (100.0 * len(acc[cl]) / tot)] + [""] * 9)
                        continue
                    de = np.array([q["d_eq"] for q in v], float)
                    w.writerow([nm, len(acc[cl]), "%.1f" % (100.0 * len(acc[cl]) / tot)] +
                               ["%.2f" % x for x in (de.mean(), de.std(), np.median(de),
                                                     np.percentile(de, 5), np.percentile(de, 95),
                                                     np.mean([q["major"] for q in v]),
                                                     np.mean([q["minor"] for q in v]),
                                                     np.mean([q["aspect"] for q in v]),
                                                     np.mean([q["roundness"] for q in v]))])
            self.status.config(text="统计 CSV 已导出: " + p)

        def export_img(self):
            if self.gray is None:
                return
            p = filedialog.asksaveasfilename(defaultextension=".png", initialfile="annotated.png",
                                             filetypes=[("PNG", "*.png"), ("TIFF", "*.tif *.tiff"),
                                                        ("JPEG", "*.jpg")])
            if not p:
                return
            try:
                out = render_annotated(self.rgb, self.parts, self.manual, self.cls_of, self.classes,
                                       self.P, float(self.P["marker_r"]))
                if os.path.splitext(p)[1].lower() in (".tif", ".tiff"):
                    Image.fromarray(out).save(p)
                else:
                    cv2.imwrite(p, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
                self.status.config(text="标注图已导出: " + p)
            except Exception:
                messagebox.showerror("导出失败", traceback.format_exc()[-800:])

        def help_dialog(self):
            w = tk.Toplevel(self.root)
            w.title("帮助 / 快捷键 / 可调参数")
            t = tk.Text(w, width=100, height=42, font=("Microsoft YaHei", 9))
            t.insert("1.0", HELP)
            t.config(state="disabled")
            t.pack(fill="both", expand=True)

    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except Exception:
        pass
    app = App(root, path)
    if smoke:
        def step():
            import tempfile
            from tkinter import filedialog
            log = []
            try:
                app.P["k"] = 5
                app._ensure_k()
                app.recluster()
                log.append("K=5 重聚类 ok")
                app.mouse_img = (app.parts[5]["cx"], app.parts[5]["cy"])
                app.key_digit(2)
                log.append("键2 改判 ok")
                app.mouse_img = (4.0, 4.0)
                app.key_digit(5)
                log.append("键5 新增类别+手工点 ok (类数 %d)" % len(app.classes))
                app.key_delete()
                log.append("Delete 删除 ok")
                app.undo()
                log.append("撤销 ok (手工点 %d)" % len(app.manual))
                from types import SimpleNamespace
                q = app.parts[7]
                app._select(q["pid"])
                app.drag = (100.0, 100.0, app.cx, app.cy)
                app.move_ref = ("auto", q["pid"])
                app.on_drag(SimpleNamespace(x=150.0, y=140.0))
                app.on_release(SimpleNamespace(x=150.0, y=140.0))
                if len(app.manual) < 1:
                    raise RuntimeError("拖拽移动未生成手工点")
                log.append("拖拽移动标记 ok (手工点 %d)" % len(app.manual))
                mj = len(app.manual) - 1
                nx, ny = app.to_disp(app.manual[mj]["x"] + 12, app.manual[mj]["y"] + 12)
                app.drag = (nx - 40.0, ny - 40.0, app.cx, app.cy)
                app.move_ref = ("manual", mj)
                x0, y0 = app.manual[mj]["x"], app.manual[mj]["y"]
                app.on_drag(SimpleNamespace(x=nx, y=ny))
                app.on_release(SimpleNamespace(x=nx, y=ny))
                if (app.manual[mj]["x"], app.manual[mj]["y"]) == (x0, y0):
                    raise RuntimeError("手工点拖动未生效")
                log.append("手工点再拖动 ok")
                app.sel_manual = mj
                c0 = app.manual[mj]["cls"]
                app.rotate_sel(1)
                app.rotate_sel(-1)
                if app.manual[mj]["cls"] != c0:
                    raise RuntimeError("手工点换类未复位")
                log.append("手工点换类 ok (cls=%d)" % c0)
                app.P["auto_stats"] = False
                app.refresh()
                if not app.stats_dirty:
                    raise RuntimeError("提速模式下不应实时统计")
                app.refresh_stats()
                txt = app.stats.get("1.0", "end")
                if "类" not in txt or app.stats_dirty:
                    raise RuntimeError("[统计] 按钮未产出统计结果")
                log.append("按需统计 ok (%d 行)" % len(txt.splitlines()))
                app.P["show_markers"] = True
                app.P["marker_alpha"] = 1.0
                solid = render_annotated(app.rgb, app.parts, app.manual, app.cls_of, app.classes, app.P)
                app.P["marker_alpha"] = 0.4
                trans = render_annotated(app.rgb, app.parts, app.manual, app.cls_of, app.classes, app.P)
                app.P["marker_alpha"] = 1.0
                dmask = np.abs(solid.astype(int) - trans.astype(int)).sum(-1)
                hh, ww = app.rgb.shape[:2]
                PAD = 14  # render_annotated: 原图位于 canvas[PAD:PAD+hh, :ww]
                base = dmask[PAD:PAD + hh, :ww]
                ndot = int((base > 20).sum())
                covered = 100.0 * ndot / max(1, base.size)
                far = np.ones(base.shape, bool)
                mk = np.zeros(base.shape, np.uint8)
                dpts = [(int(q["cx"]), int(q["cy"])) for q in app.parts
                        if app.cls_of(q["pid"]) is not None]
                dpts += [(int(m["x"]), int(m["y"])) for m in app.manual]
                for px, py in dpts:
                    cv2.circle(mk, (px, py), int(app.P["marker_r"]) + 8, 255, -1)
                far = mk == 0
                off_dot = int((base[far] > 20).sum())
                if ndot < 500 or off_dot > 0:
                    raise RuntimeError("标记透明度未生效: 标记处 %d px, 标记外 %d px" % (ndot, off_dot))
                log.append("真透明标记 ok (%.1f%% 像素被半透明标记改变, 标记外 0)" % covered)
                while app.undo_stack and app.undo_stack[-1][0] != "move_auto":
                    app.undo_stack.pop()
                app.undo()
                if len(app.manual) != mj:
                    raise RuntimeError("撤销移动后手工点未回退")
                log.append("撤销移动标记 ok")
                app.sel_pid = app.parts[3]["pid"]
                app.rotate_sel(1)
                app.rotate_sel(-1)
                app.nudge_r(4)
                app.nudge_r(-4)
                app.toggle("show_ids")
                app.toggle("show_ids")
                log.append("R/W 换类 + 半径 + 显隐 ok")
                app.P["thr_mode"] = "Otsu+偏移"
                app.autodetect(silent=True)
                log.append("Otsu 模式 ok (n=%d)" % len(app.parts))
                app.P["thr_mode"] = "百分位(推荐)"
                app.autodetect(silent=True)
                app.set_region(20, 20, 260, 200)
                log.append("裁剪 ok (n=%d)" % len(app.parts))
                app.uncrop()
                log.append("恢复全图 ok (n=%d)" % len(app.parts))
                app.auto_name()
                log.append("自动命名 ok: " + ",".join(c["name"] for c in app.classes))
                d = tempfile.mkdtemp()
                filedialog.asksaveasfilename = lambda **kw: os.path.join(
                    d, "smoke_" + kw.get("initialfile", "out").split(".")[0] + kw.get("defaultextension", ""))
                filedialog.askopenfilename = lambda **kw: os.path.join(d, "smoke_project.json")
                app.export_img()
                app.export_csv()
                app.export_rows()
                app.save_proj()
                app.load_proj()
                log.append("导出+载入 ok: " + ", ".join(sorted(os.listdir(d))))
                print("[SMOKE PASS] " + " | ".join(log))
            except Exception:
                print("[SMOKE FAIL] " + " | ".join(log) + "\n" + traceback.format_exc()[-1500:])
            root.after(300, root.destroy)
        root.after(1500, step)
    if autoclose:
        root.after(int(autoclose * 1000), root.destroy)
    root.mainloop()


# ============================================================================
def selftest(path, out_prefix=None):
    gray, rgb, n = load_image(path)
    print("图像 %d×%d, TIFF 页数 %d" % (gray.shape[1], gray.shape[0], n))
    P = dict(PARAMS)
    lab, parts, clusters, info = detect(gray, P)
    classes = [dict(name=a, color=b) for a, b in DEFAULT_CLASSES]
    print("膜阈值 %.0f, 种子阈值 %.0f, 检出 %d 粒子, 粘连拆分 %d 处" %
          (info["thr"], info["core_thr"], len(parts), info["n_split"]))
    ks = sorted(set(clusters.values()))
    cents = [[float(np.mean([q[k] for q in parts if clusters[q["pid"]] == i])) for k in P["feats"]]
             for i in ks]
    names = suggest_shape(cents, P["feats"])
    for j, i in enumerate(ks):
        if i < len(classes):
            classes[i]["name"] = names[j]
    print("自动命名:", names)
    lines, _ = summarize(parts, lambda pid: clusters.get(pid), classes)
    print("\n".join(lines))
    if out_prefix:
        out = render_annotated(rgb, parts, [], lambda pid: clusters.get(pid), classes, P)
        Image.fromarray(out).save(out_prefix + "_annotated.png")
        print("已写出 %s_annotated.png" % out_prefix)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SEM 金纳米粒子形状识别与标注聚类工具")
    ap.add_argument("image", nargs="?", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--autoclose", type=float, default=0)
    ap.add_argument("--smoke", action="store_true", help="打开界面并自动跑一遍交互自检")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    src = a.image or os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample.jpg")
    if a.selftest:
        selftest(src, a.out)
    else:
        run_gui(src if os.path.exists(src) else None, a.autoclose, a.smoke)
