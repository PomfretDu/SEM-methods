#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SEM 金纳米粒子 边长手工测量工具
================================
定位: 在 SEM 图上"手动"量边 —— 画线段、拖端点、端点互连成折线/多边形、批量统计。
      (自动分割计数请用同项目 sem_annotator.py, 两者互不影响)

输入   : TIFF(16bit / 多页 / 分辨率元数据) / JPG / PNG / BMP
标定   : ① 自动识别比例尺(实心条 or 刻度尺, 含刻线间距)  ② 读 TIFF 分辨率标签
         ③ 两点定标 K   ④ 直接输入 nm/px       —— 状态栏实时显示 1 px = ? nm
标注   : 线段工具(两击或拖拽成一条) / 折线工具(连点成链, 点回首点闭合成多边形)
         端点自动吸附共享: 两边共用端点即连成多边, 拖该端点整条链一起动
         端点可任意挪动; Alt+拖端点断开共享; 带对角线的多面图形会自动拆出各个"面"
         选中闭合形状可拖上方 ↻ 圆柄任意角度旋转; 拖边界绕质心等比缩放, 拖内部平移
显示   : 滚轮以光标为中心缩放, 拖拽平移, 亮度/对比度仅影响观察不改数据
         边线宽度与透明度可调(滑杆 + [ ] 与 , . )
统计   : 逐边长度; 逐形状边数/总长; 逐面周长/面积/内角; 总体 N/均值/σ/中位/极值/P5/P95;
         按类别分组; 长度直方图; CSV(3 个) / 标注图(PNG/TIFF) / 工程 JSON
运行   : python sem_measure.py [图片路径] [--page n] [--nm 3.106]
         python sem_measure.py --selftest          # 无界面自检
         python sem_measure.py --autoclose 4 图片  # GUI 冒烟测试
快捷键 : 程序内按 F1
"""
import os
import sys
import csv
import json
import math
import argparse
import traceback
from collections import defaultdict, Counter

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageTk
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None

# ============================================================================
# 1. 配置
# ============================================================================
APP = "SEM 边长测量"
VERSION = "1.1"
CLASSES = [
    ("未分类",   "#f1c40f"),
    ("轮廓边",   "#00c8ff"),
    ("晶面台阶", "#2ca02c"),
    ("孪晶界",   "#c864dc"),
    ("颈接团聚", "#ff8c00"),
    ("参考边",   "#d62728"),
]
PALETTE = [c[1] for c in CLASSES]
DEFAULT_CLASSES = [c[0] for c in CLASSES]
POLY_PRESETS = [
    ("正方形 (90×4)", (90, 90, 90, 90)),
    ("正三角形 (60×3)", (60, 60, 60)),
    ("正六边形 (120×6)", (120,) * 6),
    ("四边形 90/63.5/143/63.5", (90, 63.5, 143, 63.5)),
    ("自定义内角 (逗号分隔)", None),
]
STYLE = dict(
    lw=2.5, alpha=0.9, vtx_r=4.5, snap_px=9.0,
    show_len=True, show_vtx=True, show_ang=True, show_idx=True,
    show_grid=False, show_scalebar=True, bright=0, contrast=1.0,
    unit="nm", pending_cls=0,
)
NM_PRESETS = ["3.106", "1", "2", "5", "10", "50"]
HIST_BINS = 14
ZMIN, ZMAX = 0.02, 60.0


def describe(vals):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    n = int(a.size)
    if n == 0:
        return dict(N=0, mean=0.0, sd=0.0, med=0.0, mn=0.0, mx=0.0, p5=0.0, p95=0.0)
    return dict(N=n, mean=float(a.mean()), sd=float(a.std(ddof=1)) if n > 1 else 0.0,
                med=float(np.median(a)), mn=float(a.min()), mx=float(a.max()),
                p5=float(np.percentile(a, 5)), p95=float(np.percentile(a, 95)))


# ============================================================================
# 2. 图像读入
# ============================================================================
def _to_u8(a):
    a = np.asarray(a)
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.bool_:
        return a.astype(np.uint8) * 255
    f = a.astype(np.float32)
    lo, hi = float(np.percentile(f, 0.5)), float(np.percentile(f, 99.5))
    if hi - lo < 1e-6:
        hi = lo + 1.0
    return np.clip((f - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def tiff_scale(im):
    """由 TIFF XResolution/YResolution 推 nm/px。"""
    tags = getattr(im, "tag_v2", None) or getattr(im, "tag", None)
    if not tags:
        return None

    def gv(k):
        try:
            v = tags[k]
        except Exception:
            return None
        if isinstance(v, (tuple, list)) and len(v) == 2 and v[1]:
            return float(v[0]) / float(v[1])
        try:
            return float(v)
        except Exception:
            return None

    resx, resy, unit = gv(282), gv(283), int(gv(296) or 2)
    if not resx or not resy or resx <= 0:
        return None
    nm_per_unit = {1: None, 2: 25400000.0, 3: 1000000.0}.get(unit)
    if not nm_per_unit:
        return None
    v = nm_per_unit / ((resx + resy) / 2.0)
    return v if 1e-4 <= v <= 2e5 else None      # 排除 1px/inch 之类的占位分辨率


def load_page(path, page=0):
    im = Image.open(path)
    n = int(getattr(im, "n_frames", 1) or 1)
    page = max(0, min(int(page), n - 1))
    try:
        im.seek(page)
    except Exception:
        pass
    mode = im.mode
    scale = tiff_scale(im) if str(path).lower().endswith((".tif", ".tiff")) else None
    note = "%s %dx%d %s" % (mode, im.width, im.height, ("共%d页" % n) if n > 1 else "单页")
    if scale:
        note += " 元数据%.4fnm/px" % scale
    raw = np.asarray(im)
    if mode in ("RGB", "RGBA", "P"):
        rgb = _to_u8(np.asarray(im.convert("RGB"), dtype=np.uint8))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        color = rgb
    else:
        gray = _to_u8(raw)
        color = None
        if mode in ("I", "F"):
            note += " 已按分位拉伸"
    return dict(gray=gray, color=color, n_frames=n, page=page, scale=scale,
                note=note, w=im.width, h=im.height)


# ============================================================================
# 3. 比例尺自动识别
# ============================================================================
def detect_scale_bars(gray, min_frac=0.035, max_frac=0.80):
    """找"又长又扁的高亮条"。solid=实心条(整条可量), ruler=带刻线标尺(给出每格间距)。"""
    gray = np.asarray(gray)
    H, W = gray.shape[:2]
    thr = max(190.0, float(np.percentile(gray, 99.5)) - 8.0)
    mask = gray >= thr
    if int(mask.sum()) < 10:
        return []
    lab, n = ndi.label(mask)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        y0, y1 = int(sl[0].start), int(sl[0].stop)
        x0, x1 = int(sl[1].start), int(sl[1].stop)
        h, w = y1 - y0, x1 - x0
        if not (min_frac * W <= w <= max_frac * W):
            continue
        if h < 1 or h > max(9, 0.05 * H):
            continue
        if w / float(max(h, 1)) < 4.0:
            continue
        sub = (lab[sl] == i)
        cols = sub.sum(axis=0)
        pos = cols[cols > 0]
        if pos.size == 0:
            continue
        med_col = float(np.median(pos))
        fill = float(sub.mean())
        tick_x, run = [], None
        for x, f in enumerate(cols > max(med_col * 1.8, med_col + 1.5)):
            if f and run is None:
                run = x
            elif not f and run is not None:
                tick_x.append((run + x - 1) / 2.0 + x0)
                run = None
        if run is not None:
            tick_x.append((run + len(cols) - 1) / 2.0 + x0)
        aspect = w / float(max(h, 1))
        if len(tick_x) >= 3:
            gaps = np.diff(tick_x)
            step = float(np.median(gaps)) if len(gaps) else float(w)
            span = tick_x[-1] - tick_x[0]
            if span < 6 or step <= 0:
                continue
            kind = "ruler"
            score = aspect * min(1.0, w / (0.2 * W)) * (1.0 + 0.25 * len(tick_x))
            reg = float(np.std(gaps) / step) if step else 1.0
            score *= 1.0 / (1.0 + 2.0 * min(1.0, reg))
        else:
            step, span, kind = float(w), float(w), "solid"
            score = aspect * min(1.0, w / (0.2 * W)) * (0.55 + 0.45 * min(1.0, fill / 0.75))
        if span < 3:
            continue
        out.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, w=w, h=h, kind=kind, span_px=float(span),
                        ticks=tick_x, step_px=float(step), ncell=max(1, int(round(span / step))),
                        fill=fill, thr=thr, score=float(score)))
    out.sort(key=lambda d: -d["score"])
    out.extend(_fence_bars(lab, W, H, thr))
    out.sort(key=lambda d: -d["score"])
    keep = []
    for d in out:
        if any(abs(d["x0"] - o["x0"]) < 0.5 * d["w"] and abs(d["y0"] - o["y0"]) < 3 * max(d["h"], o["h"])
               for o in keep):
            continue
        keep.append(d)
    return keep[:14]


def _fence_bars(lab, W, H, thr):
    """分离竖线栅栏式刻度尺 (如 S4800 底部一排等距短竖线, 各刻线互不相连)。"""
    objs = ndi.find_objects(lab)
    ticks = []
    hmax = max(10.0, 0.05 * H)
    wmax = max(6.0, 0.012 * W)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        y0, y1 = int(sl[0].start), int(sl[0].stop)
        x0, x1 = int(sl[1].start), int(sl[1].stop)
        h, w = y1 - y0, x1 - x0
        if not (2 <= h <= hmax and 1 <= w <= wmax and h >= 1.5 * w):
            continue
        fl = int((lab[sl] == i).sum()) / float(max(1, h * w))
        if fl < 0.45:
            continue
        ticks.append((float(x0), float(y0), float(x1), float(y1), float(w), float(h), fl))
    if len(ticks) < 4:
        return []
    ticks.sort(key=lambda t: (t[1] + t[3]) / 2.0)
    groups, cur = [], [ticks[0]]
    for t in ticks[1:]:
        cy = (t[1] + t[3]) / 2.0
        ref = sum((o[1] + o[3]) / 2.0 for o in cur) / len(cur)
        rh = sum(o[5] for o in cur) / len(cur)
        if abs(cy - ref) <= max(4.0, 0.8 * rh) and abs(t[5] - rh) <= 0.6 * rh:
            cur.append(t)
        else:
            groups.append(cur)
            cur = [t]
    groups.append(cur)
    out = []
    for g in groups:
        if len(g) < 4:
            continue
        g = sorted(g, key=lambda t: (t[0] + t[2]) / 2.0)
        cx = [(t[0] + t[2]) / 2.0 for t in g]
        gaps = np.diff(cx)
        step = float(np.median(gaps))
        if step < 3.0:
            continue
        reg = float(np.mean(np.abs(gaps - step) <= 0.35 * step))
        span = cx[-1] - cx[0]
        if reg < 0.6 or span < 0.03 * W:
            continue
        x0, y0 = min(t[0] for t in g), min(t[1] for t in g)
        x1, y1 = max(t[2] for t in g), max(t[3] for t in g)
        w, h = x1 - x0, y1 - y0
        out.append(dict(x0=x0, y0=y0, x1=x1, y1=y1, w=w, h=h, kind="ruler",
                        span_px=span, ticks=cx, step_px=step, ncell=len(cx) - 1,
                        fill=float(np.mean([t[6] for t in g])), thr=thr,
                        score=min(1.0, span / (0.15 * W)) * (0.55 + 0.45 * reg) * (1.0 + 0.12 * len(cx))))
    return out


# ============================================================================
# 4. 几何
# ============================================================================
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def seg_point_dist(p, a, b):
    ax, ay, bx, by, px, py = a[0], a[1], b[0], b[1], p[0], p[1]
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def poly_area(pts):
    s = 0.0
    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        s += p[0] * q[1] - q[0] * p[1]
    return abs(s) / 2.0


def poly_centroid(pts):
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def angle_at(a, v, b):
    u = (a[0] - v[0], a[1] - v[1])
    w = (b[0] - v[0], b[1] - v[1])
    nu, nw = math.hypot(*u), math.hypot(*w)
    if nu < 1e-9 or nw < 1e-9:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, (u[0] * w[0] + u[1] * w[1]) / (nu * nw)))))


def polygon_from_angles(angles, side, rot=0.0):
    """给定内角序列(和须≈360°)构造闭合凸多边形: 方向由内角唯一确定, 各边长取最接近 side 且能闭合的值,
    返回以质心为原点的点表; 平均边长 = side。"""
    n = len(angles)
    if n < 3:
        raise ValueError("至少 3 个内角")
    need = 180.0 * (n - 2)
    if abs(sum(angles) - need) > 0.6:
        raise ValueError("内角和须为 %.0f° (当前 %.2f°)" % (need, sum(angles)))
    h = math.radians(rot)
    us = []
    for a in angles:
        us.append((math.cos(h), math.sin(h)))
        h += math.pi - math.radians(a)
    sx = sum(u[0] for u in us)
    sy = sum(u[1] for u in us)
    A11 = sum(u[0] * u[0] for u in us)
    A12 = sum(u[0] * u[1] for u in us)
    A22 = sum(u[1] * u[1] for u in us)
    det = A11 * A22 - A12 * A12
    a = b = 0.0
    if abs(det) > 1e-9:
        rx, ry = -side * sx, -side * sy
        a = (rx * A22 - ry * A12) / det
        b = (ry * A11 - rx * A12) / det
    lens = [side + a * u[0] + b * u[1] for u in us]
    if min(lens) <= 0.05 * side:
        raise ValueError("该内角组合不能构成凸多边形")
    x = y = 0.0
    pts = [(0.0, 0.0)]
    for (ux, uy), L in zip(us, lens):
        x += L * ux
        y += L * uy
        pts.append((x, y))
    pts.pop()
    k = side / (sum(lens) / n)
    cx, cy = poly_centroid(pts)
    return [((p[0] - cx) * k, (p[1] - cy) * k) for p in pts]


def point_in_poly(p, pts):
    inside = False
    x, y = p
    for i, a in enumerate(pts):
        b = pts[(i + 1) % len(pts)]
        if (a[1] > y) != (b[1] > y):
            xx = a[0] + (y - a[1]) * (b[0] - a[0]) / ((b[1] - a[1]) or 1e-12)
            if x < xx:
                inside = not inside
    return inside


# ============================================================================
# 5. 数据模型: 端点 + 边; 共端点即相连, DFS 基本环给出各个"面"
# ============================================================================
class Comp(object):
    __slots__ = ("cid", "eids", "vids", "deg", "faces", "chain")

    def __init__(self, cid, eids, vids, deg, faces, chain):
        self.cid = cid
        self.eids = sorted(eids)
        self.vids = set(vids)
        self.deg = deg
        self.faces = faces
        self.chain = chain

    @property
    def closed(self):
        return bool(self.faces)

    @property
    def is_ring(self):
        return len(self.faces) == 1 and len(self.eids) == len(self.faces[0]["v"])

    @property
    def kind(self):
        if len(self.eids) == 1:
            return "单段"
        if self.is_ring:
            return "多边形"
        if self.faces:
            return "多面体(%d面)" % len(self.faces)
        return "折线" if self.chain else "网络"


class Doc(object):
    def __init__(self):
        self.vertices = {}      # vid -> [x, y] 图像像素
        self.edges = {}         # eid -> (v1, v2)
        self.cls = {}           # eid -> 类别
        self.names = {}         # str(最小顶点id) -> 名称
        self.classes = list(DEFAULT_CLASSES)
        self.nv = 0
        self.ne = 0

    def cls_name(self, k):
        k = int(k)
        return self.classes[k] if 0 <= k < len(self.classes) else "类别%d" % k

    # ---- 建立/修改 ----
    def add_vertex(self, x, y):
        self.nv += 1
        self.vertices[self.nv] = [float(x), float(y)]
        return self.nv

    def move_vertex(self, v, x, y):
        if v in self.vertices:
            self.vertices[v] = [float(x), float(y)]

    def has_edge(self, a, b):
        for (u, v) in self.edges.values():
            if (u, v) in ((a, b), (b, a)):
                return True
        return False

    def add_edge(self, a, b, cls=None):
        if a == b or a not in self.vertices or b not in self.vertices:
            return None
        for (u, v) in self.edges.values():
            if (u, v) in ((a, b), (b, a)):
                return None
        self.ne += 1
        self.edges[self.ne] = (int(a), int(b))
        self.cls[self.ne] = int(cls if cls is not None else STYLE["pending_cls"])
        return self.ne

    def del_edges(self, eids):
        for e in list(eids):
            self.edges.pop(e, None)
            self.cls.pop(e, None)
        used = {v for ab in self.edges.values() for v in ab}
        for v in [v for v in self.vertices if v not in used]:
            self.vertices.pop(v, None)

    def del_vertices(self, vids):
        vids = set(vids)
        self.del_edges([e for e, (a, b) in self.edges.items() if a in vids or b in vids])
        for v in vids:
            self.vertices.pop(v, None)

    def near_vertex(self, x, y, rad, exclude=None):
        best, bd = None, float(rad)
        for v, (vx, vy) in self.vertices.items():
            if exclude is not None and v == exclude:
                continue
            d = math.hypot(vx - x, vy - y)
            if d < bd:
                best, bd = v, d
        return best

    def merge_close(self, rad):
        ids = sorted(self.vertices)
        kill = {}
        for i, a in enumerate(ids):
            if a in kill:
                continue
            for b in ids[i + 1:]:
                if b not in kill and dist(self.vertices[a], self.vertices[b]) <= rad:
                    kill[b] = a
        if not kill:
            return 0
        for e in list(self.edges):
            u, v = self.edges[e]
            self.edges[e] = (kill.get(u, u), kill.get(v, v))
        for b in kill:
            self.vertices.pop(b, None)
        self.del_edges([e for e, (u, v) in self.edges.items() if u == v])
        return len(kill)

    # ---- 查询 ----
    def _adj(self):
        adj = defaultdict(list)
        for e, (a, b) in self.edges.items():
            if a not in self.vertices or b not in self.vertices:
                continue
            adj[a].append((e, b))
            adj[b].append((e, a))
        return adj

    def components(self):
        adj = self._adj()
        seen, out, cid = set(), [], 0
        for e in sorted(self.edges):
            if e in seen:
                continue
            stack, ce = [e], set()
            while stack:
                x = stack.pop()
                if x in ce:
                    continue
                ce.add(x)
                for v in self.edges[x]:
                    for (ee, _) in adj.get(v, ()):
                        if ee not in ce:
                            stack.append(ee)
            seen |= ce
            deg = defaultdict(int)
            vids = set()
            for x in ce:
                a, b = self.edges[x]
                deg[a] += 1
                deg[b] += 1
                vids.add(a)
                vids.add(b)
            out.append(Comp(len(out) + 1, ce, vids, dict(deg),
                           self._faces(ce, adj, vids),
                           self._chain(ce, vids, dict(deg), adj)))
        return out

    def _faces(self, ce, adj, vids):
        """按角度排序做半平面遍历, 精确枚举嵌入面 (弦/对角线也正确)。
        图像坐标 y 向下时内部面有向面积为正; 桥边先剔除。"""
        if len(ce) > 900 or len(vids) > 320:
            return self._cycles(ce, adj, min(vids))
        ent = defaultdict(list)
        for e in ce:
            a, b = self.edges[e]
            ent[a].append((e, b))
            ent[b].append((e, a))
        if len(ce) > 1:
            disc, low = {}, {}
            t = [0]
            bridges = set()

            def bdfs(v, pe):
                t[0] += 1
                disc[v] = low[v] = t[0]
                for (e, w) in ent[v]:
                    if e == pe:
                        continue
                    if w in disc:
                        low[v] = min(low[v], disc[w])
                    else:
                        bdfs(w, e)
                        low[v] = min(low[v], low[w])
                        if low[w] > disc[v]:
                            bridges.add(e)

            try:
                bdfs(next(iter(vids)), None)
            except RecursionError:
                bridges = set()
            if bridges:
                ce = ce - bridges
                if not ce:
                    return []
                ent = defaultdict(list)
                for e in ce:
                    a, b = self.edges[e]
                    ent[a].append((e, b))
                    ent[b].append((e, a))
        pos = self.vertices
        order = {}
        for v, lst in ent.items():
            x0, y0 = pos[v]
            order[v] = sorted(lst, key=lambda t: math.atan2(
                pos[t[1]][1] - y0, pos[t[1]][0] - x0))
        nxt = {}
        for e in ce:
            a, b = self.edges[e]
            for (u, v) in ((a, b), (b, a)):
                lst = order[v]
                i = next(k for k, (ee, ww) in enumerate(lst) if ee == e)
                e2, w2 = lst[(i - 1) % len(lst)]
                nxt[(u, v, e)] = (v, w2, e2)
        done, faces = set(), []
        for k0 in list(nxt):
            if k0 in done:
                continue
            walk, k = [], k0
            while k not in done:
                done.add(k)
                walk.append(k)
                k = nxt[k]
            if k != k0 or len(walk) < 3:
                continue
            vs = [t[0] for t in walk]
            if len(set(vs)) != len(vs):
                continue
            ar = 0.0
            for i in range(len(vs)):
                x1, y1 = pos[vs[i]]
                x2, y2 = pos[vs[(i + 1) % len(vs)]]
                ar += x1 * y2 - x2 * y1
            if ar > 0:
                faces.append(dict(v=vs, e=[t[2] for t in walk]))
        faces.sort(key=lambda d: (len(d["v"]), sorted(d["v"])))
        return faces

    @staticmethod
    def _cycles(ce, adj, start):
        """DFS 基本环, 只保留不被别的环包含的小环。"""
        res = []
        seen = {start}
        pedge = {}
        stack = [start]

        def dfs(v):
            for (e, w) in adj.get(v, ()):
                if e not in ce:
                    continue
                if w not in seen:
                    seen.add(w)
                    pedge[w] = (v, e)
                    stack.append(w)
                    dfs(w)
                    stack.pop()
                elif w != pedge.get(v, (None, None))[0] and w in stack:
                    vv = stack[stack.index(w):]
                    if len(vv) >= 3:
                        res.append(dict(v=list(vv),
                                         e=[pedge[vv[k]][1] for k in range(1, len(vv))] + [e]))

        try:
            dfs(start)
        except RecursionError:
            pass
        uniq, keys = [], set()
        for d in res:
            k = frozenset(d["e"])
            if k not in keys:
                keys.add(k)
                uniq.append(d)
        uniq.sort(key=lambda d: len(d["v"]))
        keep = []
        for d in uniq:
            s = set(d["v"])
            if any(set(k["v"]) <= s for k in keep):
                continue
            keep.append(d)
        return keep

    @staticmethod
    def _chain(ce, vids, deg, adj):
        ends = [v for v in vids if deg.get(v, 0) == 1]
        if len(ends) != 2 or any(d > 2 for d in deg.values()):
            return None
        path, prev, cur = [ends[0]], None, ends[0]
        while True:
            nxt = next(((w, e) for (e, w) in adj.get(cur, ()) if e in ce and w != prev), None)
            if nxt is None:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
        return path if len(path) == len(vids) else None

    def edge_len(self, e):
        a, b = self.edges[e]
        return dist(self.vertices[a], self.vertices[b])

    def comp_len(self, c):
        return sum(self.edge_len(e) for e in c.eids if e in self.edges)

    def face_list(self, comps=None):
        out = []
        for c in (comps if comps is not None else self.components()):
            for fi, f in enumerate(c.faces, 1):
                pts = [self.vertices[v] for v in f["v"]]
                ang = {}
                for i, v in enumerate(f["v"]):
                    a = angle_at(self.vertices[f["v"][i - 1]], self.vertices[v],
                                 self.vertices[f["v"][(i + 1) % len(f["v"])]])
                    if a is not None:
                        ang[v] = a
                out.append(dict(cid=c.cid, fid=fi, name="%s-%d" % (self.name_of_comp(c), fi),
                                v=list(f["v"]), nv=len(f["v"]), eids=list(f["e"]),
                                perim_px=sum(self.edge_len(e) for e in f["e"] if e in self.edges),
                                area_px=poly_area(pts), angles=ang, cls=self.cls_of_comp(c),
                                pts=pts))
        return out

    def cls_of_comp(self, c):
        v = [self.cls.get(e, 0) for e in c.eids]
        return Counter(v).most_common(1)[0][0] if v else 0

    def name_of_comp(self, c):
        return self.names.get(str(min(c.vids))) or "S%d" % c.cid

    def comp_of_edge(self, e, comps=None):
        for c in (comps if comps is not None else self.components()):
            if e in c.eids:
                return c
        return None

    # ---- 统计 ----
    def stats(self):
        comps = self.components()
        faces = self.face_list(comps)
        bycid = defaultdict(list)
        for f in faces:
            bycid[f["cid"]].append(f)
        edges = []
        for e in sorted(self.edges):
            a, b = self.edges[e]
            c = self.comp_of_edge(e, comps)
            edges.append(dict(eid=e, v1=a, v2=b, px=self.edge_len(e), cls=self.cls.get(e, 0),
                              shape=self.name_of_comp(c) if c else "-"))
        shapes = [dict(cid=c.cid, name=self.name_of_comp(c), kind=c.kind, cls=self.cls_of_comp(c),
                       n_edge=len(c.eids), n_vtx=len(c.vids), n_face=len(c.faces),
                       total_px=self.comp_len(c),
                       ring_px=(bycid[c.cid][0]["perim_px"] if c.is_ring else None))
                  for c in comps]
        by_cls = defaultdict(list)
        for d in edges:
            by_cls[d["cls"]].append(d["px"])
        ang = [a for f in faces for a in f["angles"].values()]
        return dict(edges=edges, shapes=shapes, faces=faces,
                    edge_desc=describe([d["px"] for d in edges]),
                    perim_desc=describe([f["perim_px"] for f in faces]),
                    area_desc=describe([f["area_px"] for f in faces]),
                    open_desc=describe([s["total_px"] for s in shapes if not s["n_face"] and s["kind"] == "折线"]),
                    ang_desc=describe(ang),
                    by_cls={k: describe(v) for k, v in by_cls.items()},
                    n_vtx=len(self.vertices), n_edge=len(self.edges),
                    n_comp=len(comps), n_face=len(faces))

    # ---- 序列化 ----
    def to_dict(self):
        return dict(vertices={str(k): list(v) for k, v in self.vertices.items()},
                    edges={str(k): list(v) for k, v in self.edges.items()},
                    cls={str(k): int(v) for k, v in self.cls.items()},
                    names=dict(self.names), classes=list(self.classes), nv=self.nv, ne=self.ne)

    @classmethod
    def from_dict(cls, d):
        o = cls()
        o.vertices = {int(k): [float(v[0]), float(v[1])] for k, v in (d.get("vertices") or {}).items()}
        o.edges = {int(k): (int(v[0]), int(v[1])) for k, v in (d.get("edges") or {}).items()}
        o.cls = {int(k): int(v) for k, v in (d.get("cls") or {}).items()}
        o.names = dict(d.get("names") or {})
        cs = [str(x) for x in (d.get("classes") or []) if str(x).strip()]
        o.classes = cs or list(DEFAULT_CLASSES)
        o.nv = int(d.get("nv") or (max(o.vertices) if o.vertices else 0))
        o.ne = int(d.get("ne") or (max(o.edges) if o.edges else 0))
        return o


# ============================================================================
# 6. 绘制层(屏幕显示与导出共用)
# ============================================================================
_FONTS = {}
_FONT_PATH = None


def _font_path():
    global _FONT_PATH
    if _FONT_PATH is None:
        for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\segoeui.ttf",
                  r"C:\Windows\Fonts\arial.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            if os.path.exists(p):
                _FONT_PATH = p
                break
        else:
            _FONT_PATH = ""
    return _FONT_PATH


def get_font(px=13):
    px = int(max(8, min(72, px)))
    if px not in _FONTS:
        p = _font_path()
        try:
            _FONTS[px] = ImageFont.truetype(p, px) if p else ImageFont.load_default()
        except Exception:
            _FONTS[px] = ImageFont.load_default()
    return _FONTS[px]


def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _tag(dr, xy, txt, rgba, k=1.0, dy=0):
    f = get_font(int(12 * k))
    x, y = xy[0] + 5 * k, xy[1] + 5 * k + dy
    try:
        bb = dr.textbbox((x, y), txt, font=f)
        dr.rectangle([bb[0] - 2, bb[1] - 1, bb[2] + 2, bb[3] + 1], fill=(0, 0, 0, 155))
    except Exception:
        pass
    dr.text((x, y), txt, font=f, fill=rgba)


def fmt_len(px, nm, unit="nm"):
    if not nm or unit == "px":
        return "%.2f px" % px
    v = px * nm
    return "%.3f µm" % (v / 1000.0) if unit == "um" else "%.2f nm" % v


def draw_shapes(ov, doc, tf, st, sel=None, comps=None, draft=None, cursor=None,
                nm=None, unit="nm", fk=1.0):
    dr = ImageDraw.Draw(ov)
    A = int(round(255 * max(0.05, min(1.0, st["alpha"]))))
    lw = max(1, int(round(st["lw"])))
    sel = sel or dict(v=set(), e=set(), c=set())
    P = doc.vertices
    comps = comps if comps is not None else doc.components()
    faces = doc.face_list(comps)
    for f in faces:
        dr.polygon([tf(P[v]) for v in f["v"]],
                   fill=_rgb(PALETTE[f["cls"] % len(PALETTE)]) + (int(A * 0.14),))
    for e, (a, b) in doc.edges.items():
        if a not in P or b not in P:
            continue
        p, q = tf(P[a]), tf(P[b])
        col = _rgb(PALETTE[doc.cls.get(e, 0) % len(PALETTE)])
        if e in sel["e"]:
            dr.line([p, q], fill=(255, 255, 255, min(255, A + 60)), width=lw + 4)
        dr.line([p, q], fill=col + (A,), width=lw + (2 if e in sel["e"] else 0))
        if st["show_len"] and nm:
            _tag(dr, ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), fmt_len(doc.edge_len(e), nm, unit),
                 (255, 250, 190, min(255, A + 60)), fk)
    if st["show_ang"]:
        for f in faces:
            for v, a in f["angles"].items():
                _tag(dr, tf(P[v]), "%.0f°" % a, (175, 255, 215, 225), fk * 0.85, dy=-15 * fk)
    if st["show_idx"]:
        for c in comps:
            vs = c.faces[0]["v"] if c.faces else (c.chain or sorted(c.vids))
            if vs:
                _tag(dr, tf(poly_centroid([P[v] for v in vs])), doc.name_of_comp(c),
                     (255, 120, 120, 245), fk * 1.05)
    if st["show_vtx"]:
        r = max(2.5, st["vtx_r"] + st["lw"] * 0.35) * fk
        for v, (x, y) in P.items():
            sx, sy = tf((x, y))
            rr = (r + 2.5) if v in sel["v"] else r
            dr.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], outline=(255, 255, 255, 255),
                       fill=(255, 232, 70, 255) if v in sel["v"] else (28, 200, 255, A))
    if draft:
        ch = [tf(P[v]) for v in draft["vids"] if v in P]
        if cursor is not None:
            ch = ch + [tf(cursor)]
        if len(ch) >= 2:
            dr.line(ch, fill=(255, 255, 255, 235), width=lw, joint="curve")
        for i, p in enumerate(ch):
            dr.ellipse([p[0] - 4 * fk, p[1] - 4 * fk, p[0] + 4 * fk, p[1] + 4 * fk],
                       outline=(255, 255, 255, 255),
                       fill=(80, 255, 140, 220) if i == 0 and draft.get("tool") == "poly" else (0, 0, 0, 0))


def _draw_scalebar(ov, size, z, nm, fk=1.0):
    if not nm:
        return
    W, H = size
    ln = nice_nm(nm, 110 * fk)
    px = int(round(ln / nm * z))
    if px < 10 or px > W * 0.85:
        return
    x1 = W - int(16 * fk)
    x0 = x1 - px
    y = H - int(22 * fk)
    dr = ImageDraw.Draw(ov)
    t = max(2, int(round(3 * fk)))
    dr.rectangle([x0 - 3, y - t - 12 * fk, x1 + 3, y + t + 3], fill=(0, 0, 0, 165))
    dr.rectangle([x0, y - t, x1, y + t], fill=(255, 255, 255, 245))
    _tag(dr, ((x0 + x1) / 2 - 26 * fk, y - 24 * fk),
         ("%g nm" % ln) if ln < 1000 else ("%g µm" % (ln / 1000.0)), (255, 255, 255, 250), fk)


# ============================================================================
# 7. 单位 / 导出
# ============================================================================
def to_unit(px, nm, unit="nm"):
    if not nm or unit == "px":
        return float(px)
    return px * nm / (1000.0 if unit == "um" else 1.0)


def to_area(px2, nm, unit="nm"):
    if not nm or unit == "px":
        return float(px2)
    return px2 * nm * nm / (1e6 if unit == "um" else 1.0)


def uname(unit):
    return {"px": "px", "nm": "nm", "um": "µm"}[unit]


def aname(unit):
    return {"px": "px²", "nm": "nm²", "um": "µm²"}[unit]


def nice_nm(nm, target=110):
    base = target * nm
    e = int(math.floor(math.log10(base)))
    for m in (1, 2, 5, 10):
        v = m * 10.0 ** e
        if v >= base * 0.7:
            return v
    return 10.0 ** (e + 1)


def nice_px(z, target=90):
    raw = target / max(z, 1e-6)
    e = int(math.floor(math.log10(raw)))
    for m in (1, 2, 5, 10):
        v = m * 10.0 ** e
        if v >= raw:
            return v
    return 10.0 ** (e + 1)


def summary_lines(doc, nm, unit="nm"):
    s = doc.stats()
    u, au = uname(unit), aname(unit)
    L = ["=== 统计汇总  1 px = %s  单位 %s ===" % (("%.4f nm" % nm) if nm else "未定标!", u)]
    L.append("端点 %d | 边 %d | 形状 %d | 闭合面 %d" %
             (s["n_vtx"], s["n_edge"], s["n_comp"], s["n_face"]))
    if not nm:
        L.append("(未定标 —— 数值按像素; 按 Q 自动识别比例尺或 K 两点定标)")
        u = au = "px"

    def blk(t, d, area=False):
        if not d["N"]:
            return
        g = (lambda x: to_area(x, nm, unit)) if area else (lambda x: to_unit(x, nm, unit))
        L.append("%-12s N=%-4d 均值=%-9.2f σ=%-8.2f 中位=%-9.2f 最小=%-8.2f P5=%-8.2f P95=%-8.2f 最大=%-9.2f %s"
                 % (t, d["N"], g(d["mean"]), g(d["sd"]), g(d["med"]), g(d["mn"]),
                    g(d["p5"]), g(d["p95"]), g(d["mx"]), au if area else u))

    blk("边长", s["edge_desc"])
    blk("面周长", s["perim_desc"])
    blk("折线总长", s["open_desc"])
    blk("面面积", s["area_desc"], area=True)
    d = s["ang_desc"]
    if d["N"]:
        L.append("%-12s N=%-4d 均值=%-9.1f σ=%-8.1f 中位=%-9.1f 范围=%.1f~%.1f 度"
                 % ("面内角", d["N"], d["mean"], d["sd"], d["med"], d["mn"], d["mx"]))
    if s["by_cls"]:
        L.append("--- 按类别(边长) ---")
    for k in sorted(s["by_cls"]):
        blk("  %s" % doc.cls_name(k), s["by_cls"][k])
    if s["faces"]:
        L.append("--- 各面 ---")
        for f in s["faces"]:
            L.append("  %-10s %d边 周长=%9.2f %s  面积=%10.2f %s"
                     % (f["name"], f["nv"], to_unit(f["perim_px"], nm, unit), u,
                        to_area(f["area_px"], nm, unit), au))
    return L, s


def export_csv(doc, nm, prefix, unit="nm"):
    s = doc.stats()
    u, au = (uname(unit), aname(unit)) if nm else ("px", "px2")
    fp = prefix + "_edges.csv"
    with open(fp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["边", "形状", "类别", "x1_px", "y1_px", "x2_px", "y2_px", "长度_px", "长度_%s" % u])
        for d in s["edges"]:
            a, b = doc.vertices[d["v1"]], doc.vertices[d["v2"]]
            w.writerow([d["eid"], d["shape"], doc.cls_name(d["cls"]),
                        "%.2f" % a[0], "%.2f" % a[1], "%.2f" % b[0], "%.2f" % b[1],
                        "%.3f" % d["px"], "%.3f" % to_unit(d["px"], nm, unit)])
    fs = [fp]
    fp = prefix + "_shapes.csv"
    with open(fp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["记录", "名称", "类别", "边数", "顶点数", "总边长_px", "总边长_%s" % u,
                    "周长_px", "周长_%s" % u, "面积_px2", "面积_%s" % au,
                    "内角均值", "内角最小", "内角最大"])
        for sh in s["shapes"]:
            w.writerow(["形状", sh["name"], doc.cls_name(sh["cls"]), sh["n_edge"],
                        sh["n_vtx"], "%.3f" % sh["total_px"], "%.3f" % to_unit(sh["total_px"], nm, unit),
                        "", "", "", "", "", "", ""])
        for f_ in s["faces"]:
            ag = list(f_["angles"].values())
            w.writerow(["面", f_["name"], doc.cls_name(f_["cls"]), f_["nv"], f_["nv"],
                        "%.3f" % sum(doc.edge_len(e) for e in f_["eids"] if e in doc.edges),
                        "", "%.3f" % f_["perim_px"], "%.3f" % to_unit(f_["perim_px"], nm, unit),
                        "%.3f" % f_["area_px"], "%.3f" % to_area(f_["area_px"], nm, unit),
                        "%.1f" % np.mean(ag) if ag else "", "%.1f" % min(ag) if ag else "",
                        "%.1f" % max(ag) if ag else ""])
    fs.append(fp)
    fp = prefix + "_summary.csv"
    rows = [("边长", s["edge_desc"], False), ("面周长", s["perim_desc"], False),
            ("折线总长", s["open_desc"], False), ("面面积", s["area_desc"], True)]
    for k in sorted(s["by_cls"]):
        rows.append(("边长[%s]" % doc.cls_name(k), s["by_cls"][k], False))
    with open(fp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["项目", "N", "均值", "标准差", "中位数", "最小", "P5", "P95", "最大", "单位"])
        for name, d, ar in rows:
            if not d["N"]:
                continue
            g = (lambda x: to_area(x, nm, unit)) if ar else (lambda x: to_unit(x, nm, unit))
            w.writerow([name, d["N"], "%.3f" % g(d["mean"]), "%.3f" % g(d["sd"]), "%.3f" % g(d["med"]),
                        "%.3f" % g(d["mn"]), "%.3f" % g(d["p5"]), "%.3f" % g(d["p95"]),
                        "%.3f" % g(d["mx"]), au if ar else u])
        d = s["ang_desc"]
        if d["N"]:
            w.writerow(["面内角", d["N"], "%.2f" % d["mean"], "%.2f" % d["sd"], "%.2f" % d["med"],
                        "%.2f" % d["mn"], "%.2f" % d["p5"], "%.2f" % d["p95"], "%.2f" % d["mx"], "度"])
    fs.append(fp)
    return fs


def compose_full(src, doc, st, nm, mult=1.0):
    H, W = src.shape[:2]
    z = float(mult)
    a = cv2.resize(src, (max(1, int(W * z)), max(1, int(H * z))),
                   interpolation=cv2.INTER_NEAREST if z > 1 else cv2.INTER_AREA)
    base = Image.fromarray(a, "RGB").convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_shapes(ov, doc, lambda p: (p[0] * z, p[1] * z), st, nm=nm, fk=max(1.0, z))
    _draw_scalebar(ov, base.size, z, nm, fk=max(1.0, z))
    return Image.alpha_composite(base, ov).convert("RGB")


# ============================================================================
# 8. 界面
# ============================================================================
import tkinter as tk
from tkinter import ttk, filedialog, simpledialog, messagebox

HELP = """%s v%s

【标定】 Q 自动识别比例尺   K 两点定标   也可在左栏输入 nm/px 或读 TIFF 元数据
【工具】 V 选择/移动端点   L 线段(点两下, 或直接拖一段)   P 折线(点回首点闭合成面)
         H 平移   右键 = 菜单/取消   Enter 或 双击 = 结束折线   Esc 取消
【编辑】 Del 删除   Ctrl+Z 撤销   Ctrl+Y 重做   Ctrl+J 连两个选中端点   Ctrl+D 复制形状
         M 合并重叠端点   Alt+拖端点 = 断开共享   1-9 选中的边归到某类(不选=设为画笔类别)
【多边形】 N 插入闭合多边形(正方形 / 正三角形 / 正六边形 / 90-63.5-143-63.5 四边形 / 自定义内角)
         填边长即可定大小, 点图放置; Shift+S 缩放选中形状(倍数或目标边长); 拖端点继续微调
【旋转】 选中闭合形状后拖其上方黄色 ↻ 圆柄 = 绕形状质心任意角度旋转; Esc 取消
【缩放】 直接拖闭合形状的边界 = 绕质心等比缩放; 拖内部 = 平移; 拖顶点 = 变形轮廓
【类别】 左栏「类别…」或右键边 → 边归类: 改名/新增/删除, 统计与 CSV 自动按类别分组
【选择】 点端点/边 = 单选   Ctrl+点边 = 选整个形状   Shift+点端点 = 加选   空白处拖框 = 框选
         双击形状 = 重命名
【视图】 滚轮 = 以光标为中心缩放   + - 缩放   0 适应窗口   Ctrl+1 = 1:1   方向键 平移(Shift 快)
         PageUp/Dn 翻 TIFF 页
【显示】 [ ] 线宽减/加   , . 透明度减/加   I 长度   X 端点   A 内角   J 编号   G 网格   B 比例尺
【文件】 Ctrl+O 打开图片   Ctrl+S 保存工程   Ctrl+Shift+O 打开工程
         Ctrl+E 导出 3 个 CSV   Ctrl+W 导出标注图   Ctrl+Shift+W 导出当前视图
【统计】 T 打开统计面板(汇总/边/形状/面/直方图)   亮度对比度滑杆只影响观察

核心机制: 新端点落在旧端点附近会自动吸附共享同一端点 —— 于是边与边"连成多边";
          拖动公共端点, 相连的边一起动; 闭合的环会自动求周长与面积,
          多边形里再画对角线会拆成多个"面"分别统计。
""" % (APP, VERSION)


class App(object):
    def __init__(self, root, path=None, autoclose=0):
        self.root = root
        self.doc = Doc()
        self.st = dict(STYLE)
        self.nm = None
        self.src = self.gray = None
        self.W = self.H = 0
        self.path = None
        self.page = 0
        self.npages = 1
        self.note = ""
        self.z, self.ox, self.oy = 1.0, 0.0, 0.0
        self.tool = "sel"
        self.sel = dict(v=set(), e=set(), c=set())
        self.draft = None
        self.place = None
        self.cursor = None
        self.drag = None
        self.rubber = None
        self.hi_box = None
        self.pending2p = None
        self.modal = None
        self.undo, self.redo = [], []
        self._photo = self._last = None
        self._queued = False
        self._fitted = False
        self._drag_base = None
        self._drag_note = ""
        self._draft_base = None
        self._drag_moved = False
        self.statswin = None
        root.title("%s v%s — 手动量边/拖端点/连多边/自动比例尺" % (APP, VERSION))
        root.geometry("1380x860")
        self._ui()
        self._menu()
        self._keys()
        root.protocol("WM_DELETE_WINDOW", self.quit)
        if path:
            try:
                self.open_image(path)
            except Exception:
                err = traceback.format_exc()
                root.after(150, lambda: messagebox.showerror(APP, "打开失败:\n" + err))
        root.after(60, lambda: self._late(path is None))
        if autoclose:
            root.after(int(autoclose * 1000), self.quit)

    def _late(self, noimg):
        if self.src is not None and not self._fitted:
            self._fit()
            self._fitted = True
            self.redraw()
        if noimg:
            self.status("Ctrl+O 打开 TIFF/JPG/PNG 开始测量 — F1 看快捷键")

    # ---------- UI ----------
    def _ui(self):
        bar = ttk.Frame(self.root)
        bar.pack(side="top", fill="x")
        self.lbl_status = ttk.Label(bar, text="", anchor="w")
        self.lbl_status.pack(side="left", fill="x", expand=True, padx=6, pady=3)
        self.lbl_coord = ttk.Label(bar, text="", foreground="#555")
        self.lbl_coord.pack(side="right", padx=6)
        self.lbl_scale = ttk.Label(bar, text="未定标", foreground="#c62828")
        self.lbl_scale.pack(side="right", padx=8)

        pane = ttk.Frame(self.root)
        pane.pack(side="top", fill="both", expand=True)
        left = ttk.Frame(pane, width=272)
        left.pack(side="left", fill="y", padx=(4, 2), pady=2)
        left.pack_propagate(False)
        self.canvas = tk.Canvas(pane, bg="#101014", highlightthickness=0, takefocus=1)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_cfg)

        def lf(t):
            f = ttk.LabelFrame(left, text=t)
            f.pack(fill="x", pady=2, padx=1)
            return f

        f = lf("文件 / 图片")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Button(r, text="打开 Ctrl+O", command=self.open_dialog).pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="工程 Ctrl+S", command=self.save_project).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(r, text="载入工程", command=self.open_project).pack(side="left", expand=True, fill="x")
        self.lbl_page = ttk.Label(f, text="页 -/-")
        self.lbl_page.pack(anchor="w", padx=6)

        f = lf("工具")
        self.tvar = tk.StringVar(value="sel")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=3, pady=2)
        for t, k, a in (("选择", "sel", "V"), ("线段", "line", "L"), ("折线", "poly", "P"), ("平移", "pan", "H")):
            ttk.Radiobutton(r, text="%s\n%s" % (t, a), value=k, variable=self.tvar,
                            command=lambda k=k: self.set_tool(k)).pack(side="left", expand=True, fill="x")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=3, pady=2)
        for t, c in (("撤销", self.undo_do), ("重做", self.redo_do), ("删除", self.delete_sel), ("清空", self.clear_all)):
            ttk.Button(r, text=t, command=c).pack(side="left", expand=True, fill="x", padx=1)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=3, pady=2)
        ttk.Button(r, text="插入多边形 N", command=self.poly_dialog).pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="缩放选中 Shift+S", command=self.scale_sel).pack(side="left", expand=True, fill="x", padx=(2, 0))
        self.v_snap = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="端点吸附共享 (S) —— 连成多边", variable=self.v_snap).pack(anchor="w", padx=6)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Label(r, text="画笔类别").pack(side="left")
        self.v_cls = tk.IntVar(value=0)
        self.cb_cls = ttk.Combobox(r, textvariable=self.v_cls, width=10, state="readonly",
                                   values=list(self.doc.classes))
        self.cb_cls.pack(side="left", padx=4)
        self.cb_cls.bind("<<ComboboxSelected>>", lambda e: self.set_cls(self.v_cls.get()))
        self.lbl_cls = tk.Label(r, text="●", fg=PALETTE[0], font=("Segoe UI", 13))
        self.lbl_cls.pack(side="left")
        ttk.Button(r, text="类别…", width=6, command=self.classes_edit).pack(side="left", padx=2)

        f = lf("线宽 / 透明度  [ ] , .")
        self.v_lw = tk.DoubleVar(value=self.st["lw"])
        self.v_al = tk.DoubleVar(value=self.st["alpha"])
        self.v_br = tk.IntVar(value=self.st["bright"])
        self.v_ct = tk.DoubleVar(value=self.st["contrast"])
        self.l_lw = ttk.Label(f, text="边线宽度")
        self.l_lw.pack(anchor="w", padx=6)
        ttk.Scale(f, from_=1, to=14, orient="horizontal", variable=self.v_lw,
                  command=lambda v: self._sty("lw")).pack(fill="x", padx=8)
        self.l_al = ttk.Label(f, text="不透明度")
        self.l_al.pack(anchor="w", padx=6)
        ttk.Scale(f, from_=0.1, to=1.0, orient="horizontal", variable=self.v_al,
                  command=lambda v: self._sty("alpha")).pack(fill="x", padx=8)
        ttk.Label(f, text="亮度(仅显示)").pack(anchor="w", padx=6)
        ttk.Scale(f, from_=-80, to=80, orient="horizontal", variable=self.v_br,
                  command=lambda v: self._sty("bright")).pack(fill="x", padx=8)
        ttk.Label(f, text="对比度(仅显示)").pack(anchor="w", padx=6)
        ttk.Scale(f, from_=0.4, to=2.6, orient="horizontal", variable=self.v_ct,
                  command=lambda v: self._sty("contrast")).pack(fill="x", padx=8)
        b = ttk.Frame(f)
        b.pack(fill="x", padx=4, pady=1)
        self.chk = {}
        for lab, k in (("长度I", "show_len"), ("端点X", "show_vtx"), ("内角A", "show_ang"),
                       ("编号J", "show_idx"), ("网格G", "show_grid"), ("比例尺B", "show_scalebar")):
            v = tk.BooleanVar(value=self.st[k])
            ttk.Checkbutton(b, text=lab, variable=v, command=lambda k=k, v=v: self._ck(k, v)).pack(anchor="w")
            self.chk[k] = v

        f = lf("比例尺 → 像素")
        ttk.Button(f, text="自动识别比例尺 (Q)", command=self.auto_scale).pack(fill="x", padx=5, pady=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=5, pady=1)
        ttk.Button(r, text="两点定标 K", command=self.start_2pt).pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="手输 nm/px", command=self.manual_scale).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(r, text="TIFF元数据", command=self.meta_scale).pack(side="left", expand=True, fill="x")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=5, pady=2)
        ttk.Label(r, text="常用").pack(side="left")
        for v in NM_PRESETS:
            ttk.Button(r, text=v, width=5,
                       command=lambda v=v: self.apply_scale(float(v), "预设")).pack(side="left", padx=1)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=5, pady=2)
        ttk.Label(r, text="数值单位").pack(side="left")
        self.v_unit = tk.StringVar(value=self.st["unit"])
        cu = ttk.Combobox(r, textvariable=self.v_unit, width=5, state="readonly",
                          values=["nm", "um", "px"])
        cu.pack(side="left", padx=4)
        cu.bind("<<ComboboxSelected>>", lambda e: self._unit())
        ttk.Label(r, text="(选 px = 不做真实尺寸换算)").pack(side="left")

        f = lf("统计")
        self.lbl_info = ttk.Label(f, text="端点 0 | 边 0 | 形状 0", justify="left")
        self.lbl_info.pack(anchor="w", padx=6, pady=1)
        self.lbl_sum = ttk.Label(f, text="尚未测量", justify="left", foreground="#0b5c8a")
        self.lbl_sum.pack(anchor="w", padx=6, pady=1)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=5, pady=3)
        ttk.Button(r, text="统计面板 T", command=self.open_stats).pack(side="left", expand=True, fill="x")
        ttk.Button(r, text="CSV", command=self.export_csv_btn).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(r, text="标注图", command=self.export_img).pack(side="left", expand=True, fill="x")
        self.set_tool("sel")

    def _menu(self):
        m = tk.Menu(self.root)
        self.root.config(menu=m)
        f = tk.Menu(m, tearoff=0)
        m.add_cascade(label="文件", menu=f)
        f.add_command(label="打开图片…", accelerator="Ctrl+O", command=self.open_dialog)
        f.add_command(label="保存测量工程…", accelerator="Ctrl+S", command=self.save_project)
        f.add_command(label="打开测量工程…", accelerator="Ctrl+Shift+O", command=self.open_project)
        f.add_separator()
        f.add_command(label="导出统计 CSV ×3", accelerator="Ctrl+E", command=self.export_csv_btn)
        f.add_command(label="导出标注图…", accelerator="Ctrl+W", command=self.export_img)
        f.add_command(label="导出当前视图", accelerator="Ctrl+Shift+W", command=self.export_view)
        f.add_separator()
        f.add_command(label="退出", accelerator="Ctrl+Q", command=self.quit)
        e = tk.Menu(m, tearoff=0)
        m.add_cascade(label="编辑", menu=e)
        for lab, acc, c in (("撤销", "Ctrl+Z", self.undo_do), ("重做", "Ctrl+Y", self.redo_do),
                            ("删除选中", "Del", self.delete_sel), ("连接两个选中端点", "Ctrl+J", self.join_sel),
                            ("复制选中形状", "Ctrl+D", self.dup_sel), ("合并重叠端点", "M", self.merge_pts),
                            ("全选", "Ctrl+A", self.select_all), ("清空全部", "", self.clear_all)):
            e.add_command(label=lab, accelerator=acc, command=c)
        e.add_separator()
        e.add_command(label="插入闭合多边形…", accelerator="N", command=self.poly_dialog)
        e.add_command(label="缩放选中形状…", accelerator="Shift+S", command=self.scale_sel)
        e.add_command(label="类别管理…", command=self.classes_edit)
        t = tk.Menu(m, tearoff=0)
        m.add_cascade(label="标定", menu=t)
        t.add_command(label="自动识别比例尺…", accelerator="Q", command=self.auto_scale)
        t.add_command(label="两点定标", accelerator="K", command=self.start_2pt)
        t.add_command(label="读取 TIFF 分辨率元数据", command=self.meta_scale)
        t.add_command(label="手动输入 nm/px…", command=self.manual_scale)
        v = tk.Menu(m, tearoff=0)
        m.add_cascade(label="视图", menu=v)
        v.add_command(label="适应窗口", accelerator="0", command=self.fit)
        v.add_command(label="1:1", accelerator="Ctrl+1", command=lambda: self.zoom_to(1.0))
        v.add_command(label="放大", accelerator="+", command=lambda: self.zoom_step(1.25))
        v.add_command(label="缩小", accelerator="-", command=lambda: self.zoom_step(1 / 1.25))
        v.add_separator()
        for k, lab in (("show_len", "边长标注"), ("show_vtx", "端点手柄"), ("show_ang", "面内角"),
                       ("show_idx", "形状编号"), ("show_grid", "网格"), ("show_scalebar", "比例尺参考条")):
            v.add_command(label=lab, command=lambda k=k: self._tog(k))
        v.add_separator()
        v.add_command(label="上一页 / 下一页", accelerator="PgUp/PgDn", command=lambda: self.set_page(self.page - 1))
        s = tk.Menu(m, tearoff=0)
        m.add_cascade(label="统计", menu=s)
        s.add_command(label="统计面板", accelerator="T", command=self.open_stats)
        s.add_command(label="复制汇总文本", command=self.copy_summary)
        h = tk.Menu(m, tearoff=0)
        m.add_cascade(label="帮助", menu=h)
        h.add_command(label="快捷键说明 (F1)", command=self.show_help)
        h.add_command(label="关于", command=lambda: messagebox.showinfo(APP, "%s v%s\nSEM 金纳米粒子边长手工测量" % (APP, VERSION)))

    def _keys(self):
        self.root.bind_all("<Key>", self.on_key)
        c = self.canvas
        for seq, fn in (("<ButtonPress-1>", lambda e: self.on_press(e, "plain")),
                        ("<Alt-ButtonPress-1>", lambda e: self.on_press(e, "alt")),
                        ("<Shift-ButtonPress-1>", lambda e: self.on_press(e, "shift")),
                        ("<Control-ButtonPress-1>", lambda e: self.on_press(e, "ctrl")),
                        ("<B1-Motion>", self.on_motion), ("<ButtonRelease-1>", self.on_release),
                        ("<Double-Button-1>", self.on_dbl), ("<ButtonPress-3>", self.on_rmb),
                        ("<Motion>", self.on_move), ("<MouseWheel>", self.on_wheel),
                        ("<Button-4>", lambda e: self.on_wheel(e, True)),
                        ("<Button-5>", lambda e: self.on_wheel(e, False)),
                        ("<ButtonPress-2>", self.on_pan0), ("<B2-Motion>", self.on_pan1),
                        ("<Leave>", lambda e: setattr(self, "cursor", None))):
            c.bind(seq, fn)

    # ---------- 图像 ----------
    def open_dialog(self):
        p = filedialog.askopenfilename(
            parent=self.root, title="打开 SEM 图片",
            filetypes=[("支持格式", "*.tif *.tiff *.jpg *.jpeg *.png *.bmp *.gif *.webp"),
                       ("TIFF", "*.tif *.tiff"), ("所有", "*.*")])
        if p:
            try:
                self.open_image(p)
            except Exception:
                messagebox.showerror(APP, traceback.format_exc())

    def open_image(self, path, page=0):
        d = load_page(path, page)
        self.path, self.page, self.npages = path, d["page"], d["n_frames"]
        self.gray = d["gray"]
        self.src = d["color"] if d["color"] is not None else cv2.cvtColor(d["gray"], cv2.COLOR_GRAY2RGB)
        self.H, self.W = self.src.shape[:2]
        self.note = d["note"]
        msg = "%s | %s" % (os.path.basename(path), self.note)
        if d["scale"]:
            if not self.nm:
                self.nm = d["scale"]
                msg += " | 已按 TIFF 元数据定标"
            else:
                msg += " | 元数据 %.4f nm/px (当前沿用 %.4f)" % (d["scale"], self.nm)
        self._fitted = False
        self.fit()
        self.lbl_page.config(text="页 %d / %d   %s" % (self.page + 1, self.npages, self.note))
        self.refresh()
        self.status(msg)

    def set_page(self, p):
        if self.path and self.npages > 1:
            self.open_image(self.path, max(0, min(p, self.npages - 1)))

    # ---------- 视图 ----------
    def cw(self):
        return max(60, self.canvas.winfo_width())

    def ch(self):
        return max(60, self.canvas.winfo_height())

    def fit(self):
        self._fitted = False
        self._fit()
        self._fitted = True
        self.redraw()

    def _fit(self):
        if self.src is None:
            return
        z = min(self.cw() / float(self.W), self.ch() / float(self.H)) * 0.97
        self.z = max(ZMIN, min(ZMAX, z))
        self.ox = (self.W - self.cw() / self.z) / 2.0
        self.oy = (self.H - self.ch() / self.z) / 2.0

    def _on_cfg(self, ev):
        if self.src is not None and not self._fitted and ev.width > 80:
            self._fit()
            self._fitted = True
        self.redraw()

    def zoom_to(self, z, ax=None, ay=None):
        if self.src is None:
            return
        z = max(ZMIN, min(ZMAX, float(z)))
        ax = self.cw() / 2.0 if ax is None else ax
        ay = self.ch() / 2.0 if ay is None else ay
        ix, iy = self.ox + ax / self.z, self.oy + ay / self.z
        self.z = z
        self.ox, self.oy = ix - ax / z, iy - ay / z
        self._clamp()
        self.redraw()

    def zoom_step(self, k):
        self.zoom_to(self.z * k)

    def pan(self, dx, dy):
        self.ox += dx / self.z
        self.oy += dy / self.z
        self._clamp()
        self.redraw()

    def _clamp(self):
        if self.src is None:
            return
        vw, vh = self.cw() / self.z, self.ch() / self.z
        m = max(vw, vh) * 0.6
        self.ox = min(max(-m, self.ox), self.W + m - vw)
        self.oy = min(max(-m, self.oy), self.H + m - vh)

    def tf(self, p):
        return ((p[0] - self.ox) * self.z, (p[1] - self.oy) * self.z)

    def pt(self, ev):
        return (ev.x / self.z + self.ox, ev.y / self.z + self.oy)

    def redraw(self):
        if self._queued:
            return
        self._queued = True
        self.root.after(15, self._render)

    def _render(self):
        self._queued = False
        c = self.canvas
        c.delete("all")
        cw, ch = self.cw(), self.ch()
        if self.src is None:
            c.create_text(cw / 2, ch / 2, text="打开图片  Ctrl+O     支持 TIFF 多页 / 16bit / 元数据定标",
                          fill="#777", font=("Microsoft YaHei", 15))
            return
        x0, y0 = self.ox, self.oy
        x1, y1 = x0 + cw / self.z, y0 + ch / self.z
        ix0, iy0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
        ix1, iy1 = min(self.W, int(math.ceil(x1))), min(self.H, int(math.ceil(y1)))
        base = Image.new("RGBA", (cw, ch), (14, 14, 18, 255))
        if ix1 > ix0 and iy1 > iy0:
            arr = self.src[iy0:iy1, ix0:ix1]
            if self.st["bright"] or abs(self.st["contrast"] - 1.0) > 1e-3:
                arr = cv2.convertScaleAbs(arr, alpha=self.st["contrast"], beta=self.st["bright"])
            it = (cv2.INTER_NEAREST if self.z >= 3 else
                  (cv2.INTER_AREA if self.z < 1 else cv2.INTER_LINEAR))
            a2 = cv2.resize(arr, (max(1, int(round((ix1 - ix0) * self.z))),
                                  max(1, int(round((iy1 - iy0) * self.z)))), interpolation=it)
            base.paste(Image.fromarray(a2, "RGB").convert("RGBA"),
                       (int(round((ix0 - x0) * self.z)), int(round((iy0 - y0) * self.z))))
        ov = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        if self.st["show_grid"]:
            self._grid(ov)
        draw_shapes(ov, self.doc, self.tf, self.st, self.sel, draft=self.draft,
                    cursor=self.cursor, nm=self.nm, unit=self.st["unit"])
        if self.place is not None and self.cursor is not None:
            self._ghost(ov)
        if self.st["show_scalebar"]:
            _draw_scalebar(ov, (cw, ch), self.z, self.nm)
        self._hints(ov)
        img = Image.alpha_composite(base, ov).convert("RGB")
        self._last = img
        self._photo = ImageTk.PhotoImage(img)
        c.create_image(0, 0, anchor="nw", image=self._photo)

    def _ghost(self, ov):
        dr = ImageDraw.Draw(ov)
        ps = [self.tf((self.cursor[0] + dx, self.cursor[1] + dy)) for dx, dy in self.place]
        dr.polygon(ps, outline=(255, 230, 60, 235), width=2)
        for q in ps:
            dr.ellipse([q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3], fill=(255, 230, 60, 200))
        c = self.tf(self.cursor)
        dr.line([(c[0] - 8, c[1]), (c[0] + 8, c[1])], fill=(255, 255, 255, 160))
        dr.line([(c[0], c[1] - 8), (c[0], c[1] + 8)], fill=(255, 255, 255, 160))

    def _grid(self, ov):
        st = nice_px(self.z)
        dr = ImageDraw.Draw(ov)
        x = math.floor(self.ox / st) * st
        while x < self.ox + self.cw() / self.z:
            sx = (x - self.ox) * self.z
            if 0 <= sx < self.cw():
                dr.line([(sx, 0), (sx, self.ch())], fill=(130, 200, 255, 55))
            x += st
        y = math.floor(self.oy / st) * st
        while y < self.oy + self.ch() / self.z:
            sy = (y - self.oy) * self.z
            if 0 <= sy < self.ch():
                dr.line([(0, sy), (self.cw(), sy)], fill=(130, 200, 255, 55))
            y += st

    def _hints(self, ov):
        dr = ImageDraw.Draw(ov)
        if self.pending2p:
            ps = [self.tf(p) for p in self.pending2p["pts"]]
            if len(ps) == 2:
                dr.line([ps[0], ps[1]], fill=(255, 240, 60, 230), width=2)
            for p in ps:
                dr.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], outline=(255, 240, 60, 255), width=2)
        if self.rubber:
            a, b = self.rubber
            dr.rectangle([a[0], a[1], b[0], b[1]], outline=(255, 255, 255, 190))
        if self.hi_box:
            a, b = self.tf((self.hi_box[0], self.hi_box[1])), self.tf((self.hi_box[2], self.hi_box[3]))
            dr.rectangle([a[0] - 5, a[1] - 5, b[0] + 5, b[1] + 5], outline=(255, 70, 70, 255), width=3)
        h = self._rot_handle()
        if h is not None:
            hx, hy, top = h
            dr.line([top, (hx, hy)], fill=(255, 210, 63, 170))
            dr.ellipse([hx - 9, hy - 9, hx + 9, hy + 9], fill=(28, 28, 34, 235),
                       outline=(255, 210, 63, 255), width=2)
            dr.text((hx, hy + 1), "↻", font=get_font(14), fill=(255, 210, 63, 255), anchor="mm")

    # ---------- 交互 ----------
    def status(self, t):
        self.lbl_status.config(text=t)

    def set_tool(self, k):
        self.tool = k
        if k != "poly":
            self.finish_draft()
        self.tvar.set(k)
        self.status({"sel": "选择: 点到闭合形状 = 拖边缩放/顶部圆柄旋转 | 内部拖 = 平移 | Ctrl+点边 = 选整形状",
                     "line": "线段: 点两下成一条边, 也可直接按下-拖动-松开; 靠近旧端点会自动连上",
                     "poly": "折线: 连续点击 | 点回首点闭合成面 | Enter/双击结束 | Esc 取消 | 退格删上一点",
                     "pan": "平移: 左键拖动画布, 滚轮缩放"}[k])
        self.redraw()

    def _sel_shape(self):
        """当前选中的闭合形状(有面)的全部端点; 仅在恰好选中一个闭合形状时返回"""
        comps = self.doc.components()
        chosen = [c for c in comps if c.closed and c.cid in self.sel["c"]] if self.sel["c"] else []
        if not chosen and (self.sel["e"] or self.sel["v"]):
            se, sv = set(self.sel["e"]), set(self.sel["v"])
            for c in comps:
                if c.closed and c.eids and (set(c.eids) <= se or (sv and set(c.vids) <= sv)):
                    chosen.append(c)
        if len(chosen) != 1:
            return None
        vids = sorted(chosen[0].vids)
        return vids if len(vids) >= 3 else None

    def _rot_handle(self):
        """旋转柄屏幕坐标 (hx, hy, 顶部中点) 或 None"""
        vids = self._sel_shape()
        if not vids:
            return None
        xs = [self.doc.vertices[v][0] for v in vids]
        ys = [self.doc.vertices[v][1] for v in vids]
        a = self.tf((min(xs), min(ys)))
        b = self.tf((max(xs), max(ys)))
        hx = min(max((a[0] + b[0]) / 2.0, 14), self.cw() - 14)
        hy = max(a[1] - 28, 16)
        return (hx, hy, ((a[0] + b[0]) / 2.0, a[1]))

    def _shape_center(self, vids):
        return (sum(self.doc.vertices[v][0] for v in vids) / len(vids),
                sum(self.doc.vertices[v][1] for v in vids) / len(vids))

    def _hit_v(self, sx, sy):
        rad = max(6.0, self.st["vtx_r"] + self.st["lw"] * 0.4 + 3)
        best, bd = None, rad
        for v, p in self.doc.vertices.items():
            q = self.tf(p)
            d = math.hypot(q[0] - sx, q[1] - sy)
            if d < bd:
                best, bd = v, d
        return best

    def _hit_e(self, sx, sy):
        tol = max(6.0, self.st["lw"] / 2.0 + 4.0)
        best, bd = None, tol
        for e, (a, b) in self.doc.edges.items():
            if a not in self.doc.vertices or b not in self.doc.vertices:
                continue
            p, q = self.tf(self.doc.vertices[a]), self.tf(self.doc.vertices[b])
            d = seg_point_dist((sx, sy), p, q)
            if d < bd:
                best, bd = e, d
        return best

    def on_press(self, ev, mode="plain"):
        if self.src is None:
            return
        if self.pending2p is not None:
            self.pending2p["pts"].append(self.pt(ev))
            if len(self.pending2p["pts"]) == 2:
                self._finish_2pt()
            self.redraw()
            return
        if self.place is not None:
            self.place_at(self.pt(ev))
            return
        if self.tool == "pan":
            self.drag = ("pan", ev.x, ev.y, self.ox, self.oy)
            return
        if self.tool == "sel":
            self._press_sel(ev, mode)
            return
        if self.tool in ("line", "poly"):
            self._add_point(self.pt(ev))
            if self.tool == "line" and self.draft:
                self.drag = ("seg",)
            self.redraw()
            return

    def _press_sel(self, ev, mode):
        h = self._rot_handle()
        if h is not None and mode == "plain" and math.hypot(ev.x - h[0], ev.y - h[1]) <= 10:
            vids = self._sel_shape()
            c = self._shape_center(vids)
            p = self.pt(ev)
            self._begin_drag("rot", vids, ev)
            self.drag = ("rot", vids, c, math.atan2(p[1] - c[1], p[0] - c[0]))
            self.status("旋转: 拖动圆柄, 绕质心任意角度; 松开完成; Esc 撤销")
            return
        v = self._hit_v(ev.x, ev.y)
        e = self._hit_e(ev.x, ev.y)
        if v is not None and mode == "alt" and e is not None:
            self.snapshot()
            nv = self.doc.add_vertex(*self.doc.vertices[v])
            a, b = self.doc.edges[e]
            self.doc.edges[e] = (nv if a == v else a, nv if b == v else b)
            self.sel = dict(v={nv}, e={e}, c=set())
            self._begin_drag("v", [nv], ev)
            self.status("已断开: 边 %d 的端点复制成 #%d, 现在拖动即独立移动" % (e, nv))
            self.redraw()
            return
        if v is not None:
            if mode == "shift":
                (self.sel["v"].discard if v in self.sel["v"] else self.sel["v"].add)(v)
                self.redraw()
                return
            self.sel = dict(v={v}, e=set(), c=set())
            self._begin_drag("v", [v], ev)
            self.status("端点 #%d  x=%.1f y=%.1f | 连着 %d 条边 | Alt+拖=断开共享"
                        % (v, self.doc.vertices[v][0], self.doc.vertices[v][1],
                           sum(1 for a, b in self.doc.edges.values() if v in (a, b))))
            self.redraw()
            return
        if e is not None:
            c = self.doc.comp_of_edge(e)
            if mode == "ctrl" and c:
                self.sel = dict(v=set(c.vids), e=set(c.eids), c={c.cid})
                ids = sorted(c.vids)
            elif mode == "shift":
                self.sel["e"] ^= {e}
                ids = sorted({x for ee in self.sel["e"] for x in self.doc.edges[ee]})
            else:
                if c and c.closed:
                    vids = sorted(c.vids)
                    cc = self._shape_center(vids)
                    p = self.pt(ev)
                    self.sel = dict(v=set(), e={e}, c={c.cid})
                    self._begin_drag("scl", vids, ev)
                    r0 = max(math.hypot(p[0] - cc[0], p[1] - cc[1]), 2.0 / max(self.z, 1e-6))
                    self.drag = ("scl", vids, cc, r0)
                    self.status("拖动边界 = 缩放「%s」: 拖离中心变大, 拖向中心变小 | 顶部圆柄 = 旋转"
                                % self.doc.name_of_comp(c))
                    self.redraw()
                    return
                self.sel = dict(v=set(), e={e}, c=set())
                ids = list(self.doc.edges[e])
            self._begin_drag("m", ids, ev)
            self.status("边 #%d = %s | Ctrl+点=整形状 | Del 删除 | 1-9 归类"
                        % (e, fmt_len(self.doc.edge_len(e), self.nm, self.st["unit"])))
            self.redraw()
            return
        p = self.pt(ev)
        for c in self.doc.components():
            for f in c.faces:
                if point_in_poly(p, [self.doc.vertices[v] for v in f["v"]]):
                    self.sel = dict(v=set(c.vids), e=set(c.eids), c={c.cid})
                    self._begin_drag("m", sorted(c.vids), ev)
                    self.status("形状 %s (%s, %d 边) — 拖动移动, Del 删除"
                                % (self.doc.name_of_comp(c), c.kind, len(c.eids)))
                    self.redraw()
                    return
        self.sel = dict(v=set(), e=set(), c=set())
        self.rubber = [(ev.x, ev.y), (ev.x, ev.y)]
        self.drag = ("r",)
        self.redraw()

    def _begin_drag(self, kind, ids, ev):
        self._drag_base = self.doc.to_dict()
        self._drag_moved = False
        self.drag = (kind, ids, [self.pt(ev)])

    def _add_point(self, p):
        if self.draft is None and self.tool in ("line", "poly"):
            self._draft_base = self.doc.to_dict()      # 一整笔(含临时端点)对应一步撤销
        v = self._snap(p)
        if v is None:
            v = self.doc.add_vertex(round(p[0], 2), round(p[1], 2))
        if self.tool == "line":
            if not self.draft:
                self.draft = dict(tool="line", vids=[v])
                self.status("线段: 再点一次定终点 (或按住拖到终点松开)")
            else:
                a = self.draft["vids"][0]
                if a == v:
                    self.status("两端点重合, 已取消 —— 缩放后再点, 或改用拖拽")
                else:
                    self.doc.add_edge(a, v, self.st["pending_cls"])
                    self._push(self._draft_base or self.doc.to_dict())
                self.draft = None
                self._draft_base = None
                self.refresh()
            return
        if self.tool == "poly":
            ids = (self.draft or {}).get("vids", [])
            if not ids:
                self.draft = dict(tool="poly", vids=[v])
                self.status("折线: 继续点击; 点回首点(绿)闭合成面; Enter 结束; Esc 取消")
            elif v == ids[0] and len(ids) >= 3:
                for a, b in zip(ids, ids[1:] + [ids[0]]):
                    self.doc.add_edge(a, b, self.st["pending_cls"])
                self._push(self._draft_base or self.doc.to_dict())
                self.draft = None
                self._draft_base = None
                self.status("已闭合成多边形 ✓")
                self.refresh()
            elif v == ids[-1]:
                self.status("与上一点重合")
            else:
                ids.append(v)
        self.redraw()

    def _snap(self, p):
        if not self.v_snap.get():
            return None
        return self.doc.near_vertex(p[0], p[1], self.st["snap_px"] / self.z)

    def finish_draft(self):
        if self.draft and self.draft["tool"] == "poly" and len(self.draft["vids"]) >= 2:
            ids = self.draft["vids"]
            for a, b in zip(ids, ids[1:]):
                self.doc.add_edge(a, b, self.st["pending_cls"])
            self._push(self._draft_base or self.doc.to_dict())
            self.status("折线结束, %d 段" % (len(ids) - 1))
        self.draft = None
        self._draft_base = None
        self.refresh()

    def cancel_draft(self):
        if self.draft:
            for v in list(self.draft["vids"]):
                if not any(v in (a, b) for a, b in self.doc.edges.values()):
                    self.doc.vertices.pop(v, None)
        self.draft = None
        self._draft_base = None
        self.refresh()

    def on_motion(self, ev):
        self.lastev = ev
        self.cursor = self.pt(ev)
        d = self.drag
        if not d:
            self._tip(ev)
            self.redraw()
            return
        if d[0] == "pan":
            _, sx, sy, ox, oy = d
            self.ox, self.oy = ox - (ev.x - sx) / self.z, oy - (ev.y - sy) / self.z
            self._clamp()
            self.redraw()
            return
        if d[0] == "r":
            self.rubber = [self.rubber[0], (ev.x, ev.y)]
            self._rubber_sel()
            self.redraw()
            return
        p = self.pt(ev)
        if d[0] == "rot":
            ids, c, a0 = d[1], d[2], d[3]
            da = math.atan2(p[1] - c[1], p[0] - c[0]) - a0
            ca, sa = math.cos(da), math.sin(da)
            base = self._drag_base["vertices"]
            for t in ids:
                bx, by = base[str(t)]
                x, y = bx - c[0], by - c[1]
                self.doc.vertices[t] = [c[0] + x * ca - y * sa, c[1] + x * sa + y * ca]
            self._drag_moved = True
            self._drag_note = "已旋转 %.1f° (绕形状质心)" % math.degrees(da)
            self.status("旋转 %.1f° …" % math.degrees(da))
            self.redraw()
            return
        if d[0] == "scl":
            ids, c, r0 = d[1], d[2], d[3]
            r = math.hypot(p[0] - c[0], p[1] - c[1])
            k = min(40.0, max(0.03, r / r0))
            base = self._drag_base["vertices"]
            for t in ids:
                bx, by = base[str(t)]
                self.doc.vertices[t] = [c[0] + (bx - c[0]) * k, c[1] + (by - c[1]) * k]
            self._drag_moved = True
            self._drag_note = "已缩放 ×%.3f" % k
            self.status("缩放 ×%.3f  (拖离中心变大, 拖向中心变小) …" % k)
            self.redraw()
            return
        if d[0] == "v":
            tgt = d[1]
            self._drag_moved = True
            rad = self.st["snap_px"] / self.z
            hit = self.doc.near_vertex(p[0], p[1], rad, exclude=tgt[0]) if self.v_snap.get() else None
            if hit is not None and hit not in tgt:
                self.doc.move_vertex(tgt[0], *self.doc.vertices[hit])
                self.doc.merge_close(0.6)
                self.sel["v"] = {hit}
                self.status("端点已并入 #%d —— 相连边同步更新" % hit)
            else:
                for t in tgt:
                    self.doc.move_vertex(t, *p)
                self._tip_pt(p)
            self.redraw()
            return
        if d[0] == "m":
            ids, last = d[1], d[2][-1]
            self._drag_moved = True
            dx, dy = p[0] - last[0], p[1] - last[1]
            for t in ids:
                x, y = self.doc.vertices[t]
                self.doc.vertices[t] = [x + dx, y + dy]
            d[2].append(p)
            self.redraw()
            return
        self.redraw()

    def on_release(self, ev):
        self.lastev = ev
        d = self.drag
        if d and d[0] in ("v", "m", "rot", "scl") and self._drag_moved and self._drag_base:
            self._push(self._drag_base)
            self._drag_moved = False
            self._drag_base = None
            self.refresh()
        if d and d[0] == "seg" and self.draft:
            p = self.pt(ev)
            a = self.draft["vids"][0]
            ap = self.tf(self.doc.vertices[a])
            if math.hypot(ev.x - ap[0], ev.y - ap[1]) >= 5:
                v = self._snap(p)
                if v is None:
                    v = self.doc.add_vertex(round(p[0], 2), round(p[1], 2))
                self.doc.add_edge(a, v, self.st["pending_cls"])
                self._push(self._draft_base or self.doc.to_dict())
                self.draft = None
                self._draft_base = None
                self.refresh()
        self.drag = None
        self.rubber = None
        self._tip(ev)
        note = getattr(self, "_drag_note", "")
        if note:
            self.status(note)
            self._drag_note = ""
        self.redraw()

    def on_dbl(self, ev):
        if self.tool == "poly":
            self.finish_draft()
            return
        e = self._hit_e(ev.x, ev.y)
        if e is not None:
            c = self.doc.comp_of_edge(e)
            if c:
                self.rename(c)

    def on_wheel(self, ev, up=None):
        if self.src is None:
            return
        up = (ev.delta > 0) if up is None else up
        self.zoom_to(self.z * (1.2 if up else 1 / 1.2), ev.x, ev.y)
        self._tip(ev)

    def on_pan0(self, ev):
        self.drag = ("pan", ev.x, ev.y, self.ox, self.oy)

    def on_pan1(self, ev):
        if self.drag and self.drag[0] == "pan":
            self.on_motion(ev)

    def on_move(self, ev):
        self.lastev = ev
        if not self.drag:
            self._tip(ev)
            if self.draft:
                self.cursor = self.pt(ev)
                self.redraw()

    def _tip(self, ev):
        self._tip_pt(self.pt(ev), ev)

    def _tip_pt(self, p, ev=None):
        if self.src is None:
            return
        t = "x %.1f  y %.1f px" % (p[0], p[1])
        if self.nm:
            t += "  |  %.0f, %.0f nm" % (p[0] * self.nm, p[1] * self.nm)
        if ev is not None:
            v = self._hit_v(ev.x, ev.y)
            e = self._hit_e(ev.x, ev.y)
            if v is not None:
                t += "  | 端点#%d 可拖" % v
            elif e is not None:
                t += "  | 边#%d %s" % (e, fmt_len(self.doc.edge_len(e), self.nm, self.st["unit"]))
        self.lbl_coord.config(text=t)

    def _rubber_sel(self):
        (ax, ay), (bx, by) = self.rubber
        x0, x1, y0, y1 = min(ax, bx), max(ax, bx), min(ay, by), max(ay, by)
        vs = {v for v, p in self.doc.vertices.items()
              if x0 <= self.tf(p)[0] <= x1 and y0 <= self.tf(p)[1] <= y1}
        self.sel = dict(v=vs, e={e for e, (a, b) in self.doc.edges.items() if a in vs or b in vs}, c=set())

    def on_rmb(self, ev):
        if self.place is not None:
            self.place = None
            self.status("已取消放置")
            self.redraw()
            return
        if self.draft or self.pending2p:
            self.pending2p = None
            self.cancel_draft()
            return
        m = tk.Menu(self.root, tearoff=0)
        v = self._hit_v(ev.x, ev.y)
        e = self._hit_e(ev.x, ev.y)
        if v is not None:
            n = sum(1 for a, b in self.doc.edges.values() if v in (a, b))
            m.add_command(label="端点 #%d (%.1f, %.1f) 连 %d 边" % (v, self.doc.vertices[v][0], self.doc.vertices[v][1], n))
            m.add_command(label="输入精确坐标…", command=lambda v=v: self._moveto(v))
            m.add_command(label="删除端点及其 %d 条边" % n, command=lambda v=v: self._del_v(v))
            m.add_separator()
        if e is not None:
            m.add_command(label="删除边 #%d = %s" % (e, fmt_len(self.doc.edge_len(e), self.nm, self.st["unit"])),
                          command=lambda e=e: (self.snapshot(), self.doc.del_edges([e]), self.refresh()))
            sub = tk.Menu(m, tearoff=0)
            for i, cn in enumerate(self.doc.classes[:9]):
                sub.add_command(label="%d  %s" % (i + 1, cn), command=lambda e=e, i=i: self._setone(e, i))
            sub.add_separator()
            sub.add_command(label="类别管理…", command=self.classes_edit)
            m.add_cascade(label="边归类 →", menu=sub)
            c = self.doc.comp_of_edge(e)
            if c:
                m.add_command(label="重命名形状 %s…" % self.doc.name_of_comp(c), command=lambda c=c: self.rename(c))
            m.add_separator()
        m.add_command(label="在此放置端点", command=lambda ev=ev: self._dropv(ev))
        if self.doc.vertices:
            m.add_command(label="全选形状", command=self.select_all)
        m.add_command(label="适应窗口 (0)", command=self.fit)
        try:
            m.tk_popup(ev.x_root, ev.y_root)
        finally:
            m.grab_release()

    def _setone(self, e, i):
        self.snapshot()
        self.doc.cls[e] = i
        self.refresh()

    def _del_v(self, v):
        self.snapshot()
        self.doc.del_vertices([v])
        self.refresh()

    def _dropv(self, ev):
        p = self.pt(ev)
        self.snapshot()
        self.doc.add_vertex(round(p[0], 2), round(p[1], 2))
        self.refresh()

    def _moveto(self, v):
        s = simpledialog.askstring(APP, "端点 #%d 坐标 x, y (图像像素):" % v, parent=self.root,
                                   initial="%.2f, %.2f" % tuple(self.doc.vertices[v]))
        if not s:
            return
        try:
            x, y = [float(t) for t in s.replace(" ", ",").split(",")[:2]]
        except Exception:
            messagebox.showwarning(APP, "格式: x, y")
            return
        self.snapshot()
        self.doc.move_vertex(v, x, y)
        self.refresh()

    def rename(self, c):
        s = simpledialog.askstring(APP, "形状名称 (写入 CSV):", initial=self.doc.name_of_comp(c), parent=self.root)
        if s is None:
            return
        self.doc.names[str(min(c.vids))] = s.strip()
        self.refresh()

    # ---------- 编辑 ----------
    @staticmethod
    def _sig_of(d):
        return json.dumps([d["vertices"], d["edges"], d["cls"], d["names"], d.get("classes")], sort_keys=True)

    def _push(self, d):
        s = self._sig_of(d)
        if self.undo and self.undo[-1][0] == s:
            return                      # 与上一次快照一致 = 空操作, 不占撤销位
        self.undo.append((s, d))
        if len(self.undo) > 80:
            self.undo.pop(0)
        self.redo = []

    def snapshot(self):
        self._push(self.doc.to_dict())

    def undo_do(self):
        if not self.undo:
            self.status("没有可撤销的")
            return
        self.redo.append(self.doc.to_dict())
        self.doc = Doc.from_dict(self.undo.pop()[1])
        self.sel = dict(v=set(), e=set(), c=set())
        self.draft = None
        self.refresh()

    def redo_do(self):
        if not self.redo:
            return
        d = self.doc.to_dict()
        self.undo.append((self._sig_of(d), d))
        if len(self.undo) > 80:
            self.undo.pop(0)
        self.doc = Doc.from_dict(self.redo.pop())
        self.sel = dict(v=set(), e=set(), c=set())
        self.refresh()

    def delete_sel(self):
        if not (self.sel["e"] or self.sel["v"]):
            self.status("先选中边或端点 (Del 删除)")
            return
        self.snapshot()
        n = len(self.sel["e"])
        self.doc.del_vertices(self.sel["v"])
        self.doc.del_edges(self.sel["e"])
        self.sel = dict(v=set(), e=set(), c=set())
        self.status("已删除 %d 条边" % n)
        self.refresh()

    def clear_all(self):
        if not self.doc.edges and not self.doc.vertices:
            return
        if not messagebox.askyesno(APP, "清空 %d 条边 / %d 端点?" % (len(self.doc.edges), len(self.doc.vertices))):
            return
        self.snapshot()
        self.doc = Doc()
        self.sel = dict(v=set(), e=set(), c=set())
        self.refresh()

    def join_sel(self):
        vs = sorted(self.sel["v"])
        if len(vs) != 2:
            self.status("Ctrl+J: 先 Shift+点选 2 个端点, 再按 Ctrl+J 连成一条边")
            return
        if self.doc.has_edge(vs[0], vs[1]):
            self.status("这两点之间已经有边了")
            return
        self.snapshot()
        self.doc.add_edge(vs[0], vs[1], self.st["pending_cls"])
        self.status("已连接端点 #%d—#%d" % tuple(vs))
        self.refresh()

    def dup_sel(self):
        src = set(self.sel["v"]) or {x for e in self.sel["e"] for x in self.doc.edges[e]}
        if not src:
            self.status("Ctrl+D: 先选中形状 (Ctrl+点边 / 框选)")
            return
        self.snapshot()
        mp = {v: self.doc.add_vertex(self.doc.vertices[v][0] + 10, self.doc.vertices[v][1] + 10) for v in src}
        for e in list(self.doc.edges):
            a, b = self.doc.edges[e]
            if a in mp and b in mp:
                self.doc.add_edge(mp[a], mp[b], self.doc.cls.get(e, 0))
        self.sel = dict(v=set(mp.values()), e=set(), c=set())
        self.refresh()

    def merge_pts(self):
        self.snapshot()
        n = self.doc.merge_close(self.st["snap_px"] / self.z)
        self.status("合并重叠端点 %d 个" % n if n else "无重叠端点可合并")
        self.refresh()

    def select_all(self):
        self.sel = dict(v=set(self.doc.vertices), e=set(self.doc.edges), c=set())
        self.redraw()

    def poly_dialog(self):
        if self.src is None:
            self.status("先打开图片")
            return
        PolyDialog(self)

    def begin_place(self, pts):
        self.pending2p = None
        self.cancel_draft()
        self.place = [(float(x), float(y)) for x, y in pts]
        self.set_tool("sel")
        self.status("点击图中位置放置 %d 边形; 滚轮缩放后再点; Esc / 右键取消" % len(pts))
        self.redraw()

    def place_at(self, p):
        pts, self.place = self.place, None
        self._push(self.doc.to_dict())
        ids = [self.doc.add_vertex(round(p[0] + dx, 2), round(p[1] + dy, 2)) for dx, dy in pts]
        eids = [e for e in (self.doc.add_edge(a, b, self.st["pending_cls"])
                            for a, b in zip(ids, ids[1:] + [ids[0]])) if e]
        self.sel = dict(v=set(ids), e=set(eids), c=set())
        tot = sum(self.doc.edge_len(e) for e in eids)
        self.status("已放置 %d 边形: 总边长 %s | 拖动移动 | Shift+S 调大小 | 1-9 归类"
                    % (len(ids), fmt_len(tot, self.nm, self.st["unit"])))
        self.refresh()

    def scale_sel(self):
        vs = set(self.sel["v"]) | {x for e in self.sel["e"] for x in self.doc.edges[e]}
        if not vs:
            self.status("Shift+S: 先选中形状 (Ctrl+点边) 或几个端点")
            return
        ScaleShapeDialog(self, vs)

    def scale_apply(self, vs, k):
        if k <= 0 or abs(k - 1.0) < 1e-6 or not vs:
            return False
        self.snapshot()
        cx = sum(self.doc.vertices[v][0] for v in vs) / len(vs)
        cy = sum(self.doc.vertices[v][1] for v in vs) / len(vs)
        for v in vs:
            x, y = self.doc.vertices[v]
            self.doc.move_vertex(v, cx + (x - cx) * k, cy + (y - cy) * k)
        self.status("已按 ×%.4f 缩放 %d 个端点 (基准: 选中端点质心)" % (k, len(vs)))
        self.refresh()
        return True

    def set_cls(self, i):
        n = len(self.doc.classes)
        i = int(i)
        if not 0 <= i < n:
            self.status("只有 %d 个类别 (1-%d); 可用「类别…」新增" % (n, min(n, 9)))
            return
        self.st["pending_cls"] = i
        self.v_cls.set(i)
        self.lbl_cls.config(fg=PALETTE[i % len(PALETTE)])
        if self.sel["e"]:
            self.snapshot()
            for e in self.sel["e"]:
                self.doc.cls[e] = i
            self.status("已将 %d 条边归为「%s」" % (len(self.sel["e"]), self.doc.cls_name(i)))
            self.refresh()
        else:
            self.status("画笔类别 =「%s」, 接下来新画的边用它 (选中边后按 1-9 可改判)"
                        % self.doc.cls_name(i))

    def _sync_classes(self):
        self.cb_cls.config(values=list(self.doc.classes))
        i = min(self.st["pending_cls"], len(self.doc.classes) - 1)
        self.st["pending_cls"] = max(0, i)
        self.v_cls.set(self.st["pending_cls"])
        self.lbl_cls.config(fg=PALETTE[self.st["pending_cls"] % len(PALETTE)])

    def classes_edit(self):
        ClassDialog(self)

    def class_set(self, i, name):
        name = name.strip()
        if not name:
            return False
        self.snapshot()
        self.doc.classes[int(i)] = name
        self._sync_classes()
        self.refresh()
        return True

    def class_add(self, name):
        name = name.strip()
        if not name:
            return False
        self.snapshot()
        self.doc.classes.append(name)
        self._sync_classes()
        self.refresh()
        return True

    def class_del(self, i):
        i = int(i)
        if i <= 0 or i >= len(self.doc.classes):
            return False
        if len(self.doc.classes) <= 1:
            return False
        self.snapshot()
        del self.doc.classes[i]
        for e, c in list(self.doc.cls.items()):
            if c == i:
                self.doc.cls[e] = 0
            elif c > i:
                self.doc.cls[e] = c - 1
        if self.st["pending_cls"] == i:
            self.st["pending_cls"] = 0
        elif self.st["pending_cls"] > i:
            self.st["pending_cls"] -= 1
        self._sync_classes()
        self.refresh()
        return True

    def _sty(self, k):
        self.st[k] = float({"lw": self.v_lw, "alpha": self.v_al,
                            "bright": self.v_br, "contrast": self.v_ct}[k].get())
        if k == "lw":
            self.l_lw.config(text="边线宽度 %.0f px" % self.st["lw"])
        if k == "alpha":
            self.l_al.config(text="不透明度 %.2f" % self.st["alpha"])
        self.redraw()

    def _ck(self, k, v):
        self.st[k] = bool(v.get())
        self.redraw()

    def _tog(self, k):
        self.st[k] = not self.st[k]
        if k in self.chk:
            self.chk[k].set(self.st[k])
        self.redraw()

    def _unit(self):
        self.st["unit"] = self.v_unit.get()
        self.refresh()

    # ---------- 定标 ----------
    def apply_scale(self, nm, why=""):
        if not nm:
            return
        self.nm = float(nm)
        self.status("定标: 1 px = %.4f nm  (%s)" % (self.nm, why))
        self.refresh()

    def manual_scale(self):
        s = simpledialog.askfloat(APP, "1 像素 = 多少 nm ?", parent=self.root, initialvalue=self.nm or 1.0)
        if s and s > 0:
            self.apply_scale(s, "手动输入")

    def start_2pt(self):
        if self.src is None:
            return
        self.pending2p = dict(pts=[])
        self.set_tool("sel")
        self.status("两点定标: 在标尺一端点一下, 再点另一端 (右键取消)")

    def _finish_2pt(self):
        a, b = self.pending2p["pts"]
        self.pending2p = None
        px = dist(a, b)
        if px < 2:
            return
        s = simpledialog.askfloat(APP, "这两点之间 = 多少 nm ?   (%.2f px)" % px,
                                  parent=self.root, initialvalue=500.0)
        if s and s > 0:
            self.apply_scale(s / px, "两点定标 %.1f px = %g nm" % (px, s))
        self.redraw()

    def meta_scale(self):
        """从当前 TIFF 的分辨率标签定标。"""
        if not self.path or not str(self.path).lower().endswith((".tif", ".tiff")):
            messagebox.showinfo(APP, "当前文件不是 TIFF, 没有可读的分辨率标签")
            return
        try:
            im = Image.open(self.path)
            im.seek(self.page)
            v = tiff_scale(im)
        except Exception:
            v = None
        if v:
            self.apply_scale(v, "TIFF 元数据 XResolution/YResolution")
        else:
            messagebox.showinfo(APP, "该 TIFF 没有可用的分辨率标签(或被合理性检查排除)\n请改用自动识别 Q 或两点定标 K")

    def auto_scale(self):
        if self.src is None:
            self.status("先打开图片")
            return
        c = detect_scale_bars(self.gray)
        if not c:
            messagebox.showinfo(APP, "未找到明显的比例尺, 请改用两点定标 (K)")
            return
        ScaleDialog(self, c)

    # ---------- 统计 / 导出 ----------
    def refresh(self):
        if hasattr(self, "cb_cls"):
            self._sync_classes()
        s = self.doc.stats()
        self.lbl_info.config(text="端点 %d | 边 %d | 形状 %d (闭合面 %d)"
                             % (s["n_vtx"], s["n_edge"], s["n_comp"], s["n_face"]))
        d = s["edge_desc"]
        self.lbl_sum.config(text=("边长 均值 %s | σ %s | 中位 %s | n=%d"
                                  % (fmt_len(d["mean"], self.nm, self.st["unit"]),
                                     fmt_len(d["sd"], self.nm, self.st["unit"]),
                                     fmt_len(d["med"], self.nm, self.st["unit"]), d["N"]))
                            if d["N"] else "尚未测量")
        self.lbl_scale.config(text=("1 px = %.4f nm" % self.nm) if self.nm else "未定标",
                              foreground="#1b5e20" if self.nm else "#c62828")
        self.redraw()
        if self.statswin and self.statswin.winfo_exists():
            self.statswin.fill()

    def open_stats(self):
        if self.statswin and self.statswin.winfo_exists():
            self.statswin.lift()
            self.statswin.fill()
        else:
            self.statswin = StatsWindow(self)

    def copy_summary(self):
        L, _ = summary_lines(self.doc, self.nm, self.st["unit"])
        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(L))
        self.status("汇总已复制到剪贴板")

    def _prefix(self, ext):
        base = os.path.splitext(os.path.basename(self.path))[0] if self.path else "sem"
        return filedialog.asksaveasfilename(parent=self.root, defaultextension=ext,
                                            initialfile=base + "_measure" + ext)

    def export_csv_btn(self):
        if not self.doc.edges:
            self.status("没有测量数据")
            return
        d = self._prefix(".csv")
        if not d:
            return
        pre = d[:-4] if d.lower().endswith(".csv") else d
        try:
            fs = export_csv(self.doc, self.nm, pre, self.st["unit"])
            self.status("已导出 " + " ; ".join(os.path.basename(x) for x in fs))
            messagebox.showinfo(APP, "已写出 3 个文件:\n" + "\n".join(fs))
        except Exception:
            messagebox.showerror(APP, traceback.format_exc())

    def export_img(self):
        if self.src is None:
            return
        base = os.path.splitext(os.path.basename(self.path))[0] if self.path else "sem"
        d = filedialog.asksaveasfilename(parent=self.root, defaultextension=".png",
                                         filetypes=[("PNG", "*.png"), ("TIFF", "*.tif"), ("JPEG", "*.jpg")],
                                         initialfile=base + "_measured.png")
        if not d:
            return
        m = simpledialog.askfloat(APP, "输出倍率 (1=原分辨率, 2=两倍便于插图)",
                                  parent=self.root, initialvalue=1.0) or 1.0
        try:
            im = compose_full(self.src, self.doc, self.st, self.nm, mult=m)
            if d.lower().endswith((".tif", ".tiff")):
                im.save(d, compression="tiff_lzw")
            elif d.lower().endswith((".jpg", ".jpeg")):
                im.save(d, quality=95)
            else:
                im.save(d)
            self.status("标注图已导出 %s (%dx%d)" % (d, im.width, im.height))
            messagebox.showinfo(APP, "已导出 %s\n%d × %d px" % (d, im.width, im.height))
        except Exception:
            messagebox.showerror(APP, traceback.format_exc())

    def export_view(self):
        if self._last is None:
            self._render()
        if self._last is None:
            return
        d = filedialog.asksaveasfilename(parent=self.root, defaultextension=".png",
                                         filetypes=[("PNG", "*.png")], initialfile="sem_view.png")
        if d:
            self._last.save(d)
            self.status("当前视图已保存: %s" % d)

    def save_project(self):
        base = os.path.splitext(os.path.basename(self.path))[0] if self.path else "sem"
        d = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json",
                                         filetypes=[("测量工程", "*.json")], initialfile=base + "_measure.json")
        if not d:
            return
        try:
            with open(d, "w", encoding="utf-8") as f:
                json.dump(dict(app=APP, version=VERSION, path=self.path, page=self.page,
                               nm_per_px=self.nm, style=self.st,
                               view=dict(z=self.z, ox=self.ox, oy=self.oy),
                               doc=self.doc.to_dict()), f, ensure_ascii=False, indent=1)
            self.status("工程已保存: %s" % d)
        except Exception:
            messagebox.showerror(APP, traceback.format_exc())

    def open_project(self):
        d = filedialog.askopenfilename(parent=self.root, filetypes=[("测量工程", "*.json")])
        if not d:
            return
        try:
            with open(d, encoding="utf-8") as f:
                o = json.load(f)
            if o.get("path") and os.path.exists(o["path"]):
                self.open_image(o["path"], o.get("page", 0))
            elif self.src is None:
                messagebox.showwarning(APP, "工程里的图片路径不存在, 请再按 Ctrl+O 打开图片")
            self.snapshot()
            self.doc = Doc.from_dict(o.get("doc", {}))
            self._sync_classes()
            self.nm = o.get("nm_per_px") or self.nm
            for k, v in (o.get("style") or {}).items():
                if k in self.st:
                    self.st[k] = v
            self.v_lw.set(self.st["lw"])
            self.v_al.set(self.st["alpha"])
            self.v_br.set(self.st["bright"])
            self.v_ct.set(self.st["contrast"])
            for k, w in self.chk.items():
                w.set(self.st[k])
            vw = o.get("view") or {}
            try:
                if vw.get("z") and self.src is not None:
                    self.z = max(ZMIN, min(ZMAX, float(vw["z"])))
                    self.ox, self.oy = float(vw.get("ox") or 0), float(vw.get("oy") or 0)
                    self._clamp()
                    self._fitted = True
            except Exception:
                pass
            self.refresh()
            self.status("工程已载入: %s (%d 边)" % (os.path.basename(d), len(self.doc.edges)))
        except Exception:
            messagebox.showerror(APP, traceback.format_exc())

    def show_help(self):
        w = tk.Toplevel(self.root)
        w.title("%s 快捷键" % APP)
        w.geometry("820x700")
        t = tk.Text(w, wrap="word", font=("Microsoft YaHei", 11), padx=14, pady=10)
        t.insert("1.0", HELP)
        t.config(state="disabled")
        t.pack(fill="both", expand=True)
        ttk.Button(w, text="关闭 (Esc)", command=w.destroy).pack(pady=5)
        w.bind("<Escape>", lambda e: w.destroy())

    def quit(self):
        self.root.destroy()

    # ---------- 键盘 ----------
    def on_key(self, ev):
        try:
            cls = ev.widget.winfo_class()
        except Exception:
            return
        if cls in ("Entry", "TEntry", "Text", "Listbox", "TCombobox", "TSpinbox", "Menu", "Message"):
            return
        if self.modal is not None:
            try:
                if self.modal.winfo_exists():
                    return
            except Exception:
                self.modal = None
            self.modal = None
        K, ctrl, shift = ev.keysym, bool(ev.state & 0x00004), bool(ev.state & 0x00001)
        if K == "F1":
            self.show_help()
        elif ctrl and K in ("o", "O") and shift:
            self.open_project()
        elif ctrl and K in ("w", "W") and shift:
            self.export_view()
        elif ctrl and K in ("z", "Z"):
            self.undo_do()
        elif ctrl and K in ("y", "Y"):
            self.redo_do()
        elif ctrl and K in ("j", "J"):
            self.join_sel()
        elif ctrl and K in ("d", "D"):
            self.dup_sel()
        elif ctrl and K in ("a", "A"):
            self.select_all()
        elif ctrl and K in ("s", "S"):
            self.save_project()
        elif ctrl and K in ("e", "E"):
            self.export_csv_btn()
        elif ctrl and K in ("q", "Q"):
            self.quit()
        elif ctrl and K in ("o", "O"):
            self.open_dialog()
        elif K == "Delete":
            self.delete_sel()
        elif K == "BackSpace":
            if self.draft and len(self.draft["vids"]) > 1:
                v = self.draft["vids"].pop()
                if not any(v in (a, b) for a, b in self.doc.edges.values()):
                    self.doc.vertices.pop(v, None)
                self.redraw()
            else:
                self.cancel_draft()
        elif K == "Escape":
            self.pending2p = None
            if self.place is not None:
                self.place = None
                self.status("已取消放置")
                self.redraw()
            if self.drag and self._drag_base and self.drag[0] in ("v", "m", "rot", "scl"):
                self.doc = Doc.from_dict(self._drag_base)
                self._drag_base = None
                self._drag_moved = False
                self._drag_note = ""
                self.drag = None
                self.status("已取消本次拖动")
                self.refresh()
            self.cancel_draft()
        elif K in ("Return", "KP_Enter"):
            self.finish_draft()
        elif ctrl and K == "1":
            self.zoom_to(1.0)
        elif K in ("1", "2", "3", "4", "5", "6", "7", "8", "9"):
            self.set_cls(int(K) - 1)
        elif K in ("v", "V"):
            self.set_tool("sel")
        elif K in ("l", "L"):
            self.set_tool("line")
        elif K in ("p", "P"):
            self.set_tool("poly")
        elif K in ("h", "H"):
            self.set_tool("pan")
        elif K in ("k", "K"):
            self.start_2pt()
        elif K in ("q", "Q"):
            self.auto_scale()
        elif K in ("m", "M"):
            self.merge_pts()
        elif K == "S" and shift:
            self.scale_sel()
        elif K in ("s", "S") and not ctrl:
            self.v_snap.set(not self.v_snap.get())
            self.status("端点吸附 %s" % ("开" if self.v_snap.get() else "关"))
        elif K in ("n", "N"):
            self.poly_dialog()
        elif K in ("t", "T"):
            self.open_stats()
        elif K in ("g", "G"):
            self._tog("show_grid")
        elif K in ("i", "I"):
            self._tog("show_len")
        elif K in ("x", "X"):
            self._tog("show_vtx")
        elif K in ("a", "A") and not ctrl:
            self._tog("show_ang")
        elif K in ("j", "J") and not ctrl:
            self._tog("show_idx")
        elif K in ("b", "B"):
            self._tog("show_scalebar")
        elif K == "0":
            self.fit()
        elif K in ("plus", "equal", "KP_Add"):
            self.zoom_step(1.25)
        elif K in ("minus", "underscore", "KP_Subtract"):
            self.zoom_step(1 / 1.25)
        elif K == "bracketleft":
            self.v_lw.set(max(1, self.v_lw.get() - 1))
            self._sty("lw")
        elif K == "bracketright":
            self.v_lw.set(min(14, self.v_lw.get() + 1))
            self._sty("lw")
        elif K in ("comma", "less"):
            self.v_al.set(round(max(0.1, self.v_al.get() - 0.05), 2))
            self._sty("alpha")
        elif K in ("period", "greater"):
            self.v_al.set(round(min(1.0, self.v_al.get() + 0.05), 2))
            self._sty("alpha")
        elif K == "Next":
            self.set_page(self.page + 1)
        elif K == "Prior":
            self.set_page(self.page - 1)
        elif K == "Left":
            self.pan(-30 if shift else -6, 0)
        elif K == "Right":
            self.pan(30 if shift else 6, 0)
        elif K == "Up":
            self.pan(0, -30 if shift else -6)
        elif K == "Down":
            self.pan(0, 30 if shift else 6)
        else:
            return

    # ---------- 供对话框用 ----------
    def focus_box(self, x0, y0, x1, y1, z=None):
        self.hi_box = (x0, y0, x1, y1)
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        self.z = max(self.z, min(ZMAX, z or min(1200.0 / w, 500.0 / h)))
        self.ox = x0 + w / 2.0 - self.cw() / self.z / 2.0
        self.oy = y0 + h / 2.0 - self.ch() / self.z / 2.0
        self._clamp()
        self.redraw()


# ============================================================================
# 9. 比例尺识别对话框
# ============================================================================
class ScaleDialog(tk.Toplevel):
    def __init__(self, app, cands):
        tk.Toplevel.__init__(self, app.root)
        self.app = app
        self.cands = cands
        app.modal = self
        self.cur = cands[0]
        self.title("自动识别比例尺 — 共 %d 个候选" % len(cands))
        self.geometry("660x470")
        self.resizable(False, False)
        top = ttk.Frame(self)
        top.pack(fill="both", expand=True, padx=10, pady=(8, 2))
        ttk.Label(top, text="图中这些「高亮长条 / 等距刻线栅栏」像比例尺, 选中一个并填入它代表的长度:").pack(anchor="w")
        self.lb = tk.Listbox(top, height=9, font=("Microsoft YaHei", 10))
        self.lb.pack(fill="both", expand=True, pady=4)
        for c in cands:
            self.lb.insert("end", self.desc(c))
        for seq in ("<<ListboxSelect>>", "<KeyRelease>", "<ButtonRelease-1>"):
            self.lb.bind(seq, self.on_pick)
        self.lb.selection_set(0)
        r = ttk.Frame(self)
        r.pack(fill="x", padx=10, pady=4)
        self.mode = tk.StringVar(value="total")
        self.rb1 = ttk.Radiobutton(r, text="整条 =", variable=self.mode, value="total", command=self.on_mode)
        self.rb2 = ttk.Radiobutton(r, text="每格(刻线间距) =", variable=self.mode, value="cell", command=self.on_mode)
        self.rb1.pack(side="left")
        self.rb2.pack(side="left", padx=10)
        self.e = ttk.Entry(r, width=10, font=("Consolas", 11))
        self.e.insert(0, "500")
        self.e.pack(side="left")
        self.unit = ttk.Combobox(r, values=["nm", "um"], width=5, state="readonly")
        self.unit.set("nm")
        self.unit.pack(side="left", padx=6)
        self.e.bind("<Return>", lambda e: self.apply())
        r2 = ttk.Frame(self)
        r2.pack(fill="x", padx=10, pady=4)
        ttk.Button(r2, text="应用 (Enter)", command=self.apply).pack(side="left")
        ttk.Button(r2, text="改用两点定标 K", command=self.k2).pack(side="left", padx=6)
        ttk.Button(r2, text="取消 (Esc)", command=self.destroy).pack(side="left")
        self.info = ttk.Label(self, text="", foreground="#0b5c8a", justify="left")
        self.info.pack(anchor="w", padx=12, pady=(0, 4), fill="x")
        if self.app.nm:
            self.info.config(text="当前 1 px = %.4f nm" % self.app.nm)
        self.on_mode()
        self.on_pick()
        self.bind("<Escape>", lambda e: self.destroy())
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.lift()
        self.grab_set()
        self.e.focus_set()

    def _close(self):
        self.app.hi_box = None
        self.app.modal = None
        self.app.redraw()
        self.destroy()

    def desc(self, c):
        if c["kind"] == "solid":
            return "实心条 %d×%d px  可量 %.1f px  @(%d,%d)  实心度%.2f" % (
                c["w"], c["h"], c["span_px"], c["x0"], c["y0"], c["fill"])
        return "刻度尺 %d×%d px  %d 格  每格 %.2f px  总 %.1f px  @(%d,%d)" % (
            c["w"], c["h"], c["ncell"], c["step_px"], c["span_px"], c["x0"], c["y0"])

    def base_px(self):
        return self.cur["step_px"] if self.mode.get() == "cell" else self.cur["span_px"]

    def on_mode(self):
        if self.cur["kind"] == "solid":
            self.mode.set("total")
            self.rb1.config(state="normal")
            self.rb2.config(state="disabled")
        else:
            self.rb2.config(state="normal")

    def on_pick(self, *a):
        s = self.lb.curselection()
        if not s:
            return
        self.cur = self.cands[s[0]]
        self.on_mode()
        self.app.focus_box(self.cur["x0"], self.cur["y0"], self.cur["x1"], self.cur["y1"])
        self.update_info()

    def update_info(self):
        try:
            v = float(self.e.get())
        except Exception:
            self.info.config(text="请输入数值")
            return
        if v <= 0 or self.base_px() <= 0:
            return
        k = 1000.0 if self.unit.get() == "um" else 1.0
        self.info.config(text="→ 1 px = %.4f nm   (%.2f %s / %.1f px)   %s"
                         % (v * k / self.base_px(), v, self.unit.get(), self.base_px(), self.desc(self.cur)))

    def apply(self):
        self.cur = self.cands[self.lb.curselection()[0]] if self.lb.curselection() else self.cur
        try:
            v = float(self.e.get())
        except Exception:
            self.info.config(text="请输入数值")
            return
        if v <= 0:
            return
        base = self.base_px()
        k = 1000.0 if self.unit.get() == "um" else 1.0
        d = self.desc(self.cur)
        self._close()
        self.app.apply_scale(v * k / base, "自动识别 " + d)

    def k2(self):
        self._close()
        self.app.start_2pt()


# ============================================================================
# 10. 类别管理 / 插入多边形 / 缩放形状
# ============================================================================
class ClassDialog(tk.Toplevel):
    def __init__(self, app):
        tk.Toplevel.__init__(self, app.root)
        self.app = app
        self.title("类别管理 — 名称可改, 统计 / CSV 同步")
        self.geometry("440x400")
        self.resizable(False, False)
        app.modal = self
        top = ttk.Frame(self)
        top.pack(fill="both", expand=True, padx=10, pady=(8, 2))
        ttk.Label(top, text="名称任填; 双击某项可重命名; 键 1-9 依次对应前 9 个类别").pack(anchor="w")
        self.lb = tk.Listbox(top, height=11, font=("Microsoft YaHei", 10), activestyle="dotbox")
        self.lb.pack(fill="both", expand=True, pady=4)
        self.lb.bind("<Double-Button-1>", lambda e: self.ren())
        r = ttk.Frame(self)
        r.pack(fill="x", padx=10, pady=4)
        ttk.Label(r, text="名称").pack(side="left")
        self.e = ttk.Entry(r, width=20)
        self.e.pack(side="left", padx=4)
        self.e.bind("<Return>", lambda e: self.add())
        ttk.Button(r, text="新增", command=self.add).pack(side="left", padx=1)
        ttk.Button(r, text="重命名", command=self.ren).pack(side="left", padx=1)
        ttk.Button(r, text="删除", command=self.del_).pack(side="left", padx=1)
        r2 = ttk.Frame(self)
        r2.pack(fill="x", padx=10, pady=(2, 8))
        ttk.Label(r2, text="删除类别时, 其边归入第 1 类", foreground="#777").pack(side="left")
        ttk.Button(r2, text="关闭 (Esc)", command=self._close).pack(side="right")
        self.fresh()
        self.bind("<Escape>", lambda e: self._close())
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.grab_set()
        self.e.focus_set()

    def _close(self):
        self.app.modal = None
        self.destroy()

    def fresh(self):
        self.lb.delete(0, "end")
        doc = self.app.doc
        cnt = {}
        for c in doc.cls.values():
            cnt[c] = cnt.get(c, 0) + 1
        for i, n in enumerate(doc.classes):
            self.lb.insert("end", "%d. %-14s  (%d 边)" % (i + 1, n, cnt.get(i, 0)))

    def _sel(self):
        s = self.lb.curselection()
        return int(s[0]) if s else None

    def add(self):
        if self.app.class_add(self.e.get()):
            self.e.delete(0, "end")
            self.fresh()

    def ren(self):
        i = self._sel()
        if i is None:
            return
        nm = simpledialog.askstring(APP, "类别 %d 新名称:" % (i + 1),
                                    initialvalue=self.app.doc.classes[i], parent=self)
        if nm and self.app.class_set(i, nm):
            self.fresh()

    def del_(self):
        i = self._sel()
        if i is None:
            return
        if i == 0:
            messagebox.showinfo(APP, "第 1 类作为「未分类」保留, 不能删除", parent=self)
            return
        if not messagebox.askyesno(APP, "删除类别「%s」?\n它的边将归入「%s」"
                                   % (self.app.doc.classes[i], self.app.doc.classes[0]), parent=self):
            return
        if self.app.class_del(i):
            self.fresh()


class PolyDialog(tk.Toplevel):
    def __init__(self, app):
        tk.Toplevel.__init__(self, app.root)
        self.app = app
        self.title("插入闭合多边形")
        self.geometry("500x360")
        self.resizable(False, False)
        app.modal = self
        f = ttk.Frame(self)
        f.pack(fill="both", expand=True, padx=12, pady=10)
        ttk.Label(f, text="模板").grid(row=0, column=0, sticky="w", pady=3)
        self.v_tpl = tk.StringVar(value=POLY_PRESETS[0][0])
        cb = ttk.Combobox(f, textvariable=self.v_tpl, state="readonly", width=30,
                          values=[p[0] for p in POLY_PRESETS])
        cb.grid(row=0, column=1, columnspan=2, sticky="w", pady=3)
        cb.bind("<<ComboboxSelected>>", lambda e: self.on_tpl())
        ttk.Label(f, text="内角(°)").grid(row=1, column=0, sticky="w", pady=3)
        self.v_ang = tk.StringVar()
        e1 = ttk.Entry(f, textvariable=self.v_ang, width=34, font=("Consolas", 10))
        e1.grid(row=1, column=1, columnspan=2, sticky="w", pady=3)
        e1.bind("<KeyRelease>", lambda e: self.check())
        ttk.Label(f, text="边长").grid(row=2, column=0, sticky="w", pady=3)
        self.v_side = tk.StringVar(value="100")
        e2 = ttk.Entry(f, textvariable=self.v_side, width=10, font=("Consolas", 10))
        e2.grid(row=2, column=1, sticky="w", pady=3)
        e2.bind("<KeyRelease>", lambda e: self.check())
        self.v_unit = tk.StringVar(value=app.st["unit"] if app.nm else "px")
        cu = ttk.Combobox(f, textvariable=self.v_unit, width=5, state="readonly", values=["nm", "um", "px"])
        cu.grid(row=2, column=2, sticky="w", pady=3)
        cu.bind("<<ComboboxSelected>>", lambda e: self.check())
        ttk.Label(f, text="旋转(°)").grid(row=3, column=0, sticky="w", pady=3)
        self.v_rot = tk.StringVar(value="0")
        e3 = ttk.Entry(f, textvariable=self.v_rot, width=10, font=("Consolas", 10))
        e3.grid(row=3, column=1, sticky="w", pady=3)
        e3.bind("<KeyRelease>", lambda e: self.check())
        self.lbl = ttk.Label(f, text="", foreground="#0b5c8a", justify="left")
        self.lbl.grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 2))
        ttk.Label(f, text="点「放置」后在图上单击落点; Esc / 右键取消。放置后可用 Shift+S 改大小、"
                          "拖端点微调, 1-9 归类", foreground="#777", wraplength=460,
                  justify="left").grid(row=5, column=0, columnspan=3, sticky="w", pady=(2, 6))
        r = ttk.Frame(f)
        r.grid(row=6, column=0, columnspan=3, sticky="we", pady=6)
        ttk.Button(r, text="放置 (Enter)", command=self.ok).pack(side="left")
        ttk.Button(r, text="取消 (Esc)", command=self._close).pack(side="left", padx=8)
        self.on_tpl()
        self.bind("<Return>", lambda e: self.ok())
        self.bind("<Escape>", lambda e: self._close())
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.grab_set()

    def _close(self):
        self.app.modal = None
        self.destroy()

    def on_tpl(self):
        for name, ang in POLY_PRESETS:
            if name == self.v_tpl.get() and ang:
                self.v_ang.set(",".join("%g" % a for a in ang))
        self.check()

    def build(self):
        try:
            ang = [float(t) for t in self.v_ang.get().replace("，", ",").replace(";", ",").replace(" ", ",").split(",") if t.strip()]
        except Exception:
            self.lbl.config(text="内角格式: 90, 63.5, 143, 63.5")
            return None
        if not (3 <= len(ang) <= 12) or any(not (0 < a < 180) for a in ang):
            self.lbl.config(text="需要 3-12 个 0-180° 之间的内角")
            return None
        need = 180.0 * (len(ang) - 2)
        if abs(sum(ang) - need) > 0.6:
            self.lbl.config(text="%d 边形内角和须为 %.0f°, 当前 %.2f°" % (len(ang), need, sum(ang)))
            return None
        try:
            side = float(self.v_side.get())
            rot = float(self.v_rot.get() or 0)
        except Exception:
            self.lbl.config(text="边长 / 旋转角须为数字")
            return None
        if side <= 0:
            self.lbl.config(text="边长须 > 0")
            return None
        u = self.v_unit.get()
        if u == "px":
            px = side
        else:
            if not self.app.nm:
                self.lbl.config(text="尚未定标: 请先用 Q/K 定标, 或把单位选为 px")
                return None
            px = side * (1000.0 if u == "um" else 1.0) / self.app.nm
        try:
            pts = polygon_from_angles(ang, px, rot)
        except ValueError as ex:
            self.lbl.config(text=str(ex))
            return None
        self.lbl.config(text="%d 点 | 内角和 %.1f° | 边长 %.1f px | 外接尺度 %.1f px | 中心落点"
                        % (len(pts), sum(ang), px, 2 * max(math.hypot(x, y) for x, y in pts)))
        return pts

    def check(self):
        self.build()

    def ok(self):
        pts = self.build()
        if pts:
            self._close()
            self.app.begin_place(pts)


class ScaleShapeDialog(tk.Toplevel):
    def __init__(self, app, vs):
        tk.Toplevel.__init__(self, app.root)
        self.app, self.vs = app, set(vs)
        self.title("缩放选中形状")
        self.geometry("430x250")
        self.resizable(False, False)
        app.modal = self
        doc = app.doc
        self.eids = [e for e, (a, b) in doc.edges.items() if a in self.vs and b in self.vs]
        self.mean_px = (sum(doc.edge_len(e) for e in self.eids) / len(self.eids)) if self.eids else 0.0
        f = ttk.Frame(self)
        f.pack(fill="both", expand=True, padx=12, pady=10)
        ttk.Label(f, text="对象: %d 个端点 / %d 条边 | 平均边长 %s"
                  % (len(self.vs), len(self.eids),
                     fmt_len(self.mean_px, app.nm, app.st["unit"]))).pack(anchor="w")
        r = ttk.Frame(f)
        r.pack(fill="x", pady=8)
        ttk.Label(r, text="缩放倍数").pack(side="left")
        self.v_k = tk.StringVar(value="1.000")
        e = ttk.Entry(r, textvariable=self.v_k, width=10, font=("Consolas", 10))
        e.pack(side="left", padx=4)
        e.bind("<KeyRelease>", lambda ev: self.check())
        ttk.Label(r, text="或 目标平均边长").pack(side="left", padx=(12, 0))
        self.v_t = tk.StringVar(value="")
        e2 = ttk.Entry(r, textvariable=self.v_t, width=10, font=("Consolas", 10))
        e2.pack(side="left", padx=4)
        e2.bind("<KeyRelease>", lambda ev: self.check())
        self.v_u = tk.StringVar(value=app.st["unit"])
        cu = ttk.Combobox(r, textvariable=self.v_u, width=4, state="readonly", values=["nm", "um", "px"])
        cu.pack(side="left")
        cu.bind("<<ComboboxSelected>>", lambda ev: self.check())
        self.lbl = ttk.Label(f, text="", foreground="#0b5c8a", justify="left")
        self.lbl.pack(anchor="w", pady=6)
        r2 = ttk.Frame(f)
        r2.pack(fill="x", pady=6)
        ttk.Button(r2, text="应用 (Enter)", command=self.ok).pack(side="left")
        ttk.Button(r2, text="取消 (Esc)", command=self._close).pack(side="left", padx=8)
        self.check()
        self.bind("<Return>", lambda ev: self.ok())
        self.bind("<Escape>", lambda ev: self._close())
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.grab_set()
        e.focus_set()

    def _close(self):
        self.app.modal = None
        self.destroy()

    def factor(self):
        t = self.v_t.get().strip()
        if t:
            try:
                v = float(t)
            except Exception:
                return None
            u = self.v_u.get()
            if self.mean_px <= 0:
                return None
            if u == "px":
                px = v
            else:
                if not self.app.nm:
                    return None
                px = v * (1000.0 if u == "um" else 1.0) / self.app.nm
            return px / self.mean_px
        try:
            return float(self.v_k.get())
        except Exception:
            return None

    def check(self):
        k = self.factor()
        if k is None or k <= 0:
            self.lbl.config(text="请输入正数")
            return
        self.lbl.config(text="→ 缩放 ×%.4f, 新平均边长 %s"
                        % (k, fmt_len(self.mean_px * k, self.app.nm, self.app.st["unit"])))

    def ok(self):
        k = self.factor()
        if k is None or k <= 0:
            return
        self._close()
        if not self.app.scale_apply(self.vs, k):
            self.app.status("缩放系数为 1, 无变化")


# ============================================================================
# 11. 统计窗口
# ============================================================================
class StatsWindow(tk.Toplevel):
    def __init__(self, app):
        tk.Toplevel.__init__(self, app.root)
        self.app = app
        self.title("测量统计 — 汇总 / 边 / 形状 / 面 / 直方图")
        self.geometry("940x640")
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=6, pady=(6, 0))
        self.nb = nb
        f = ttk.Frame(nb)
        nb.add(f, text=" 汇总 ")
        self.txt = tk.Text(f, font=("Consolas", 11), wrap="none")
        self.txt.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(f, command=self.txt.yview)
        sb.pack(side="right", fill="y")
        self.txt.config(yscrollcommand=sb.set)
        self.tvS = self._tree(nb, "形状", ["名称", "类型", "类别", "边数", "顶点数", "面数", "总边长"])
        self.tvE = self._tree(nb, "边", ["边", "形状", "类别", "端点", "长度"])
        self.tvF = self._tree(nb, "面", ["面", "类别", "边数", "周长", "面积", "内角(min/mean/max)"])
        f4 = ttk.Frame(nb)
        nb.add(f4, text=" 直方图 ")
        self.hc = tk.Canvas(f4, bg="#15181d", highlightthickness=0)
        self.hc.pack(fill="both", expand=True)
        self.hc.bind("<Configure>", lambda e: self.hist())
        bf = ttk.Frame(self)
        bf.pack(fill="x", padx=6, pady=6)
        ttk.Button(bf, text="复制汇总", command=app.copy_summary).pack(side="left")
        ttk.Button(bf, text="导出 CSV", command=app.export_csv_btn).pack(side="left", padx=6)
        ttk.Button(bf, text="导出标注图", command=app.export_img).pack(side="left", padx=6)
        ttk.Label(bf, text="拖动滑块或改标注会实时刷新本窗口").pack(side="left", padx=10)
        ttk.Button(bf, text="关闭", command=self.destroy).pack(side="right")
        self.bind("<Escape>", lambda e: self.destroy())
        self.fill()

    def _tree(self, nb, title, cols):
        f = ttk.Frame(nb)
        nb.add(f, text=" %s " % title)
        tv = ttk.Treeview(f, columns=cols, show="headings", height=20)
        for c in cols:
            tv.heading(c, text=c)
            tv.column(c, width=110, anchor="center", stretch=True)
        vs = ttk.Scrollbar(f, command=tv.yview)
        tv.config(yscrollcommand=vs.set)
        tv.pack(side="left", fill="both", expand=True)
        vs.pack(side="right", fill="y")
        return tv

    def fill(self):
        a = self.app
        L, s = summary_lines(a.doc, a.nm, a.st["unit"])
        u, au = uname(a.st["unit"]), aname(a.st["unit"])
        if not a.nm:
            u = au = "px"
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", "\n".join(L))
        for tv in (self.tvS, self.tvE, self.tvF):
            for i in tv.get_children():
                tv.delete(i)
        for sh in s["shapes"]:
            self.tvS.insert("", "end", values=[sh["name"], sh["kind"], self.app.doc.cls_name(sh["cls"]),
                                               sh["n_edge"], sh["n_vtx"], sh["n_face"],
                                               fmt_len(sh["total_px"], a.nm, a.st["unit"])])
        for d in s["edges"]:
            self.tvE.insert("", "end", values=[d["eid"], d["shape"], self.app.doc.cls_name(d["cls"]),
                                               "#%d–#%d" % (d["v1"], d["v2"]),
                                               fmt_len(d["px"], a.nm, a.st["unit"])])
        for f in s["faces"]:
            ag = list(f["angles"].values())
            self.tvF.insert("", "end", values=[f["name"], self.app.doc.cls_name(f["cls"]), f["nv"],
                                               fmt_len(f["perim_px"], a.nm, a.st["unit"]),
                                               "%.1f %s" % (to_area(f["area_px"], a.nm, a.st["unit"]), au),
                                               "%.0f / %.0f / %.0f°" % (min(ag), np.mean(ag), max(ag)) if ag else "-"])

    def hist(self):
        c = self.hc
        c.delete("all")
        W, H = c.winfo_width(), c.winfo_height()
        if W < 80 or H < 80:
            return
        a = self.app
        vals = [to_unit(d["px"], a.nm, a.st["unit"]) for d in a.doc.stats()["edges"]]
        if not vals:
            c.create_text(W / 2, H / 2, text="没有测量数据", fill="#888", font=("Microsoft YaHei", 12))
            return
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-9:
            hi = lo + 1
        n = max(4, min(HIST_BINS, int(math.ceil(math.log2(len(vals)) + 1)) * 2))
        cnt, ed = np.histogram(vals, bins=n, range=(lo, hi))
        ml, mr, mt, mb = 56, 16, 22, 46
        pw, ph = W - ml - mr, H - mt - mb
        mx = int(max(cnt)) or 1
        bw = pw / float(n)
        c.create_line(ml, mt, ml, mt + ph, fill="#777")
        c.create_line(ml, mt + ph, ml + pw, mt + ph, fill="#777")
        for i in range(0, mx + 1, max(1, int(math.ceil(mx / 6.0)))):
            y = mt + ph - ph * i / float(mx)
            c.create_line(ml - 4, y, ml, y, fill="#777")
            c.create_text(ml - 8, y, text=str(i), fill="#bbb", anchor="e", font=("Consolas", 9))
        for i, k in enumerate(cnt):
            h = ph * k / float(mx)
            x0 = ml + i * bw
            c.create_rectangle(x0 + 1, mt + ph - h, x0 + bw - 1, mt + ph, fill="#2e7fbf", outline="#a8dcff")
            if k:
                c.create_text(x0 + bw / 2, mt + ph - h - 9, text=str(k), fill="#d5ecff", font=("Consolas", 9))
        for i in range(n + 1):
            if i % max(1, n // 7) == 0 or i == n:
                c.create_text(ml + i * bw, mt + ph + 12, text="%.4g" % ed[i], fill="#aaa",
                              font=("Consolas", 9), anchor="center")
        c.create_text(ml + pw / 2, H - 14,
                      text="边长分布 (%s)   n=%d  均值=%.2f  σ=%.2f  中位=%.2f  范围=%.2f~%.2f"
                           % (uname(a.st["unit"]) if a.nm else "px", len(vals), np.mean(vals),
                              np.std(vals, ddof=1) if len(vals) > 1 else 0.0, np.median(vals), lo, hi),
                      fill="#d5ecff", font=("Microsoft YaHei", 10))


# ============================================================================
# 11. 自检(无界面)
# ============================================================================
def _synth(path):
    rng = np.random.default_rng(7)
    a = rng.normal(90, 14, (480, 640)).clip(0, 255).astype(np.uint8)
    for _ in range(90):
        cx, cy = int(rng.uniform(30, 600)), int(rng.uniform(30, 400))
        r = int(rng.uniform(8, 16))
        cv2.circle(a, (cx, cy), r, int(rng.uniform(160, 200)), -1)
        cv2.ellipse(a, (cx + 6, cy - 5), (max(2, r // 2), max(2, r // 3)), 30, 0, 360, 215, -1)
    a[430:480, :] = 45
    a[444, 100:261] = 252
    a[440:449, 100:103] = 252
    a[440:449, 258:261] = 252
    for i in range(6):
        x = 400 + i * 20
        a[396:406, x:x + 3] = 252
    a[404:407, 400:503] = 252
    Image.fromarray(a, "L").save(path, save_all=True,
                                 append_images=[Image.fromarray(np.maximum(a - 15, 0), "L")],
                                 compression="tiff_lzw")


def selftest(out="sm_test"):
    _fix_console()
    d = os.path.dirname(os.path.abspath(out)) or "."
    tmp = os.path.join(d, "_sm_synth.tif")
    _synth(tmp)
    print("[1] TIFF 多页 / 16bit 读入")
    p0, p1 = load_page(tmp, 0), load_page(tmp, 1)
    assert p0["n_frames"] == 2 and p1["page"] == 1 and p0["gray"].shape == (480, 640)
    t16 = os.path.join(d, "_sm_16.tif")
    Image.fromarray((np.random.default_rng(1).uniform(4000, 60000, (60, 80))).astype(np.uint16), "I;16").save(t16)
    g = load_page(t16, 0)["gray"]
    assert g.dtype == np.uint8 and g.max() > 200, "16bit 未正确拉伸"
    print("    2 页 OK  页尺寸 %dx%d  16bit 拉伸 OK" % (p0["w"], p0["h"]))

    print("[2] 比例尺自动识别 → 像素")
    cands = detect_scale_bars(p0["gray"])
    solid = [c for c in cands if c["kind"] == "solid"]
    ruler = [c for c in cands if c["kind"] == "ruler"]
    assert solid, "未找到实心条"
    b = max(solid, key=lambda c: c["score"])
    print("    实心条 %.1f px (真值 161.0)" % b["span_px"])
    assert abs(b["span_px"] - 161) <= 2
    assert ruler, "未找到刻度尺"
    r = max(ruler, key=lambda c: c["score"])
    print("    刻度尺 %d 格, 每格 %.2f px (真值 20.0)" % (r["ncell"], r["step_px"]))
    assert abs(r["step_px"] - 20) <= 1.0
    nm = 500.0 / b["span_px"]
    print("    -> 1 px = %.4f nm ; 分辨率元数据: %s" % (nm, load_page(tmp, 0)["scale"]))
    print("    直方图 nice: %g nm 对应 %.1f px" % (nice_nm(nm), nice_nm(nm) / nm))
    fence = np.full((480, 640), 60, np.uint8)
    for i in range(9):
        fence[420:438, 300 + i * 20:303 + i * 20] = 252
    fc = [c for c in detect_scale_bars(fence) if c["kind"] == "ruler"]
    assert fc, "未识别分离刻线栅栏 (S4800 式)"
    f = max(fc, key=lambda c: c["score"])
    print("    分离刻线栅栏 %d 格 每格 %.2f px 总 %.1f px (真值 20 / 160)" % (f["ncell"], f["step_px"], f["span_px"]))
    assert abs(f["step_px"] - 20) <= 0.6 and abs(f["span_px"] - 160) <= 1.5 and f["ncell"] == 8

    print("[3] 端点 / 边 / 闭合面 / 共享端点连多边")
    doc = Doc()
    tri = [(100, 100), (180, 104), (142, 168)]
    vs = [doc.add_vertex(*p) for p in tri]
    for a, bx in zip(vs, vs[1:] + [vs[0]]):
        doc.add_edge(a, bx)
    far = doc.add_vertex(180, 40)
    doc.add_edge(vs[1], far)
    assert doc.near_vertex(180.4, 103.6, 9.0 / 2.0) == vs[1], "端点吸附失败"
    cs = doc.components()
    assert len(cs) == 1, "三角+尾巴应连通为 1 个形状"
    c = cs[0]
    assert len(c.faces) == 1 and len(c.faces[0]["v"]) == 3, "应识别出 1 个三角面, 实为 %d" % len(c.faces)
    f = doc.face_list()[0]
    exp_per = sum(dist(tri[i], tri[(i + 1) % 3]) for i in range(3))
    assert abs(f["perim_px"] - exp_per) < 1e-6, "周长不符"
    assert abs(f["area_px"] - 2636.0) < 2.0, "面积不符: %.1f" % f["area_px"]
    assert c.kind == "多面体(1面)", c.kind
    print("    %s: 边 %d 条, 面周长 %.2f px = %.2f nm, 面积 %.1f px2, 内角 %s"
          % (c.kind, len(c.eids), f["perim_px"], f["perim_px"] * nm, f["area_px"],
             ["%.0f" % x for x in sorted(f["angles"].values())]))
    print("    整个形状总边长 %.2f px (含尾巴)" % doc.comp_len(c))
    n0 = len(doc.vertices)
    doc.add_vertex(180.2, 104.1)
    assert doc.merge_close(1.0) == 1 and len(doc.vertices) == n0, "重叠端点合并失败"
    doc.add_edge(vs[0], far)
    assert len(doc.components()[0].faces) == 2, "加对角线应拆出 2 个面"
    print("    合并重叠端点 OK | 加一条对角线 -> %d 个面 %s"
          % (len(doc.components()[0].faces), [round(x["area_px"]) for x in doc.face_list()]))

    print("[4] 统计")
    s = doc.stats()
    doc.cls[4] = 1
    L, _ = summary_lines(doc, nm, "nm")
    for x in L[:14]:
        print("    " + x)
    assert s["n_edge"] == 5 and s["n_face"] == 2
    Lp, _ = summary_lines(doc, None, "nm")
    assert "未定标" in Lp[0] + Lp[1], "未定标应提示"

    print("[5] CSV / 工程 JSON / 标注图")
    for f_ in export_csv(doc, nm, out, "nm"):
        with open(f_, encoding="utf-8-sig") as fh:
            print("    %-26s %s" % (os.path.basename(f_), fh.readline().strip()[:72]))
    pj = out + "_proj.json"
    json.dump(dict(path=tmp, page=1, nm_per_px=nm, style=STYLE, doc=doc.to_dict()),
              open(pj, "w", encoding="utf-8"), ensure_ascii=False)
    back = Doc.from_dict(json.load(open(pj, encoding="utf-8"))["doc"])
    assert back.edges == doc.edges and len(back.vertices) == len(doc.vertices), "工程往返失败"
    src = load_page(tmp, 1)
    arr = src["color"] if src["color"] is not None else cv2.cvtColor(src["gray"], cv2.COLOR_GRAY2RGB)
    compose_full(arr, back, dict(STYLE, lw=3), nm, 1.0).save(out + "_annotated.png")
    compose_full(arr, back, dict(STYLE), nm, 2.0).save(out + "_annotated2x.tif", compression="tiff_lzw")
    print("    标注图: %s.png / %s2x.tif (%d×%d 原图)" % (out, out, src["w"], src["h"]))

    print("[6] 多边形模板 / 类别改名与持久化")
    sq = polygon_from_angles((90, 90, 90, 90), 100)
    assert len(sq) == 4 and abs(poly_area(sq) - 10000) < 1e-6
    for i in range(4):
        assert abs(angle_at(sq[i - 1], sq[i], sq[(i + 1) % 4]) - 90) < 1e-6
    q = polygon_from_angles((90, 63.5, 143, 63.5), 80, 17)
    angs = [angle_at(q[i - 1], q[i], q[(i + 1) % 4]) for i in range(4)]
    sides = [dist(q[i], q[(i + 1) % 4]) for i in range(4)]
    tgt = (90, 63.5, 143, 63.5)
    assert any(max(abs(angs[(i + j) % 4] - tgt[j]) for j in range(4)) < 1e-6 for i in range(4))
    assert abs(sum(sides) / 4 - 80) < 1e-6
    try:
        polygon_from_angles((90, 63.5, 143, 60), 80)
        raise AssertionError("内角和不是 360° 时应当报错")
    except ValueError:
        pass
    print("    正方形 100px 面积 10000.0 px²; 四边形内角 %s 边长 %s 平均 80px (旋转 17°)"
          % (["%.1f" % a for a in angs], ["%.1f" % v for v in sides]))
    d3 = Doc()
    d3.classes[1] = "测试类别"
    d3.classes.append("新加类别")
    d3b = Doc.from_dict(d3.to_dict())
    assert d3b.classes[1] == "测试类别" and d3b.classes[-1] == "新加类别"
    print("    类别改名/新增随工程 JSON 往返 OK: %s" % "/".join(d3b.classes[:3]))
    print("\n自检通过 ✓  1 px = %.4f nm, 面面积误差 < 2 px²" % nm)


# ============================================================================
# 12. 入口
# ============================================================================
def _fix_console():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description=APP)
    ap.add_argument("img", nargs="?", help="图片路径")
    ap.add_argument("--page", type=int, default=0, help="TIFF 页码")
    ap.add_argument("--nm", type=float, default=None, help="预设 1 px = ? nm")
    ap.add_argument("--selftest", action="store_true", help="无界面自检")
    ap.add_argument("--out", default="sm_test", help="自检输出前缀")
    ap.add_argument("--autoclose", type=float, default=0, help="N 秒后自动关闭")
    a = ap.parse_args()
    _fix_console()
    if a.selftest:
        selftest(a.out)
        return
    root = tk.Tk()
    try:
        root.call("tk", "scaling", 1.12)
        root.option_add("*Font", ("Microsoft YaHei", 10))
    except Exception:
        pass
    app = App(root, path=a.img, autoclose=a.autoclose)
    if a.img:
        app.set_page(a.page)
    if a.nm:
        app.apply_scale(a.nm, "命令行")
    root.mainloop()


if __name__ == "__main__":
    main()
