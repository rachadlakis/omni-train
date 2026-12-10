"""Draws the SVG figures used by docs/DEVICE_MESH_EXPLAINED.md.

Pure Python, no dependencies:  python docs/images/mesh/make_figures.py
Writes a light set here and a dark set in dark/ (the same drawings, colours swapped by DARK below).
"""

from __future__ import annotations

import re
from pathlib import Path

OUT = Path(__file__).resolve().parent

# One colour per mesh axis, used everywhere in the doc.
DP, TP, PP, CP, EP = "#2563eb", "#ea580c", "#16a34a", "#9333ea", "#db2777"
INK, MUTED, FAINT, LINE = "#0f172a", "#475569", "#94a3b8", "#cbd5e1"
GPU_FILL, CARD = "#f8fafc", "#ffffff"
WEIGHT, DATA = "#334155", "#0d9488"
PIECES = ["#3b82f6", "#f59e0b", "#10b981", "#ef4444"]  # four distinct "values"
PANEL, BAR, DP_TINT, TP_TINT = "#f1f5f9", "#e2e8f0", "#eff6ff", "#fff7ed"
GOOD, BAD, SUMC, ON = "#15803d", "#b91c1c", "#1e293b", "#fff"   # ON = text on a coloured block

# Light colour -> dark colour. Every colour in a figure is one of the names above, so the dark set
# is the light SVG with these swapped (all at once, so no colour is mapped twice).
DARK = {
    CARD: "#0d1117", GPU_FILL: "#161b22", PANEL: "#1c2128", BAR: "#30363d", LINE: "#30363d",
    INK: "#e6edf3", MUTED: "#9da7b3", FAINT: "#6e7681", WEIGHT: "#cbd5e1", DATA: "#2dd4bf",
    DP: "#58a6ff", TP: "#fb923c", PP: "#3fb950", CP: "#c084fc", EP: "#f472b6",
    DP_TINT: "#0f1d33", TP_TINT: "#2a1709", GOOD: "#3fb950", BAD: "#f85149",
    SUMC: "#e6edf3", ON: "#0d1117",
}
SANS = "Inter, Segoe UI, Helvetica, Arial, sans-serif"
MONO = "JetBrains Mono, Consolas, Menlo, monospace"


# ----------------------------------------------------------------- primitives
def svg(w: int, h: int, body: list[str]) -> str:
    defs = "".join(
        f'<marker id="ah{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
        for i, c in enumerate([INK, DP, TP, PP, CP, EP, MUTED]))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{SANS}"><defs>{defs}</defs>'
            f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="14" fill="{CARD}" stroke="{LINE}"/>'
            + "".join(body) + "</svg>\n")


ARROW = {INK: 0, DP: 1, TP: 2, PP: 3, CP: 4, EP: 5, MUTED: 6}


def rect(x, y, w, h, fill="none", stroke="none", rx=6, sw=1.5, dash=None, opacity=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' fill-opacity="{opacity}"' if opacity is not None else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{o} '
            f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def text(x, y, s, size=14, anchor="start", weight=400, fill=INK, mono=False, italic=False):
    fam = f' font-family="{MONO}"' if mono else ""
    it = ' font-style="italic"' if italic else ""
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
            f'fill="{fill}"{fam}{it}>{s}</text>')


def line(x1, y1, x2, y2, stroke=INK, sw=1.5, dash=None, arrow=False, both=False):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = ""
    if arrow:
        m = f' marker-end="url(#ah{ARROW[stroke]})"'
        if both:
            m += f' marker-start="url(#ah{ARROW[stroke]})"'
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{d}{m}/>'


def path(d, stroke=INK, sw=1.5, dash=None, arrow=False, fill="none"):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#ah{ARROW[stroke]})"' if arrow else ""
    return f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}{m}/>'


def gpu(x, y, w, h, rank, sub=None, stroke=LINE, fill=GPU_FILL, size=20):
    out = [rect(x, y, w, h, fill, stroke, rx=8, sw=1.5),
           text(x + w / 2, y + h / 2 + (0 if sub else 7), str(rank), size, "middle", 700, INK, mono=True)]
    if sub:
        out.append(text(x + w / 2, y + h / 2 + 20, sub, 11, "middle", 400, MUTED, mono=True))
    return out


def save(name: str, w: int, h: int, body: list[str]) -> None:
    light = svg(w, h, body)
    (OUT / name).write_text(light)
    pattern = re.compile("|".join(re.escape(f'"{c}"') for c in DARK))
    dark = pattern.sub(lambda m: f'"{DARK[m.group(0)[1:-1]]}"', light)
    (OUT / "dark").mkdir(exist_ok=True)
    (OUT / "dark" / name).write_text(dark)
    print("wrote", name, "(light + dark)")


# ----------------------------------------------------------------- figure 1
def fig_ranks_to_grid():
    W, H = 920, 400
    b = [text(30, 40, "A device mesh is just the list of ranks, reshaped and given axis names", 18, weight=700)]
    # flat list
    b.append(text(30, 78, "torchrun starts 8 processes = 8 ranks: a flat list", 14, fill=MUTED))
    bw, gap, x0 = 70, 12, 150
    for r in range(8):
        b += gpu(x0 + r * (bw + gap), 92, bw, 48, r)
    # arrow + label
    b.append(line(460, 152, 460, 205, INK, 2, arrow=True))
    b.append(text(480, 176, "reshape(2, 4)", 15, weight=700, mono=True))
    b.append(text(480, 196, 'axis names = ("dp", "tp")', 13, fill=MUTED, mono=True))
    # grid
    cw, ch, gx, gy = 110, 62, 250, 250
    for t in range(4):
        b.append(text(gx + t * (cw + 12) + cw / 2, gy - 10, f"tp = {t}", 13, "middle", 700, TP))
    for d in range(2):
        b.append(text(gx - 16, gy + d * (ch + 12) + ch / 2 + 5, f"dp = {d}", 13, "end", 700, DP))
        for t in range(4):
            b += gpu(gx + t * (cw + 12), gy + d * (ch + 12), cw, ch, d * 4 + t, f"(dp={d}, tp={t})")
    b.append(text(gx + 4 * (cw + 12) + 10, gy + 30, "rank = dp × 4 + tp", 14, weight=700, mono=True))
    b.append(text(gx + 4 * (cw + 12) + 10, gy + 52, "every rank gets", 13, fill=MUTED))
    b.append(text(gx + 4 * (cw + 12) + 10, gy + 70, "one coordinate per axis", 13, fill=MUTED))
    save("01_ranks_to_grid.svg", W, H, b)


# ----------------------------------------------------------------- figure 2
def _grid2x4(b, gx, gy, cw=78, ch=52, gap=16):
    for d in range(2):
        for t in range(4):
            b += gpu(gx + t * (cw + gap), gy + d * (ch + gap), cw, ch, d * 4 + t)
    return cw, ch, gap


def fig_rows_and_columns():
    W, H = 960, 372
    b = [text(30, 40, "Each axis becomes a family of process groups", 18, weight=700)]
    # left: TP groups = rows
    gx, gy = 70, 110
    b.append(text(gx, 82, "Fix dp, vary tp  →  2 TP groups", 15, weight=700, fill=TP))
    cw, ch, gap = _grid2x4(b, gx, gy)
    for d in range(2):
        b.append(rect(gx - 6, gy + d * (ch + gap) - 4, 4 * cw + 3 * gap + 12, ch + 8, "none", TP, rx=12, sw=3))
        b.append(text(gx + 4 * (cw + gap) + 8, gy + d * (ch + gap) + ch / 2 + 5,
                      "{0,1,2,3}" if d == 0 else "{4,5,6,7}", 13, fill=TP, mono=True, weight=700))
    # right: DP groups = columns
    gx2 = 580
    b.append(text(gx2, 82, "Fix tp, vary dp  →  4 DP groups", 15, weight=700, fill=DP))
    _grid2x4(b, gx2, gy)
    for t in range(4):
        b.append(rect(gx2 + t * (cw + gap) - 4, gy - 6, cw + 8, 2 * ch + gap + 12, "none", DP, rx=12, sw=3))
        b.append(text(gx2 + t * (cw + gap) + cw / 2, gy + 2 * ch + gap + 30, f"{{{t},{t + 4}}}", 13,
                      "middle", 700, DP, mono=True))
    b.append(text(W / 2, 330, "Rule: a group = the ranks that differ in exactly ONE coordinate.", 15,
                  "middle", 700))
    b.append(text(W / 2, 352, "A collective on axis \"tp\" runs inside every TP group at the same time, "
                  "each group on its own data.", 13, "middle", fill=MUTED))
    save("02_rows_and_columns.svg", W, H, b)


# ----------------------------------------------------------------- figure 3
def _gpu_with_blocks(b, x, y, i, blocks, w=84, h=50):
    b.append(rect(x, y, w, h, GPU_FILL, LINE, rx=8))
    b.append(text(x + w / 2, y - 6, f"GPU {i}", 11, "middle", 700, MUTED))
    n = len(blocks)
    bw = 16
    total = n * bw + (n - 1) * 3
    bx = x + (w - total) / 2
    for k, (color, label) in enumerate(blocks):
        b.append(rect(bx + k * (bw + 3), y + 12, bw, 26, color, "none", rx=3))
        if label:
            b.append(text(bx + k * (bw + 3) + bw / 2, y + 30, label, 10, "middle", 700, ON))


def fig_collectives():
    W, row_h, top = 1100, 118, 70
    rows = [
        ("all-reduce", "everyone ends with the SUM", "DP gradients, TP layer outputs",
         [[(PIECES[i], "")] for i in range(4)], [[(SUMC, "Σ")] for _ in range(4)]),
        ("all-gather", "everyone ends with ALL pieces", "FSDP weights, SP, CP keys/values",
         [[(PIECES[i], "")] for i in range(4)], [[(PIECES[k], "") for k in range(4)] for _ in range(4)]),
        ("reduce-scatter", "sum, then each keeps ONE piece", "FSDP / ZeRO gradients, SP",
         [[(PIECES[k], "") for k in range(4)] for _ in range(4)], [[(PIECES[i], "Σ")] for i in range(4)]),
        ("all-to-all", "piece j of GPU i goes to GPU j", "EP token routing, Ulysses SP",
         [[(PIECES[i], str(k)) for k in range(4)] for i in range(4)],
         [[(PIECES[k], str(j)) for k in range(4)] for j in range(4)]),
        ("send / recv", "one GPU hands data to one other", "PP activations, CP ring attention",
         None, None),
    ]
    H = top + row_h * len(rows) + 10
    bx, ax, step, gw = 330, 730, 90, 82
    b = [text(30, 38, "The five collectives a mesh axis is used for (4 GPUs in one group)", 18, weight=700),
         text(bx, 62, "before", 12, "start", 700, FAINT), text(ax, 62, "after", 12, "start", 700, FAINT)]
    for r, (name, what, used, before, after) in enumerate(rows):
        y = top + r * row_h
        if r:
            b.append(line(24, y - 4, W - 24, y - 4, LINE, 1))
        b.append(text(30, y + 30, name, 17, weight=700, mono=True))
        b.append(text(30, y + 52, what, 13))
        b.append(text(30, y + 72, "used for: " + used, 12, fill=MUTED, italic=True))
        if before is None:  # send/recv
            for i in range(4):
                _gpu_with_blocks(b, bx + i * step, y + 26, i, [(PIECES[0], "")] if i < 2 else [], w=gw)
            for k in range(3):
                x1, x2 = bx + k * step + gw / 2 + 14, bx + (k + 1) * step + gw / 2 - 14
                c, d = (INK, None) if k == 0 else (MUTED, "4 3")
                b.append(path(f"M{x1},{y + 76} Q{(x1 + x2) / 2},{y + 100} {x2},{y + 78}", c, 2.2, dash=d, arrow=True))
            b.append(text(ax, y + 46, "a chain 0 → 1 → 2 → 3 (pipeline stages)", 12, fill=MUTED))
            b.append(text(ax, y + 64, "or a ring 0 → 1 → 2 → 3 → 0 (ring attention)", 12, fill=MUTED))
            continue
        for i in range(4):
            _gpu_with_blocks(b, bx + i * step, y + 26, i, before[i], w=gw)
            _gpu_with_blocks(b, ax + i * step, y + 26, i, after[i], w=gw)
        b.append(line(bx + 3 * step + gw + 8, y + 51, ax - 8, y + 51, INK, 2, arrow=True))
    save("03_collectives.svg", W, H, b)


# ----------------------------------------------------------------- figure 4
def _two_nodes(b, ox, oy, ranks_fn, title, good):
    nw, nh = 400, 150
    b.append(text(ox, oy - 14, title, 16, weight=700, fill=GOOD if good else BAD))
    pos = {}
    for n in range(2):
        nx = ox + n * (nw + 50)
        b.append(rect(nx, oy, nw, nh, PANEL, FAINT, rx=12))
        b.append(text(nx + nw - 12, oy + 22, f"node {n}", 13, "end", weight=700, fill=MUTED))
        # NVLink bar
        b.append(rect(nx + 20, oy + 112, nw - 40, 10, BAR, "none", rx=5))
        b.append(text(nx + nw / 2, oy + 141, "NVLink  ~900 GB/s", 12, "middle", 700, MUTED))
        for g in range(4):
            gx, gy = nx + 22 + g * 92, oy + 36
            r = n * 4 + g
            label, sub = ranks_fn(r)
            b += gpu(gx, gy, 76, 60, label, sub)
            pos[label] = (gx, gy)
    # InfiniBand
    mx = ox + nw + 25
    b.append(line(ox + nw, oy + 75, ox + nw + 50, oy + 75, MUTED, 3, dash="2 4"))
    b.append(text(mx, oy + nh + 22, "InfiniBand ~50 GB/s per GPU", 12, "middle", 700, MUTED))
    return pos


def fig_hardware():
    W, H = 920, 590
    b = [text(30, 38, "Axis order decides which axis travels over the slow wire", 18, weight=700)]
    # good: mesh (dp=2, tp=4): rank = dp*4+tp; TP group = node
    pos = _two_nodes(b, 30, 92, lambda r: (r, f"dp{r // 4} tp{r % 4}"), "✓  mesh (dp=2, tp=4): TP innermost", True)
    for n in range(2):
        x0, y0 = pos[n * 4]
        b.append(rect(x0 - 6, y0 - 6, 3 * 92 + 76 + 12, 72, "none", TP, rx=12, sw=3))
    b.append(text(30, 300, "TP (talks every layer) stays on NVLink. Only DP (once per step, overlapped) crosses nodes.",
                  13, fill=MUTED))
    # bad: mesh (tp=4, dp=2): rank = tp*2+dp; TP group = {0,2,4,6}, {1,3,5,7}
    pos = _two_nodes(b, 30, 372, lambda r: (r, f"tp{r // 2} dp{r % 2}"), "✗  mesh (tp=4, dp=2): TP outermost", False)
    for r in (0, 2, 4, 6):
        x0, y0 = pos[r]
        b.append(rect(x0 - 4, y0 - 4, 84, 68, "none", TP, rx=10, sw=3))
    b.append(text(30, 572, "TP group {0,2,4,6} (and {1,3,5,7}) crosses nodes: every layer waits on InfiniBand.",
                  13, fill=BAD, weight=700))
    save("04_hardware.svg", W, H, b)


# ----------------------------------------------------------------- figure 5
def fig_what_each_gpu_holds():
    rows = [
        ("DP", DP, "copy model, split batch"),
        ("FSDP", DP, "shard model, split batch"),
        ("TP", TP, "split every layer's width"),
        ("PP", PP, "split the layers"),
        ("CP", CP, "split each sequence"),
        ("EP", EP, "split the experts (MoE)"),
    ]
    W, rh, top, cw, x0 = 1000, 88, 96, 186, 222
    H = top + rh * len(rows) + 40
    b = [text(30, 38, "What GPU i holds under each parallelism (4 GPUs)", 18, weight=700),
         text(30, 60, "left of each cell = weights (4 layers),  right = data (4 sequences of the batch)", 13,
              fill=MUTED)]
    for g in range(4):
        b.append(text(x0 + g * cw + cw / 2 - 8, top - 12, f"GPU {g}", 13, "middle", 700, MUTED))
    for r, (name, color, desc) in enumerate(rows):
        y = top + r * rh
        b.append(rect(24, y + 4, W - 48, rh - 8, GPU_FILL if r % 2 == 0 else CARD, "none", rx=8))
        b.append(text(36, y + 38, name, 20, weight=800, fill=color))
        b.append(text(36, y + 60, desc, 12, fill=MUTED))
        for g in range(4):
            cx = x0 + g * cw
            # weights: 4 layer bars, each 64 wide
            for L in range(4):
                ly = y + 16 + L * 14
                full = (name in ("DP", "CP", "EP")) or (name == "PP" and L == g)
                if name in ("FSDP", "TP"):
                    b.append(rect(cx, ly, 64, 10, "none", FAINT, rx=2, sw=1, dash="3 2"))
                    b.append(rect(cx + g * 16, ly, 16, 10, WEIGHT, "none", rx=2))
                elif full:
                    if name == "EP":
                        b.append(rect(cx, ly, 28, 10, WEIGHT, "none", rx=2))
                        for e in range(4):
                            b.append(rect(cx + 32 + e * 8, ly, 6, 10, EP if e == g else "none",
                                          "none" if e == g else FAINT, rx=1, sw=1))
                    else:
                        b.append(rect(cx, ly, 64, 10, WEIGHT, "none", rx=2))
                else:
                    b.append(rect(cx, ly, 64, 10, "none", FAINT, rx=2, sw=1, dash="3 2"))
            # data: 4 sequences
            dx = cx + 80
            for s in range(4):
                sy = y + 16 + s * 14
                b.append(rect(dx, sy, 80, 10, "none", FAINT, rx=2, sw=1, dash="3 2"))
                if name in ("DP", "FSDP", "EP"):
                    if s == g:
                        b.append(rect(dx, sy, 80, 10, DATA, "none", rx=2))
                elif name in ("TP", "PP"):
                    b.append(rect(dx, sy, 80, 10, DATA, "none", rx=2))
                elif name == "CP":
                    b.append(rect(dx + g * 20, sy, 20, 10, DATA, "none", rx=2))
    y = top + rh * len(rows) + 22
    b.append(rect(36, y - 10, 24, 10, WEIGHT, "none", rx=2))
    b.append(text(66, y, "weights held", 12, fill=MUTED))
    b.append(rect(180, y - 10, 24, 10, DATA, "none", rx=2))
    b.append(text(210, y, "data processed", 12, fill=MUTED))
    b.append(rect(330, y - 10, 24, 10, "none", FAINT, rx=2, sw=1, dash="3 2"))
    b.append(text(360, y, "not held / not seen", 12, fill=MUTED))
    b.append(rect(510, y - 10, 6, 10, EP, "none", rx=1))
    b.append(text(522, y, "this GPU's expert (EP: attention is copied, experts are split)", 12, fill=MUTED))
    save("05_what_each_gpu_holds.svg", W, H, b)


# ----------------------------------------------------------------- figure 6
def fig_3d_mesh():
    W, H = 1100, 470
    b = [text(30, 38, "16 GPUs, 2 nodes, mesh (dp=2, pp=2, tp=4): rank = dp·8 + pp·4 + tp", 18, weight=700)]
    nw, cw, ch, gap = 500, 86, 58, 12
    pos = {}
    for d in range(2):
        nx, ny = 30 + d * (nw + 40), 80
        b.append(rect(nx, ny, nw, 290, PANEL, FAINT, rx=14))
        b.append(text(nx + 14, ny + 24, f"node {d}  =  dp = {d}   (one full copy of a 32-layer model)", 14, weight=700, fill=DP))
        for p in range(2):
            ry = ny + 52 + p * 116
            b.append(text(nx + 14, ry + ch / 2 + 5, f"pp={p}", 12, weight=700, fill=PP))
            b.append(text(nx + 14, ry + ch / 2 + 21, "layers " + ("0-15" if p == 0 else "16-31"), 10, fill=MUTED))
            for t in range(4):
                gx = nx + 104 + t * (cw + gap)
                r = d * 8 + p * 4 + t
                b += gpu(gx, ry, cw, ch, r, f"tp{t}")
                pos[r] = (gx, ry)
            b.append(rect(nx + 98, ry - 6, 4 * cw + 3 * gap + 12, ch + 12, "none", TP, rx=12, sw=2.5))
        for t in range(4):
            gx, gy = pos[d * 8 + t]
            b.append(line(gx + cw / 2, gy + ch + 8, gx + cw / 2, gy + 116 - 10, PP, 2.5, arrow=True))
    # DP example link 5 <-> 13
    (x0, y0), (x1, y1) = pos[5], pos[13]
    b.append(path(f"M{x0 + cw / 2},{y0 + ch + 2} C{x0 + 120},{y0 + 170} {x1 - 40},{y1 + 170} {x1 + cw / 2},{y1 + ch + 2}",
                  DP, 2.5, dash="7 5"))
    b.append(text(W / 2, 404, "DP group {5, 13}: same pp, same tp, different node", 13, "middle", 700, DP))
    leg = [(TP, "TP group = a row (4 GPUs, NVLink): all-reduce inside every layer"),
           (PP, "PP pair = a column inside a node: send activations forward, gradients back"),
           (DP, "DP pair = same seat on the other node: all-reduce gradients once per step")]
    for i, (c, s) in enumerate(leg):
        b.append(rect(40 + i * 360, 432, 14, 14, c, "none", rx=3))
        b.append(text(60 + i * 360, 444, s.split(":")[0], 12, weight=700, fill=c))
    b.append(text(W / 2, 464, "Count: 4 TP groups, 8 PP pairs, 8 DP pairs. Every GPU is in exactly one of each.", 12,
                  "middle", fill=MUTED))
    save("06_3d_mesh_16gpus.svg", W, H, b)


# ----------------------------------------------------------------- figure 7
def fig_tricks():
    W, H = 1000, 380
    b = [text(30, 38, "Three ways a new parallelism joins a mesh without a new axis", 18, weight=700)]
    pw = 310
    # (a) multiplex
    x, y = 30, 70
    b.append(text(x, y, "1. Multiplex: share an axis", 15, weight=700))
    b.append(text(x, y + 20, "SP and TP take turns on the tp group", 12, fill=MUTED))
    segs = [("norm", TP, "SP"), ("attention", TP, "TP"), ("norm", TP, "SP"), ("MLP", TP, "TP")]
    sx = x
    for s, c, tag in segs:
        w = 56 if s == "norm" else 90
        b.append(rect(sx, y + 46, w - 4, 40, TP if tag == "TP" else TP_TINT, TP, rx=6, sw=2,
                      dash=None if tag == "TP" else "5 3"))
        b.append(text(sx + (w - 4) / 2, y + 71, s, 11, "middle", 700, ON if tag == "TP" else TP))
        b.append(text(sx + (w - 4) / 2, y + 104, "split " + ("heads" if tag == "TP" else "seq"), 10, "middle",
                      fill=MUTED))
        sx += w
    b.append(rect(x, y + 124, 286, 34, TP_TINT, TP, rx=8, sw=2))
    b.append(text(x + 143, y + 146, 'one axis: "tp"  (same 4 GPUs)', 12, "middle", 700, TP, mono=True))
    b.append(text(x, y + 190, "Never both at once, so no extra GPUs", 12, fill=MUTED))
    b.append(text(x, y + 208, "and no extra mesh dimension.", 12, fill=MUTED))
    # (b) flatten
    x = 30 + pw + 20
    b.append(text(x, y, "2. Flatten: merge two axes", 15, weight=700))
    b.append(text(x, y + 20, "dp × cp becomes one group for gradients", 12, fill=MUTED))
    for d in range(2):
        for c in range(2):
            b += gpu(x + 40 + c * 70, y + 44 + d * 56, 60, 46, d * 2 + c, size=16)
    b.append(text(x + 20, y + 72, "dp0", 11, "end", 700, DP))
    b.append(text(x + 20, y + 128, "dp1", 11, "end", 700, DP))
    b.append(text(x + 70, y + 40, "cp0", 11, "middle", 700, CP))
    b.append(text(x + 140, y + 40, "cp1", 11, "middle", 700, CP))
    b.append(line(x + 190, y + 95, x + 220, y + 95, INK, 2, arrow=True))
    for k in range(4):
        b += gpu(x + 230, y + 30 + k * 40, 50, 34, k, size=14)
    b.append(rect(x + 224, y + 24, 62, 166, "none", DP, rx=10, sw=2.5))
    b.append(text(x + 255, y + 208, '"dp_cp"', 12, "middle", 700, DP, mono=True))
    b.append(text(x, y + 236, "CP ranks share weights, so their grads", 12, fill=MUTED))
    b.append(text(x, y + 254, "average together with DP.", 12, fill=MUTED))
    # (c) split
    x = 30 + 2 * (pw + 20)
    b.append(text(x, y, "3. Split: carve out of an axis", 15, weight=700))
    b.append(text(x, y + 20, "dp = 4 seen as (dp/ep = 2) × (ep = 2)", 12, fill=MUTED))
    for k in range(4):
        gx = x + 10 + k * 72
        b += gpu(gx, y + 44, 62, 46, k, "E0 E1" if k % 2 == 0 else "E2 E3", size=16)
    b.append(rect(x + 4, y + 38, 140, 58, "none", EP, rx=10, sw=2.5))
    b.append(rect(x + 148, y + 38, 140, 58, "none", EP, rx=10, sw=2.5))
    # same-expert pairs
    b.append(path(f"M{x + 41},{y + 92} C{x + 41},{y + 160} {x + 185},{y + 160} {x + 185},{y + 92}", DP, 2, dash="5 4"))
    b.append(path(f"M{x + 113},{y + 92} C{x + 113},{y + 140} {x + 257},{y + 140} {x + 257},{y + 92}", DP, 2, dash="5 4"))
    b.append(text(x, y + 190, "EP groups {0,1} {2,3} (pink): all-to-all tokens.", 12, fill=MUTED))
    b.append(text(x, y + 208, "Same-expert pairs {0,2} {1,3} (blue): sync", 12, fill=MUTED))
    b.append(text(x, y + 226, "expert gradients. 4 experts, 2 per GPU.", 12, fill=MUTED))
    save("07_tricks.svg", W, H, b)


# ----------------------------------------------------------------- figure 8
def fig_omnitrain():
    W, H = 940, 380
    b = [text(30, 38, "omni-train strategy: 5d, grid [dp, pp, cp, tp] = [2, 2, 1, 2] on 8 GPUs", 18, weight=700),
         text(30, 60, "configs/llm_5d_tp_pp_dp_8gpu.yaml  ·  omni_train/parallelism/process_groups.py", 12,
              fill=MUTED, mono=True)]
    cw, ch = 96, 58
    pos = {}
    for d in range(2):
        bx = 30 + d * 450
        b.append(rect(bx, 84, 420, 220, DP_TINT, DP, rx=14, sw=2))
        b.append(text(bx + 14, 108, f"dp = {d}   (model copy {d}, its own half of the batch)", 13, weight=700, fill=DP))
        for p in range(2):
            ry = 124 + p * 92
            b.append(text(bx + 18, ry + 26, f"pp = {p}", 12, weight=700, fill=PP))
            b.append(text(bx + 18, ry + 42, "first half" if p == 0 else "second half", 10, fill=MUTED))
            b.append(text(bx + 18, ry + 55, "of the layers", 10, fill=MUTED))
            for t in range(2):
                r = d * 4 + p * 2 + t
                gx = bx + 120 + t * (cw + 14)
                b += gpu(gx, ry, cw, ch, r, f"d{d} p{p} t{t}")
                pos[r] = (gx, ry)
            b.append(rect(bx + 114, ry - 6, 2 * cw + 26, ch + 12, "none", TP, rx=12, sw=2.5))
            b.append(text(bx + 114 + 2 * cw + 34, ry + ch / 2 + 4, "TP", 12, weight=700, fill=TP))
        for t in range(2):
            gx, gy = pos[d * 4 + t]
            b.append(line(gx + cw / 2, gy + ch + 7, gx + cw / 2, gy + 92 - 8, PP, 2.5, arrow=True))
    for i, (name, groups, c) in enumerate([("tp_group", "{0,1} {2,3} {4,5} {6,7}", TP),
                                           ("pp_group", "{0,2} {1,3} {4,6} {5,7}", PP),
                                           ("dp_group", "{0,4} {1,5} {2,6} {3,7}", DP),
                                           ("dp_cp_group", "= dp_group, because cp = 1", DP)]):
        x, y = 30 + (i % 2) * 450, 334 + (i // 2) * 24
        b.append(text(x, y, name, 13, weight=700, fill=c, mono=True))
        b.append(text(x + 110, y, groups, 13, mono=True))
    save("08_omnitrain_5d_8gpu.svg", W, H, b)


# ----------------------------------------------------------------- figure 9
def _box(b, x, y, w, h, title, sub=None, stroke=LINE, fill=GPU_FILL, color=INK):
    b.append(rect(x, y, w, h, fill, stroke, rx=10, sw=2))
    b.append(text(x + w / 2, y + (h / 2 + 5 if not sub else h / 2 - 3), title, 14, "middle", 700, color))
    if sub:
        b.append(text(x + w / 2, y + h / 2 + 16, sub, 12, "middle", 400, MUTED, mono=True))


def fig_decision():
    W, H = 960, 640
    b = [text(30, 38, "Choosing the axes, one question at a time", 18, weight=700)]
    qx, qw, ax_, aw, h = 40, 340, 470, 450, 60
    rows = [70, 170, 270]
    _box(b, qx, rows[0], qw, h, "Model + AdamW fit on one GPU?", stroke=INK)
    _box(b, ax_, rows[0], aw, h, "DP (DDP)", "mesh (dp)", stroke=DP, color=DP)
    _box(b, qx, rows[1], qw, h, "Fits in one node if sharded?", stroke=INK)
    _box(b, ax_, rows[1], aw, h, "FSDP, or TP inside the node", "mesh (dp_shard)  or  (dp, tp)", stroke=TP, color=TP)
    _box(b, qx, rows[2], qw, h, "TP inside the node + PP across nodes", "mesh (dp, pp, tp)", stroke=PP, color=PP)
    for y in rows[:2]:
        b.append(line(qx + qw, y + h / 2, ax_ - 2, y + h / 2, INK, 2, arrow=True))
        b.append(text((qx + qw + ax_) / 2, y + h / 2 - 8, "yes", 12, "middle", 700, MUTED))
        b.append(line(qx + qw / 2, y + h, qx + qw / 2, y + 100 - 2, INK, 2, arrow=True))
        b.append(text(qx + qw / 2 + 10, y + h + 26, "no", 12, "start", 700, MUTED))
    b.append(line(30, 360, W - 30, 360, LINE, 1.5, dash="6 5"))
    b.append(text(W / 2, 384, "then, whichever you picked:", 13, "middle", 700, MUTED))
    _box(b, qx, 400, qw, h, "Very long sequences?", stroke=INK)
    _box(b, ax_, 400, aw, h, "add cp, right next to tp", "(dp, pp, cp, tp)", stroke=CP, color=CP)
    _box(b, qx, 490, qw, h, "Mixture-of-Experts model?", stroke=INK)
    _box(b, ax_, 490, aw, h, "carve ep out of dp", "dp = (dp/ep) × ep", stroke=EP, color=EP)
    for y in (400, 490):
        b.append(line(qx + qw, y + h / 2, ax_ - 2, y + h / 2, INK, 2, arrow=True))
        b.append(text((qx + qw + ax_) / 2, y + h / 2 - 8, "yes", 12, "middle", 700, MUTED))
    b.append(line(qx + qw / 2, 460, qx + qw / 2, 488, INK, 2, arrow=True))
    b.append(line(qx + qw / 2, 550, qx + qw / 2, 578, INK, 2, arrow=True))
    b.append(text(qx + qw / 2 + 10, 478, "either way", 12, "start", 700, MUTED))
    _box(b, qx, 580, W - 80, 44, "Check: dp × pp × cp × tp = num_gpus, and tp ≤ GPUs per node", stroke=GOOD,
         color=GOOD)
    save("09_decision_flow.svg", W, H, b)


if __name__ == "__main__":
    fig_ranks_to_grid()
    fig_rows_and_columns()
    fig_collectives()
    fig_hardware()
    fig_what_each_gpu_holds()
    fig_3d_mesh()
    fig_tricks()
    fig_omnitrain()
    fig_decision()
