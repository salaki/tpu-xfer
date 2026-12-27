"""Writes the README's charts as SVG files next to this script, from a CSV of measured rates.

Usage: python -I docs/img/make_charts.py [DATA.csv]    (DATA.csv defaults to data/pairs.csv)

Each row of the CSV is one pair against one baseline; a pair with two baselines has two rows.
The columns are pair, tpu_xfer_gb_s, baseline, baseline_gb_s, ratio, size, date and
release_bar_met. Rates and ratios are drawn as the strings the CSV holds, so a figure on a chart is
the figure in the README's table. The release bar is a ratio of at least BAR, which the generator
checks against release_bar_met. Standard library only.
"""

import argparse
import csv
import datetime
import math
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
BAR = 0.8
SETUP = "TPU v5p-16, two hosts, one NIC each"
NOT_GUARANTEES = "These are the rates we measured, not guarantees."
DATA_NOTE = "Data: docs/img/data/pairs.csv. The README table is the source."
FONT = "system-ui, 'Segoe UI', Helvetica, Arial, sans-serif"

# One light card behind every chart, so the colours read on a light and on a dark page alike.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#898781"
BORDER = "#c3c2b7"
TPU_XFER = "#2a78d6"
BASELINE = "#eb6834"
MISS = "#d03b3b"
D_FILL = "#256abf"
R_FILL = "#9ec5f4"
P_FILL = "#cde2fb"

# The left edge of each chart's plot and the width of its plot, with the labels ending left of it.
WIDTH = 900
LABEL_X = 330
PLOT_X = 344
PLOT_W = 470
PITCH = 34

PANELS = ("Host memory and HBM", "Across hosts and GCS reads", "Disk and GCS writes")

ONE_HOST = (
    ("pageable", "D D D D R"),
    ("pinned", "D D D D D"),
    ("disk", "D D R - R"),
    ("object", "D D R - R"),
    ("HBM", "R D R - -"),
)
ACROSS_HOSTS = (
    ("peer host memory", "D D R R"),
    ("peer HBM", "P P P+R P+R"),
)
LEGEND = (
    ("D", "one batch on one backend"),
    ("R", "two hops through a ring of local pinned memory"),
    ("P", "the peer stages its HBM through its own pinned ring, then TCP"),
    ("-", "not supported"),
)


@dataclass
class Pair:
    name: str
    rate: str
    date: str
    baselines: list  # (name, rate, ratio) of each baseline, as the CSV holds them
    met: bool

    @property
    def ratio(self):
        return float(self.baselines[0][2])


def load(path):
    pairs = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            met = {"yes": True, "no": False}[row["release_bar_met"]]
            assert (float(row["ratio"]) >= BAR) == met, row
            pair = pairs.get(row["pair"])
            if pair is None:
                pair = Pair(row["pair"], row["tpu_xfer_gb_s"], row["date"], [], True)
                pairs[row["pair"]] = pair
            assert (pair.rate, pair.date) == (row["tpu_xfer_gb_s"], row["date"]), row
            pair.baselines.append((row["baseline"], row["baseline_gb_s"], row["ratio"]))
            pair.met = pair.met and met
    return list(pairs.values())


def dates_of(pairs):
    """The dates of the measurements, earliest first, as "16 December 2026 and 20 December 2026"."""
    dates = {datetime.datetime.strptime(p.date, "%d %B %Y"): p.date for p in pairs}
    return " and ".join(dates[d] for d in sorted(dates))


def panel_of(name):
    src, dst = name.split(" → ", 1)
    if "disk" in name or dst.startswith("GCS"):
        return 2
    if "peer" in src or src == "GCS":
        return 1
    return 0


def nice_axis(top):
    """The (maximum, step) of a value axis that holds `top` and the label after its bar."""
    want = top * 1.15
    unit = 10 ** math.floor(math.log10(want / 4))
    for multiple in (1, 2, 2.5, 5, 10):
        step = multiple * unit
        n = math.ceil(want / step)
        if n <= 7:
            return step * n, step
    raise AssertionError(top)


class Canvas:
    def __init__(self):
        self.parts = []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=12, fill=INK2, weight=None, anchor="start", halo=False):
        attrs = f'x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}"'
        if weight:
            attrs += f' font-weight="{weight}"'
        if anchor != "start":
            attrs += f' text-anchor="{anchor}"'
        if halo:
            attrs += f' stroke="{SURFACE}" stroke-width="3" paint-order="stroke"'
        self.add(f"<text {attrs}>{escape(s)}</text>")

    def line(self, x1, y1, x2, y2, stroke=GRID, width=1):
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"/>'
        )

    def rect(self, x, y, w, h, fill, rx=0, stroke=None):
        attrs = f'x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"'
        if stroke:
            attrs += f' stroke="{stroke}" stroke-width="1"'
        self.add(f"<rect {attrs}/>")

    def hit(self, x, y, w, h):
        """An invisible area that the pointer still hits, so that a row's tooltip shows over it."""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            'fill="none" pointer-events="all"/>'
        )

    def bar(self, x, y, w, h, fill):
        """A horizontal bar from a square baseline end to a data end rounded by 4."""
        assert w > 8, w
        self.add(
            f'<path d="M {x:.1f} {y:.1f} h {w - 4:.1f} a 4 4 0 0 1 4 4 v {h - 8:.1f} '
            f'a 4 4 0 0 1 -4 4 h {4 - w:.1f} z" fill="{fill}"/>'
        )

    def marker(self, x, y, color, hollow, diamond):
        fill, stroke = (SURFACE, color) if hollow else (color, SURFACE)
        if diamond:
            corners = ((x, y - 6.5), (x + 6.5, y), (x, y + 6.5), (x - 6.5, y))
            points = " ".join(f"{px:.1f},{py:.1f}" for px, py in corners)
            shape = f'<polygon points="{points}"'
        else:
            shape = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5"'
        self.add(f'{shape} fill="{fill}" stroke="{stroke}" stroke-width="2"/>')

    def header(self, title, *subtitles):
        self.text(24, 34, title, 18, INK, "600")
        for i, line in enumerate(subtitles):
            self.text(24, 56 + 17 * i, line, 12.5)
        return 56 + 17 * len(subtitles)

    def footer(self, y, *lines):
        for i, line in enumerate(lines):
            self.text(24, y + 17 * i, line, 12, INK if i == 0 else INK2)
        return y + 17 * len(lines)

    def svg(self, width, height, title, desc):
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="{FONT}" role="img" '
            f'aria-labelledby="title desc">\n<title id="title">{escape(title)}</title>\n'
            f'<desc id="desc">{escape(desc)}</desc>\n'
        )
        card = f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="8" '
        card += f'fill="{SURFACE}" stroke="{BORDER}"/>\n'
        return head + card + "\n".join(self.parts) + "\n</svg>\n"


def legend_swatch(c, x, y, color, label):
    c.rect(x, y - 10, 12, 12, color, rx=2)
    c.text(x + 18, y, label, 12)


def throughput(pairs):
    c = Canvas()
    y = c.header(
        "tpu-xfer against its same-job baseline, in GB/s",
        f"Median of 3 timed rounds on {SETUP}; rates on host 0.",
        f"Measured {dates_of(pairs)}.",
        "Each panel has its own scale: read the axis of the panel.",
    )
    legend_swatch(c, 24, y + 26, TPU_XFER, "tpu-xfer")
    legend_swatch(c, 110, y + 26, BASELINE, "Same-job baseline, named under each pair")
    y += 52
    for index, title in enumerate(PANELS):
        members = [p for p in pairs if panel_of(p.name) == index]
        assert members, title
        y = throughput_panel(c, y, title, members)
    end = c.footer(y, NOT_GUARANTEES, DATA_NOTE)
    return c.svg(
        WIDTH,
        end + 16,
        f"tpu-xfer against its same-job baseline in GB/s, {SETUP}",
        "Paired horizontal bars, one pair for each pair of memory kinds, in three panels with "
        "their own scales: host memory and HBM, across hosts and GCS reads, and disk and GCS "
        "writes. The upper bar of each pair is tpu-xfer, the lower is its same-job baseline, and "
        "each bar carries its rate in GB/s.",
    )


def throughput_panel(c, y, title, members):
    c.text(24, y + 14, title, 14, INK, "600")
    top = max(max(float(p.rate), float(p.baselines[0][1])) for p in members)
    axis_max, step = nice_axis(top)

    def x_of(v):
        return PLOT_X + v / axis_max * PLOT_W

    rows_top = y + 28
    rows_bottom = rows_top + PITCH * len(members)
    for i in range(round(axis_max / step) + 1):
        v = round(step * i, 3)
        c.line(x_of(v), rows_top, x_of(v), rows_bottom, GRID if i else BORDER)
        c.text(x_of(v), rows_bottom + 15, f"{v:g}", 11, anchor="middle")
    c.text(PLOT_X + PLOT_W / 2, rows_bottom + 32, "GB/s, higher is better", 11, anchor="middle")
    for i, p in enumerate(members):
        throughput_row(c, p, rows_top + PITCH * i, x_of)
    return rows_bottom + 52


def throughput_row(c, p, top, x_of):
    name, rate, ratio = p.baselines[0]
    c.add("<g>")
    c.add(
        f"<title>{escape(p.name)}: tpu-xfer {p.rate} GB/s; {escape(name)} {rate} GB/s; "
        f"ratio {ratio}x</title>"
    )
    c.hit(24, top, WIDTH - 48, PITCH)
    c.text(LABEL_X, top + 14, p.name, 12, INK, anchor="end")
    c.text(LABEL_X, top + 27, f"vs {name}", 10.5, anchor="end")
    for dy, value, color in ((5, p.rate, TPU_XFER), (16, rate, BASELINE)):
        end = x_of(float(value))
        c.bar(PLOT_X, top + dy, end - PLOT_X, 9, color)
        c.text(end + 6, top + dy + 8, value, 11, INK)
    c.add("</g>")


def ratio_chart(pairs):
    ordered = sorted(pairs, key=lambda p: p.ratio)
    values = [float(r) for p in pairs for _, _, r in p.baselines]
    lo = round(math.floor(min(values) * 10) / 10 - 0.1, 1)
    hi = round(math.ceil(max(values) * 10) / 10 + 0.1, 1)

    def x_of(v):
        return PLOT_X + (v - lo) / (hi - lo) * PLOT_W

    c = Canvas()
    c.header(
        "tpu-xfer's rate as a ratio of the same-job baseline's",
        f"One dot for each pair, on {SETUP}.",
        f"Measured {dates_of(pairs)}.",
        "Median of each round's ratio over 3 timed rounds; 1.0x is the baseline's own rate.",
    )
    c.marker(30, 118, TPU_XFER, False, False)
    c.text(46, 122, f"At or above the {BAR}x release bar", 12)
    c.marker(300, 118, MISS, False, True)
    c.text(316, 122, f"Below the {BAR}x release bar", 12)
    c.marker(30, 138, AXIS, True, False)
    c.text(46, 142, "Ring: the ratio to a second baseline, where the table row lists two", 12)
    rows_top = 184
    rows_bottom = rows_top + 22 * len(ordered)
    for i in range(round((hi - lo) * 10) + 1):
        v = round(lo + i / 10, 1)
        c.line(x_of(v), rows_top, x_of(v), rows_bottom, GRID)
        c.text(x_of(v), rows_bottom + 15, f"{v:.1f}", 11, anchor="middle")
    c.line(x_of(BAR), rows_top - 6, x_of(BAR), rows_bottom, MISS, 1.5)
    c.line(x_of(1.0), rows_top - 6, x_of(1.0), rows_bottom, INK, 1.5)
    c.text(x_of(BAR), rows_top - 12, f"{BAR}x release bar", 11, INK, anchor="middle")
    c.text(x_of(1.0), rows_top - 12, "1.0x baseline", 11, INK, anchor="middle")
    c.text(
        PLOT_X + PLOT_W / 2,
        rows_bottom + 34,
        "tpu-xfer's rate over the baseline's rate (higher is better)",
        11,
        anchor="middle",
    )
    for i, p in enumerate(ordered):
        ratio_row(c, p, rows_top + 22 * i + 11, x_of)
    end = c.footer(rows_bottom + 66, NOT_GUARANTEES, DATA_NOTE)
    return c.svg(
        WIDTH,
        end + 16,
        f"tpu-xfer's rate over its same-job baseline's, {SETUP}",
        "A dot plot with one row for each pair, ordered from the lowest ratio to the highest, "
        f"with lines at 1.0x and at the {BAR}x release bar. Pairs below the release bar are red "
        "diamonds and say so in words: the pairs from pageable memory to HBM and from HBM to "
        "pageable memory, GCS to HBM, and pinned memory to GCS. All other pairs are blue dots.",
    )


def ratio_row(c, p, y, x_of):
    ratios = [float(r) for _, _, r in p.baselines]
    c.add("<g>")
    c.add(
        f"<title>{escape(p.name)}: "
        + "; ".join(f"{escape(n)} {r}x" for n, _, r in p.baselines)
        + "</title>"
    )
    c.hit(24, y - 11, WIDTH - 48, 22)
    bold = None if p.met else "600"
    c.text(LABEL_X, y + 4, p.name, 12, INK, bold, anchor="end")
    for k in reversed(range(len(ratios))):
        miss = ratios[k] < BAR
        c.marker(x_of(ratios[k]), y, MISS if miss else TPU_XFER, k > 0, miss)
    label = "; ".join(f"{r}x" for _, _, r in p.baselines)
    if not p.met:
        label += "  below the release bar"
    c.text(x_of(max(ratios)) + 12, y + 4, label, 11.5, INK, bold, halo=True)
    c.add("</g>")


def matrix_chart(pairs):
    c = Canvas()
    one_host = sum(route != "-" for _, row in ONE_HOST for route in row.split())
    across = sum(len(row.split()) for _, row in ACROSS_HOSTS)
    assert (one_host, across) == (21, 8), (one_host, across)
    c.header(
        f"What tpu-xfer moves: {one_host + across} supported pairs of five kinds of memory",
        "Each cell is one source (row) to one destination (column); the letter is the route.",
    )
    cell, top = 64, 130
    kinds = ("pageable", "pinned", "disk", "object", "HBM")
    left = 114
    c.text(24, top - 36, f"On one host: {one_host} pairs", 14, INK, "600")
    c.text(left + 2.5 * cell, top - 14, "to", 12, anchor="middle")
    for j, kind in enumerate(kinds):
        c.text(left + cell * (j + 0.5), top - 2, kind, 12, INK, anchor="middle")
    for i, (kind, row) in enumerate(ONE_HOST):
        c.text(left - 10, top + 44 * i + 26, kind, 12, INK, anchor="end")
        for j, route in enumerate(row.split()):
            matrix_cell(c, left + cell * j, top + 44 * i + 6, cell, route)
    c.text(24, top + 44 * 2 + 4, "from", 12)
    right = 612
    c.text(460, top - 36, f"Across hosts, read into this host: {across} pairs", 14, INK, "600")
    c.text(right + 2 * cell, top - 14, "to", 12, anchor="middle")
    for j, kind in enumerate(("pageable", "pinned", "HBM", "disk")):
        c.text(right + cell * (j + 0.5), top - 2, kind, 12, INK, anchor="middle")
    for i, (kind, row) in enumerate(ACROSS_HOSTS):
        c.text(right - 10, top + 44 * i + 26, kind, 12, INK, anchor="end")
        for j, route in enumerate(row.split()):
            matrix_cell(c, right + cell * j, top + 44 * i + 6, cell, route.replace("+", " + "))
    c.text(460, top + 44 + 4, "from", 12)
    y = top + 44 * 5 + 24
    for i, (route, meaning) in enumerate(LEGEND):
        x = 24 + 436 * (i % 2)
        matrix_cell(c, x, y + 32 * (i // 2) - 14, 28, route, 22)
        c.text(x + 40, y + 32 * (i // 2) + 3, meaning, 12)
    y += 32 * 2 + 12
    c.text(24, y, "object: GCS, a gRPC key-value server or a local directory.", 12)
    c.text(
        24,
        y + 17,
        "pinned and HBM make one batch (D) where the HBM backend allocated the pinned memory "
        "for that device;",
        12,
    )
    c.text(24, y + 34, "other pinned memory takes a ring (R), as pageable memory does.", 12)
    end = c.footer(y + 64, "Each supported pair is accepted by the planner and has a CPU test.")
    return c.svg(
        WIDTH,
        end + 16,
        "The pairs of memory kinds that tpu-xfer moves between",
        "Two grids. On one host, rows are the source and columns the destination among pageable "
        "memory, pinned memory, disk, objects and HBM: 21 pairs, each a one-batch route (D) or a "
        "two-hop route through a ring (R), with disk to object, object to object, HBM to object "
        "and HBM to HBM unsupported. Across hosts, a read into this host from a peer's memory or "
        "a peer's HBM: 8 pairs, by one batch (D), a ring (R) or the peer's staging ring (P).",
    )


def matrix_cell(c, x, y, w, route, h=38):
    fill = {"D": D_FILL, "R": R_FILL, "P": P_FILL}.get(route[0], SURFACE)
    c.rect(x + 1, y + 1, w - 2, h - 2, fill, rx=4, stroke=BORDER if route == "-" else None)
    shown = "–" if route == "-" else route
    text_fill = "#ffffff" if route == "D" else INK
    c.text(x + w / 2, y + h / 2 + 5, shown, 15, text_fill, "700", "middle")


def social_preview(pairs):
    by_name = {p.name: p for p in pairs}
    c = Canvas()
    c.rect(0, 0, 1280, 640, SURFACE)
    c.rect(80, 92, 72, 8, TPU_XFER, rx=4)
    c.text(80, 200, "tpu-xfer", 96, INK, "700")
    c.text(80, 258, "Data movement for TPU hosts: HBM, host memory, disk, GCS and peer hosts.", 26)
    for i, name in enumerate(("pinned → HBM", "peer HBM → pinned", "disk → HBM")):
        p = by_name[name]
        baseline, _, ratio = p.baselines[0]
        x = 80 + 400 * i
        c.text(x, 440, p.rate, 76, INK, "700")
        c.text(x, 480, f"GB/s, {name}", 24, INK, "600")
        c.text(x, 512, f"{ratio}x of {baseline}", 20)
    c.text(80, 584, f"{SETUP}, measured {dates_of(pairs)}.", 18)
    c.text(80, 610, NOT_GUARANTEES, 18, INK, "600")
    return c.svg(
        1280,
        640,
        "tpu-xfer: data movement for TPU hosts",
        "The name tpu-xfer with three measured rates: pinned memory to HBM, a peer's HBM to "
        f"pinned memory, and disk to HBM, on {SETUP}.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", nargs="?", type=Path, default=HERE / "data" / "pairs.csv")
    pairs = load(parser.parse_args().data)
    charts = {
        "throughput.svg": throughput,
        "ratio.svg": ratio_chart,
        "pairs-matrix.svg": matrix_chart,
        "social-preview.svg": social_preview,
    }
    for name, chart in charts.items():
        (HERE / name).write_text(chart(pairs), encoding="utf-8")


if __name__ == "__main__":
    main()
