"""Replot Appendix Figures 14–16 as standalone SVG."""
import argparse
import statistics
from xml.etree import ElementTree as ET

from downstream.arxiv54 import DATA, TASKS, _rows, ranking, ranks

LABELS = ("ImageNet-1K · Top-1 (%)", "COCO · mAP", "ADE20K · mIoU",
          "NYUv2 · RMSE (m)", "SSv2 · Top-1 (%)")
GROUPS = ("VSSL", "Architecture", "3D", "4D", "Generative", "VideoSSL", "World/video", "Other")
COLORS = ("#136c66", "#70859e", "#b95132", "#a27808", "#7c54a1", "#3478be", "#bb476b", "#567b30")


def label(svg, x, y, text, size=13, color="#132e38"):
    ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color,
                  attrib={"font-size": str(size)}).text = str(text)


def source(root):
    ranking(root)

    def key(row):
        return tuple(float(row[t]) for t in TASKS)

    tables = {key(row): int(row["table"]) for row in _rows(root, "asis", 114)}
    if len(tables) != 114 or set(tables.values()) != set(range(12, 20)):
        raise ValueError("Ambiguous ASIS table membership")
    rows = _rows(root, "ranking_scores", 112)
    return rows, {r["model"]: COLORS[tables[key(r)] - 12] for r in rows}


def bars(svg, rows, colors):
    for i, task in enumerate(TASKS):
        x = 20 + i * 400
        label(svg, x, 104, LABELS[i] + (" ↓" if task == "nyuv2" else " ↑"), 17)
        values = [float(r[task]) for r in rows]
        positions = ranks(values, lower=task == "nyuv2")
        for j, (rank, row) in enumerate(sorted(zip(positions, rows), key=lambda item: item[0])):
            name, score = row["model"], row[task]
            y = 130 + j * 20
            label(svg, x, y, rank)
            label(svg, x + 32, y, name, min(13, 290 / len(name)))
            ET.SubElement(svg, "rect", x=str(x+237), y=str(y-10), height="10",
                          width=str(max(.5, 90*float(score)/max(values))), fill=colors[name],
                          attrib={"data-model": name, "data-score": score})
            label(svg, x+336, y, score)


def scatter(svg, rows, colors):
    rows = [r for r in rows if r["model"] != "AlayaWorld v1.1"]
    if len(rows) != 111:
        raise ValueError("Expected one AlayaWorld v1.1 exclusion")
    for i in range(1, 5):
        for j in range(i):
            x, y = 50 + j*340, 340 + (i-1)*295
            xs = [float(r[TASKS[j]]) for r in rows]
            ys = [float(r[TASKS[i]]) for r in rows]
            label(svg, x, y-227, LABELS[i] + " vs " + LABELS[j], 14)
            label(svg, x, y-205, f"r = {statistics.correlation(xs, ys):.2f}")
            ET.SubElement(svg, "path", d=f"M{x},{y-185}v185h250", stroke="#879da4", fill="none")
            for side in (0, 1):
                label(svg, x-43, y-185*side, f"{side*max(ys):.3g}")
                label(svg, x+250*side, y+19, f"{side*max(xs):.3g}")
            label(svg, x+50, y+19, LABELS[j])
            for row, a, b in zip(rows, xs, ys):
                name = row["model"]
                dot = ET.SubElement(svg, "circle", cx=str(x+250*a/max(xs)), cy=str(y-185*b/max(ys)),
                                    fill=colors[name], opacity=".73", r="3.4", attrib={"data-model": name})
                ET.SubElement(dot, "title").text = f"{name} ({a}, {b})"


def curves(svg, root):
    rows = _rows(root, "controlled", 96)
    grid = {(r["method"], int(r["epochs"])): r for r in rows}
    methods = [r["method"] for r in rows if r["epochs"] == "100"]
    epochs = (100, 200, 300)
    if len(set(methods)) != 32 or set(grid) != {(m, e) for m in methods for e in epochs}:
        raise ValueError("Expected three checkpoints per method")
    highlights = {"Instance Discrimination": "#bd4d12", "DINOv3": "#145fa2"}
    for i, task in enumerate(TASKS):
        x = 65 + 320*i
        label(svg, x, 86, LABELS[i], 16)
        values = [float(r[task]) for r in rows]
        ranks(values)
        low, high = min(values), max(values)
        if task == "nyuv2":
            low, high = high, low
        for k, v in enumerate((low, high)):
            label(svg, x-50, 396-k*285, v)
        for k, e in enumerate(epochs):
            label(svg, x+105*k-10, 424, e)
        for m in sorted(methods, key=lambda m: m in highlights):
            scores = [float(grid[m, e][task]) for e in epochs]
            points = [(x+105*k, 396-285*(v-low)/(high-low)) for k, v in enumerate(scores)]
            color = highlights.get(m, "#b2c1c6")
            line = ET.SubElement(svg, "polyline", stroke=color, fill="none",
                                 points=" ".join(f"{a},{b}" for a, b in points),
                                 attrib={"data-model": m, "data-task": task,
                                         "stroke-width": "3" if m in highlights else "1"})
            ET.SubElement(line, "title").text = f"{m} {scores}"
            for a, b in points:
                ET.SubElement(svg, "circle", cx=str(a), cy=str(b), r="3", fill=color)
            if m in highlights:
                label(svg, x-34, 458+24*list(highlights).index(m),
                      m + "   " + " → ".join(str(v) for v in scores), 13, color)


def render(figure, root=DATA):
    width, height, title = {
        14: (2000, 2380, "ASIS · Per-task rankings"),
        15: (1380, 1270, "ASIS · Pearson correlations on native scales"),
        16: (1600, 510, "CTRL · Pre-training epochs · Better scores appear higher"),
    }[figure]
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 {width} {height}",
                     attrib={"font-family": "sans-serif"})
    ET.SubElement(svg, "rect", width="100%", height="100%", fill="white")
    label(svg, 20, 36, title, 23)
    if figure == 16:
        curves(svg, root)
    else:
        for i, group in enumerate(GROUPS):
            label(svg, 20+165*i, 66, f"■  Table {12+i} · {group}", 12, COLORS[i])
        (bars if figure == 14 else scatter)(svg, *source(root))
    return ET.tostring(svg, encoding="unicode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=int, choices=(14, 15, 16))
    print(render(parser.parse_args().figure))
