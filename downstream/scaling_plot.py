"""Render Figure 17 as SVG using the checked Unified LP observations."""
from xml.etree import ElementTree as ET

from downstream.arxiv54 import DATA, _rows, _SCALE, summary


PANELS = (
    ("ImageNet-1K · Top-1 (%) ↑", "imagenet_top1", 80, 88),
    ("COCO · bbox AP ↑", "coco_ap", 30, 45),
    ("ADE20K · mIoU ↑", "ade20k_miou", 40, 50),
    ("NYUv2 · RMSE (m) ↓", "nyuv2_rmse", .60, .90),
    ("SSv2 · Top-1 (%) ↑", "ssv2_top1", 11, 15),
)


def render(root=DATA):
    summary(root)
    results = {(r["model"], r["metric"]): r for r in _rows(root, "scaling", 36)}
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1540 368",
                     fill="#163345", attrib={"font-family": "sans-serif", "font-size": "13",
                                            "text-anchor": "middle"})
    add = ET.SubElement
    add(svg, "title").text = "Unified linear probing across DINOv3 sizes"
    add(svg, "rect", width="1540", height="368", fill="white")
    for i, (label, metric, low, high) in enumerate(PANELS):
        g = add(svg, "g", transform=f"translate({308*i},0)")
        add(g, "text", x="154", y="24", attrib={"font-size": "16"}).text = label
        add(g, "rect", x="240", y="37", width="62", height="285", fill="#e3f3ee")
        for step in range(3):
            y = str(54 + 90*step)
            add(g, "line", x1="38", x2="302", y1=y, y2=y, stroke="#c9d7da")
            add(g, "text", x="18", y=y, dy="4").text = f"{high-step*(high-low)/2:g}"
        rows = [results[m, metric] for m in _SCALE]
        best = (min if metric == "nyuv2_rmse" else max)(float(r["mean"]) for r in rows)
        scale = 180 / (high-low)
        points = []
        for j, row in enumerate(rows):
            x = 67 + j*68
            value = float(row["mean"])
            y = 54 + (high-value)*scale
            points.append((x, y))
        add(g, "polyline", points=" ".join(f"{x},{y}" for x, y in points),
            fill="none", stroke="#438c88", attrib={"stroke-width": "2"})
        for (x, y), row in zip(points, rows):
            x = str(x)
            error = float(row["std"]) * scale
            add(g, "path", d=f"M {x} {y-error} L {x} {y+error}", stroke="#133847",
                attrib={"stroke-width": "3"})
            add(g, "circle", cx=x, cy=str(y), r="2.5", fill="#115d59")
            text = add(g, "text", x=x, y="285")
            text.text = row["mean"]
            if float(row["mean"]) == best:
                text.set("font-weight", "bold")
            add(g, "text", x=x, y="305").text = "±" + row["std"]
            add(g, "text", x=x, y="261").text = row["model"].split("-")[-1]
    add(svg, "text", x="770", y="350").text = (
        "Mean ± sample SD across three seeds   ·   Bold indicates best mean   ·   Shading marks 7B")
    return ET.tostring(svg, encoding="unicode")


if __name__ == "__main__":
    print(render())
