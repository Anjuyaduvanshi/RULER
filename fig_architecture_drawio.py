"""Architecture of RULER as an editable draw.io file, in the layout, colours and dash patterns of the authors' figure
(figures/fig_architecture.pdf), with the labels matched to the equations of Section 4.1:
  - fusion: the added bias is alpha(l) * a(l) (alpha is only the gate),
  - load input is l, the standardised and clipped log load; gate alpha(l),
  - estimates carry hats (RUL_hat, N_hat), the cycles-run block outputs s'_t,
  - the Huber term is boundary-weighted, terminology as in the text (load-aware fusion, cycles-run block).
The three rope images are real inspection images (rope 4, inspection at half its life, three camera positions), cropped
to the rope band from experiments/round5_ssl/cache/band224x896.npy.

  python fig_architecture_drawio.py      -> figures/fig_architecture_RULER.drawio
"""
import base64
import io
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures" / "fig_architecture_RULER.drawio"
BAND = ROOT / "experiments/round5_ssl/cache/band224x896.npy"
FONT = "fontFamily=Times New Roman;fontSize=14;"
BOX = "rounded=1;whiteSpace=wrap;html=1;arcSize=8;strokeWidth=1.5;spacing=4;" + FONT
PANEL = "rounded=1;whiteSpace=wrap;html=1;fillColor=none;dashed=1;arcSize=3;strokeWidth=1;" + FONT
TITLE = "text;html=1;whiteSpace=wrap;align=left;verticalAlign=middle;fontStyle=1;strokeColor=none;fillColor=none;" + FONT
EDGE = "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=6;strokeColor=#1b1f24;strokeWidth=1.2;" + FONT
TRAIN_EDGE = "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endFill=1;endSize=6;strokeColor=#CC0066;strokeWidth=1.2;dashed=1;" + FONT

B, S = '<b style="font-size: 15px;">', '<span style="font-size: 13px;">'
cells = []


def vertex(cid, value, style, x, y, w, h):
    cells.append(f'<mxCell id="{cid}" parent="1" style={quoteattr(style)} value={quoteattr(value)} vertex="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def edge(cid, src, tgt, style, points=(), extra=""):
    pts = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points)
    arr = f'<Array as="points">{pts}</Array>' if points else ""
    cells.append(f'<mxCell id="{cid}" edge="1" parent="1" source="{src}" target="{tgt}" style={quoteattr(style + extra)}>'
                 f'<mxGeometry relative="1" as="geometry">{arr}</mxGeometry></mxCell>')


def rope_image(slot):
    ix = np.load(ROOT / "data/index.npz")
    r = ix["rope"] == 3
    stop = np.unique(ix["stop"][r])[len(np.unique(ix["stop"][r])) // 2]
    row = np.flatnonzero(r & (ix["stop"] == stop) & (ix["slot"] == slot))[0]
    band = np.load(BAND, mmap_mode="r")[row]           # 224 x 896 rope band at half resolution
    im = Image.fromarray(np.array(band[:, 120:770])).resize((304, 105), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


# panels and titles
vertex(2, "", PANEL + "strokeColor=light-dark(#ca0202, #00953e);dashPattern=2 2;", 680.18, 197, 269.46, 104)
vertex(3, "", PANEL + "strokeColor=#FF8000;", 3, 6, 187, 294.25)
vertex(4, "(a) Visual encoding", TITLE + "fontColor=#000000;", 10, 4, 187, 30)
vertex(5, "", PANEL + "strokeColor=light-dark(#654c06, #ededed);dashPattern=2 2;", 194, 6, 306, 294.25)
vertex(6, "(b) Load-aware fusion", TITLE + "fontColor=#000000;", 210, 6, 290, 30)
vertex(7, "", PANEL + "strokeColor=light-dark(#0b17c1, #d4d4ff);dashPattern=2 2;", 503.36, 6, 173, 294.25)
vertex(8, "(c) Cycles-run block", TITLE + "fontColor=#1b1f24;", 520, 8, 160, 30)
vertex(9, "", PANEL + "strokeColor=light-dark(#267808, #00953e);dashPattern=2 2;", 680.18, 6, 269.46, 187)
vertex(10, "(d) Outputs", TITLE + "fontColor=#1b1f24;", 701.36, 8, 119.64, 30)
vertex(37, "(e) Training only", TITLE + "fontColor=#1b1f24;", 697, 198, 120, 30)

# (a) inspection images and frozen backbone
vertex(32, "Inspection <i>t</i>", TITLE.replace("align=left", "align=center") + "fontColor=#1b1f24;", 21.5, 38, 140, 26)
vertex(33, "Images at 9 positions", TITLE.replace("align=left", "align=center").replace("fontStyle=1;", "") + "fontColor=#000000;", 11, 61.71, 170, 26)
for cid, slot, (x, y) in ((31, 6, (36, 91)), (30, 3, (24, 108)), (29, 0, (11, 125))):
    vertex(cid, "", "shape=image;html=1;imageAspect=0;aspect=fixed;imageBorder=#666666;image=data:image/jpeg," + rope_image(slot) + ";", x, y, 152, 52.5)
vertex(11, f"{B}ViT-H/14 (frozen)</b><br>{S}ImageNet-21k,</span><br>{S}256 → 16×1280 tokens</span>",
       BOX + "fillColor=#fad7ac;strokeColor=#000000;fontColor=#000000;", 16.5, 206.75, 160, 80.5)
edge(12, 29, 11, EDGE, extra="exitX=0.5;exitY=1;entryX=0.469;entryY=0;")

# (b) load embedding, load-aware fusion, inspection pooling
vertex(15, f"{B}Continuous load embedding</b><br>{S}<i>ℓ</i> (standardised log <i>L</i>) → MLP → <i>z</i><sub>L</sub>, gate <i>α</i>(<i>ℓ</i>)</span>",
       BOX + "fillColor=#fff2cc;gradientColor=#ffd966;strokeColor=#000000;fontColor=#000000;", 198.34, 221.75, 290, 65.5)
vertex(13, f"{B}Load-aware fusion</b><br>{S}load bias <i>α</i>(<i>ℓ</i>)·<b><i>a</i></b>(<i>ℓ</i>),</span><br>{S}FFN, mean over tokens</span>",
       BOX + "fillColor=#d5e8d4;gradientColor=#97d077;strokeColor=#000000;fontColor=#000000;", 209, 54.73, 160, 121.11)
vertex(17, f"{B}Inspection<br>pooling</b><br>{S}mean over images<br>→ <i>s</i><sub>t</sub> ∈ ℝ<sup>1280</sup></span>",
       BOX + "fillColor=#dae8fc;gradientColor=#7ea6e0;strokeColor=#6c8ebf;fontColor=#000000;", 386, 54.73, 101.36, 106.8)
edge(14, 11, 13, EDGE, [(190, 248), (190, 131)], "exitX=1;exitY=0.5;entryX=0;entryY=0.63;")
edge(16, 15, 13, EDGE, extra="exitX=0.31;exitY=0;entryX=0.5;entryY=1;")
edge(18, 13, 17, EDGE, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.58;")

# (c) cycles run and cycles-run block
vertex(21, f"{B}Cycles run</b><br>{S}<i>c̃</i><sub>t</sub> = log(1 + <i>c</i><sub>t</sub>), standardised</span>",
       BOX + "fillColor=#e3edfb;strokeColor=#1f5fbf;fontColor=#000000;", 508.36, 217.5, 160, 74)
vertex(19, f"{B}Residual MLP</b><br>{S}<i>s</i><sub>t</sub> + <i>c̃</i><sub>t</sub> → <i>s</i>′<sub>t</sub></span>",
       BOX + "fillColor=#e3edfb;strokeColor=#1f5fbf;fontColor=#000000;", 524, 54.73, 149, 100)
edge(20, 17, 19, EDGE, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.52;")
edge(22, 21, 19, EDGE, extra="exitX=0.525;exitY=0;entryX=0.5;entryY=1;")

# (d) output heads
vertex(25, f"{B}Stage head</b><br>{S}share of life left <i>q̂</i><sub>t</sub><br>life used <i>f̂</i><sub>t</sub> = 1 − <i>q̂</i><sub>t</sub></span>",
       BOX + "fillColor=#ffffff;strokeColor=#1b1f24;fontColor=#000000;", 705.36, 42.89, 133.64, 74)
vertex(23, f"{B}RUL head</b><br>{S}RÛL<sub>t</sub> = <i>r̂</i><sub>t</sub> · <i>r</i><sub>max</sub><br>total life <i>N̂</i><sub>t</sub> = <i>c</i><sub>t</sub> + RÛL<sub>t</sub></span>",
       BOX + "fillColor=#ffffff;strokeColor=#1b1f24;fontColor=#000000;", 705.36, 121, 133.64, 65.5)
edge(24, 19, 25, EDGE, extra="exitX=1;exitY=0.35;entryX=0;entryY=0.5;")
edge(26, 19, 23, EDGE, [(691, 89.7), (691, 153.75)], "exitX=1;exitY=0.35;entryX=0;entryY=0.5;")

# (e) training only: load classifier and loss
vertex(27, f"{B}Load classifier</b><br>{S}<i>s</i>′<sub>t</sub> → load class</span>",
       BOX + "fillColor=#f5f5f5;strokeColor=#666666;fontColor=#333333;", 701.36, 230, 101.36, 59.5)
vertex(34, '<b style="font-size: 13px;">Training loss</b><br><span style="font-size: 11px;">weighted Huber (stage head)<br>'
           '+ 0.1 MSE (RUL head)<br>+ 0.1 CE (load class)</span>',
       BOX + "fillColor=#f5f5f5;strokeColor=#666666;fontColor=#333333;", 821, 215.5, 119.64, 74)
edge(28, 19, 27, TRAIN_EDGE + "endArrow=block;", [(683.21, 89.7), (683.21, 259.75)], "exitX=1;exitY=0.35;entryX=0;entryY=0.5;")
edge(35, 25, 34, TRAIN_EDGE + "endArrow=classic;", [(900.2, 88.9)], "exitX=1;exitY=0.62;entryX=0.66;entryY=0;")
edge(36, 23, 34, TRAIN_EDGE + "endArrow=classic;", [(864, 148.8)], "exitX=1;exitY=0.425;entryX=0.36;entryY=0;")
edge(38, 27, 34, TRAIN_EDGE + "endArrow=block;", extra="exitX=1;exitY=0.5;entryX=0;entryY=0.57;")

xml = ('<mxfile host="drawio"><diagram name="RULER architecture" id="ruler">'
       '<mxGraphModel dx="1000" dy="400" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" '
       'page="1" pageScale="1" pageWidth="960" pageHeight="320" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
OUT.write_text(xml, encoding="utf-8")
print("wrote", OUT, f"({len(xml) / 1024:.0f} kB)")
