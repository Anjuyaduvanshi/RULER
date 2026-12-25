"""Architectures of the round-8 image-encoder variants beside RULER, as one editable draw.io file
(style of ../../../fig_architecture_drawio.py: Times New Roman 14, same box colours).

Rows (each exactly as coded in variants8.py / ijepa_pretrain.py / ../round5_ssl/mae_pretrain.py; LORO accuracy from
evaluate8.json):
  1 RULER            frozen ViT-H/14 (ImageNet-21k) tokens, mean over images
  2 Rope MAE         sslc / sslc_m50: ViT-B/16 MAE pretrained on rope-band tiles per fold, causal change tokens, max
  3 Rope I-JEPA      ijepac: same encoder, tiles and folds, I-JEPA objective, causal change tokens, max
  4 Images only      imgonly_sslc: row 2 (75% masking) with constant load and cycles inputs and no load-class loss
Blocks that differ from RULER have a thick red border; inputs that are held constant are grey and dashed.
A side box lists the other design-study variants as one-line changes to RULER.

  python fig_variants_drawio.py      -> figures/fig_variants_comparison.drawio
"""
import base64
import io
import json
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
V2 = Path(__file__).resolve().parents[2]
OUT = HERE / "figures" / "fig_variants_comparison.drawio"
BAND = HERE.parent / "round5_ssl/cache/band224x896.npy"
RES = json.loads((HERE / "evaluate8.json").read_text())
FONT = "fontFamily=Times New Roman;fontSize=14;"
BOX = "rounded=1;whiteSpace=wrap;html=1;arcSize=8;strokeWidth=1.5;spacing=4;" + FONT
PANEL = "rounded=1;whiteSpace=wrap;html=1;fillColor=none;dashed=1;arcSize=3;strokeWidth=1;" + FONT
TEXT = "text;html=1;whiteSpace=wrap;align=left;verticalAlign=middle;strokeColor=none;fillColor=none;" + FONT
EDGE = "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=6;strokeColor=#1b1f24;strokeWidth=1.2;" + FONT
WEIGHT_EDGE = EDGE.replace("#1b1f24", "#7f00ff") + "dashed=1;"
CHANGED = "strokeColor=#CC0000;strokeWidth=3;"
CONST = "fillColor=#f5f5f5;strokeColor=#999999;fontColor=#666666;dashed=1;"
C = {"vit": "fillColor=#fad7ac;", "load": "fillColor=#fff2cc;gradientColor=#ffd966;",
     "fusion": "fillColor=#d5e8d4;gradientColor=#97d077;", "pool": "fillColor=#dae8fc;gradientColor=#7ea6e0;",
     "cyc": "fillColor=#e3edfb;", "head": "fillColor=#ffffff;", "pre": "fillColor=#e1d5e7;", "delta": "fillColor=#ffe6cc;"}
B, S = '<b style="font-size: 15px;">', '<span style="font-size: 13px;">'
cells, nid = [], [2]


def new_id():
    nid[0] += 1
    return f"c{nid[0]}"


def vertex(value, style, x, y, w, h):
    cid = new_id()
    cells.append(f'<mxCell id="{cid}" parent="1" style={quoteattr(style)} value={quoteattr(value)} vertex="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return cid


def edge(src, tgt, style=EDGE, extra="exitX=1;exitY=0.5;entryX=0;entryY=0.5;", label=""):
    cells.append(f'<mxCell id="{new_id()}" edge="1" parent="1" source="{src}" target="{tgt}" value={quoteattr(label)} '
                 f'style={quoteattr(style + extra)}><mxGeometry relative="1" as="geometry"/></mxCell>')


def box(title, body, colour, x, y, w, h, changed=False, const=False):
    style = BOX + (CONST if const else colour + "strokeColor=#000000;fontColor=#000000;") + (CHANGED if changed else "")
    return vertex(f"{B}{title}</b><br>{S}{body}</span>", style, x, y, w, h)


def rope_image(slot=3, w=150, h=52):
    ix = np.load(V2 / "data/index.npz")
    r = ix["rope"] == 3
    stops = np.unique(ix["stop"][r])
    row = np.flatnonzero(r & (ix["stop"] == stops[len(stops) // 2]) & (ix["slot"] == slot))[0]
    band = np.load(BAND, mmap_mode="r")[row]
    im = Image.fromarray(np.array(band[:, 120:770])).resize((2 * w, 2 * h), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


IMG = rope_image()
CAND = RES["C_nested"]["candidates_full_loro"]
ACC = {k: CAND[k] for k in ("proposed", "sslc", "sslc_m50", "ijepac")}
IMGONLY = RES["E_sslc"]["imgonly_sslc"]
ABL = RES["A_ablations"]

# column x positions and widths
X = dict(name=10, pre=190, img=470, enc=640, tok=820, fus=1000, pool=1180, cyc=1340, head=1520)
W = dict(name=170, pre=265, img=155, enc=165, tok=165, fus=165, pool=145, cyc=165, head=165)
RH, H = 175, 120          # row pitch and box height
TOP = 50

vertex("<b>Image-encoder variants compared with RULER</b> (leave-one-rope-out, 11 ropes, 3 seeds; RUL accuracy)",
       TEXT + "fontSize=17;", 10, 5, 1200, 30)
for k, t in (("pre", "Encoder pretraining (per fold)"), ("img", "Input"),
             ("enc", "Image encoder"), ("tok", "Tokens per image"), ("fus", "Load-aware fusion"), ("pool", "Pooling over 9 images"),
             ("cyc", "Cycles-run block"), ("head", "Output heads, loss")):
    vertex(f"<i>{t}</i>", TEXT + "align=center;fontSize=13;", X[k], TOP - 18, W[k], 22)


def row(i, name, acc_text, pre=None, enc=None, tok=None, pool=None, imgonly=False):
    y = TOP + 10 + i * RH
    vertex("", PANEL + "strokeColor=#888888;dashPattern=3 3;", 3, y - 8, X["head"] + W["head"] + 12, H + 50)
    vertex(f"<b>{name}</b><br>{acc_text}", TEXT + "fontSize=14;", X["name"], y, W["name"], H)
    if pre:
        p = box(*pre, C["pre"], X["pre"], y, W["pre"], H, changed=True)
    im = vertex("", "shape=image;html=1;imageAspect=0;imageBorder=#666666;image=data:image/jpeg," + IMG + ";",
                X["img"], y + 8, W["img"], 52)
    vertex(f"{S}{'rope band, 4 tiles of 224×224' if enc else 'full frame'}</span>", TEXT + "align=center;", X["img"], y + 62, W["img"], 50)
    e = box(*(enc or ("ViT-H/14 (frozen)", "ImageNet-21k weights")), C["vit"], X["enc"], y, W["enc"], H, changed=bool(enc))
    if pre:
        edge(p, e, WEIGHT_EDGE, "exitX=0.5;exitY=1;entryX=0.5;entryY=1;", "")
    t = box(*(tok or ("Patch tokens", "256 → 16 × 1280")), C["delta"] if tok else C["vit"], X["tok"], y, W["tok"], H, changed=bool(tok))
    f = box("Fusion", "load bias <i>α</i>(<i>ℓ</i>)·<b><i>a</i></b>(<i>ℓ</i>),<br>FFN, mean over tokens", C["fusion"],
            X["fus"], y, W["fus"], H)
    lo = box("Load <i>ℓ</i>", "constant for every rope" if imgonly else "standardised log load", C["load"],
             X["fus"], y + H + 4, W["fus"], 30, changed=imgonly, const=imgonly)
    po = box(*(pool or ("Mean", "→ <i>s</i><sub>t</sub>")), C["pool"], X["pool"], y, W["pool"], H, changed=bool(pool))
    cy = box("Residual MLP", "<i>s</i><sub>t</sub> + <i>c̃</i><sub>t</sub> → <i>s</i>′<sub>t</sub>", C["cyc"], X["cyc"], y, W["cyc"], H)
    cc = box("Cycles run <i>c̃</i><sub>t</sub>", "constant for every rope" if imgonly else "standardised log(1+<i>c</i>)", C["cyc"],
             X["cyc"], y + H + 4, W["cyc"], 30, changed=imgonly, const=imgonly)
    hd = box("Stage + RUL heads",
             "weighted Huber + 0.1 MSE" + ("<br><b>no load-class loss</b>" if imgonly else "<br>+ 0.1 CE (load classifier)"),
             C["head"], X["head"], y, W["head"], H, changed=imgonly)
    edge(im, e)
    edge(e, t)
    edge(t, f)
    edge(lo, f, extra="exitX=0.5;exitY=0;entryX=0.5;entryY=1;")
    edge(f, po)
    edge(po, cy)
    edge(cc, cy, extra="exitX=0.5;exitY=0;entryX=0.5;entryY=1;")
    edge(cy, hd)


MAE_PRE = ("Masked autoencoder (MAE)",
           "ViT-B/16 from MAE ImageNet weights;<br>mask 75% (or 50%) of patches,<br>4-block decoder (width 512),<br>"
           "normalised-pixel loss; 40 epochs")
JEPA_PRE = ("I-JEPA",
            "context encoder ViT-B/16 (MAE init), EMA target<br>(0.996→1); 4 target blocks 15–20%, context 85–100%;<br>"
            "predictor 6 × 384; smooth L1 on target<br>features; 40 epochs")
ENC_MAE = ("ViT-B/16 (frozen)", "trained MAE encoder,<br>no masking")
ENC_JEPA = ("ViT-B/16 (frozen)", "trained I-JEPA target<br>encoder, no masking")
TOK = ("Causal change tokens", "4 tiles × 2×2 → 16 × 768;<br>minus mean of inspections<br>0…min(<i>t</i>, 4), same position")
MAX = ("Maximum", "over images → <i>s</i><sub>t</sub>")

row(0, "RULER (proposed)", f"{ACC['proposed']:.1f}%")
row(1, "Rope MAE", f"{ACC['sslc']:.1f}% (75% mask)<br>{ACC['sslc_m50']:.1f}% (50% mask)", MAE_PRE, ENC_MAE, TOK, MAX)
row(2, "Rope I-JEPA", f"{ACC['ijepac']:.1f}%", JEPA_PRE, ENC_JEPA, TOK, MAX)
io_text = (f"RUL {IMGONLY['rul_accuracy']:.1f}%<br>life used {IMGONLY['life_used_accuracy']:.1f}%<br>"
           f"(guess {IMGONLY['guess_life_used']:.1f}%)")
row(3, "Images only<br>(rope MAE, 75%)", io_text, MAE_PRE, ENC_MAE, TOK, MAX, imgonly=True)

# legend and the other design-study variants
ly = TOP + 10 + 4 * RH
vertex("", BOX + "fillColor=#ffffff;strokeColor=#000000;" + CHANGED, 10, ly, 40, 24)
vertex("differs from RULER", TEXT, 58, ly, 170, 24)
vertex("", BOX + CONST, 230, ly, 40, 24)
vertex("held constant (no information)", TEXT, 278, ly, 230, 24)
vertex("<span style='color:#7f00ff'>- - →</span> pretrained weights copied, then frozen", TEXT, 520, ly, 320, 24)
others = ("<b>Other design-study variants</b> (one change each to RULER; full LORO accuracy)<br>"
          f"no cycles-run block (<i>s</i>′ = <i>s</i>) {CAND['nocycles']:.1f}% · "
          f"categorical load embedding {CAND['catload']:.1f}% · "
          f"constant image tokens {CAND['const']:.1f}% · "
          f"maximum pooling {CAND['maxpool']:.1f}% · "
          f"4 rope-band crops {CAND['tiles']:.1f}% · "
          f"DINOv2 ViT-B/14 {CAND['dinov2']:.1f}% · "
          f"FiLM fusion {CAND['film']:.1f}%<br>"
          "loss only: no load classifier {:.1f}% · no boundary weights {:.1f}% · RUL (MSE) weight 1.0 {:.1f}%".format(
              ABL["noloadcls"]["accuracy"], ABL["noweight"]["accuracy"], ABL["lamM1"]["accuracy"]))
vertex(others, TEXT + "verticalAlign=top;", 10, ly + 32, 1650, 70)

pw, ph = X["head"] + W["head"] + 20, ly + 110
xml = ('<mxfile host="drawio"><diagram name="Variants vs RULER" id="variants">'
       f'<mxGraphModel dx="1600" dy="900" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" '
       f'page="1" pageScale="1" pageWidth="{pw}" pageHeight="{ph}" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(xml, encoding="utf-8")
print("wrote", OUT, f"({len(xml) / 1024:.0f} kB)")
