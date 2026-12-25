"""Fills sec73_template.tex with numbers read from the round-6 result files (evaluate6.json, a2_background.json,
a3_measurements.json, a6_checks.json) and writes the LaTeX blocks that replace the 'Images alone' part of Sec. 7.3.
Every number in the block comes from these files or from the stored results (no typed-in values).
  python fill_sec73.py   -> sec73_filled.tex, sec82_filled.tex, appbg_filled.tex, fill_sec73_values.json"""
import json
import re
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
E = json.loads((H / "evaluate6.json").read_text()); A2 = json.loads((H / "a2_background.json").read_text())
A3 = json.loads((H / "a3_measurements.json").read_text()); A6 = json.loads((H / "a6_checks.json").read_text())
f1 = lambda x: f"{x:.1f}"
def p3(p):
    return "1.00" if p >= 0.995 else (f"{p:.2f}" if p >= 0.1 else f"{p:.3f}")
def ci(d):
    return f"{d['diff']:.1f} ({d['lo']:.1f}, {d['hi']:.1f})".replace("-", "$-$")
F, I, R = E["full"], E["imgonly"], E["references"]
v = {}
v["ceil200"] = f1(A6["ceiling_200kN"]["mean"])
ip = E["implied_life_parts"]["ssl_delta"]
v["r3_first"], v["r3_mid"] = f"{ip['rope3']['first_5pct']:,.0f}", f"{ip['rope3']['f_50_90']:,.0f}"
v["r6_first"], v["r6_mid"] = f"{ip['rope6']['first_5pct']:,.0f}", f"{ip['rope6']['f_50_90']:,.0f}"
for k, n in (("meanpool_200", "ssl_delta_meanpool"), ("maxpool_200", "ssl_maxpool"), ("vitd_200", "vit_delta"), ("vitdbg_200", "vit_delta_bg"),
             ("vitdband_200", "vit_delta_band"), ("vitdpix_200", "vit_delta_pixbg")):
    v[k] = f1(F[n]["group_200"])
R6 = ["vit_delta", "vit_delta_bg", "vit_delta_band", "vit_delta_pixbg", "ssl_delta_meanpool", "ssl_maxpool"]
v["repr_pmin"] = p3(min(F[n]["model_minus"]["p_holm"] for n in R6))
LAB = {"ssl_delta": "MAE change, 75\\% masked, maximum (Table~\\ref{tab:ssl})", "ssl_delta_m50": "MAE change, 50\\% masked, maximum (Table~\\ref{tab:ssl})",
       "ssl_delta_meanpool": "MAE change, 75\\% masked, mean", "ssl_maxpool": "MAE tokens as they are, 75\\% masked, maximum",
       "vit_delta": "ViT-H/14 change, maximum", "vit_delta_bg": "ViT-H/14 change, background tokens, maximum",
       "vit_delta_band": "ViT-H/14 change, rope-band tokens, maximum", "vit_delta_pixbg": "ViT-H/14 change of background images, maximum"}
def row(n, holm=True):
    r = F[n]; mm = r["model_minus"]
    return (f"\\quad {LAB[n]} & {f1(r['mean'])} & {r['within20']:.0f} & {f1(r['rope3'])} & {f1(r['rope6'])} & {f1(r['group_200'])} & {f1(r['rope8'])} & "
            f"{ci(mm)} & {mm['better_on']}/{mm['worse_on']} & {p3(mm['p_holm']) if holm else '--'} \\\\")
v["rows_earlier"] = "\n".join(row(n, False) for n in ("ssl_delta", "ssl_delta_m50"))
v["rows_r6"] = "\n".join(row(n) for n in ("ssl_delta_meanpool", "ssl_maxpool", "vit_delta", "vit_delta_bg", "vit_delta_band", "vit_delta_pixbg"))
# images alone
g = np.array(R["guess"]["used"]); cy = np.array(R["cycles_only"]["used"])
v["guess_used"], v["guess_rul"], v["cyc_used"] = f1(R["guess"]["used_mean"]), f1(R["guess"]["rul_mean"]), f1(R["cycles_only"]["used_mean"])
v["half"], v["quarter"] = f1(R["oracle_half_used_mean"]), f1(R["oracle_quartile_used_mean"])
v["const_used"] = f1(R["load_cycles_constant_image"]["used_mean"])
vi = I["imgonly"]
v["vit_used"] = f1(vi["used_mean"]); v["vit_minus_cyc"] = f1(vi["used_vs_cycles_only"]["diff"]); v["vit_cyc_p"] = p3(vi["used_vs_cycles_only"]["p_holm"])
v["vit_cyc_lo"], v["vit_cyc_hi"] = f1(vi["used_vs_cycles_only"]["lo"]), f1(vi["used_vs_cycles_only"]["hi"])
v["load_minus_vit"] = f1(R["load_cycles_constant_image"]["used_mean"] - vi["used_mean"])
v["vit_r8"], v["vit_r11"] = f1(vi["used"][7]), f1(vi["used"][10])
chg = [I[n]["used_mean"] for n in ("imgonly_vit_delta", "imgonly_ssl_delta", "imgonly_ssl_delta_m50")]
v["chg_range"] = f"{min(chg):.1f}--{max(chg):.1f}"
ruls = [I[n]["rul_mean"] for n in I]
v["rul_range"] = f"{min(ruls):.1f}--{max(ruls):.1f}"
v["rul_pmin"] = p3(min(I[n]["rul_vs_guess"]["p_holm"] for n in I))
v["bgtok_used"], v["bandtok_used"] = f1(I["imgonly_bg"]["used_mean"]), f1(I["imgonly_band"]["used_mean"])
v["pixbg_used"], v["pixrope_used"] = f1(I["imgonly_pixbg"]["used_mean"]), f1(I["imgonly_pixrope"]["used_mean"])
pc = E["band_minus_background"]["imgonly_pixrope-imgonly_pixbg"]["used"]
v["pix_diff"], v["pix_lo"], v["pix_hi"], v["pix_p"] = f1(pc["diff"]), f1(pc["lo"]), f1(pc["hi"]), p3(pc["p_holm"])
pdr = A2["pixel_drift"]
v["bg_grey_max"] = f1(max(abs(r["background_change_pct"]) for r in pdr))
dark = [-r["band_change_pct"] for r in pdr if r["band_change_pct"] < 0]
v["band_dark_range"] = f"{min(dark):.1f}--{max(dark):.1f}"
assert len(dark) == 10
v["meas_all"], v["meas_current"] = f1(A3["all 167"]["mean"]), f1(A3["current appearance (60)"]["mean"])
v["meas_braid"], v["meas_blue"], v["meas_grey"], v["meas_pitch"] = (f1(A3[k]["mean"]) for k in ("braid_strength", "blue_excess", "grey_mean", "braid_pitch"))
ORDER = ["imgonly", "imgonly_bg", "imgonly_band", "imgonly_pixbg", "imgonly_pixrope", "imgonly_vit_delta", "imgonly_vit_delta_bg",
         "imgonly_vit_delta_band", "imgonly_ssl_delta", "imgonly_ssl_delta_m50"]
LABI = {"imgonly": "ViT-H/14, full frame", "imgonly_bg": "ViT-H/14, 8 background tokens", "imgonly_band": "ViT-H/14, 8 rope-band tokens",
        "imgonly_pixbg": "ViT-H/14, rope blanked (background only)", "imgonly_pixrope": "ViT-H/14, background blanked (rope only)",
        "imgonly_vit_delta": "ViT-H/14 change", "imgonly_vit_delta_bg": "ViT-H/14 change, background tokens",
        "imgonly_vit_delta_band": "ViT-H/14 change, rope-band tokens", "imgonly_ssl_delta": "MAE change, 75\\% masked",
        "imgonly_ssl_delta_m50": "MAE change, 50\\% masked"}
rows = []
for n in ORDER:
    r = I[n]
    worse = ", ".join(str(x) for x in r["ropes_worse_than_guess_used"]) or "none"
    rows.append(f"{LABI[n]} & {f1(r['rul_mean'])} & {f1(r['used_mean'])} & {r['used_vs_guess']['better_on']}/11 & {p3(r['used_vs_guess']['p_holm'])} & "
                f"{p3(r['rul_vs_guess']['p_holm'])} & {ci(r['used_vs_cycles_only'])}, {p3(r['used_vs_cycles_only']['p_holm'])} & {worse} \\\\")
v["rows_imgonly"] = "\n".join(rows)
v["p1_bg"], v["p1_band"], v["p1_grey"] = f1(A2["P1_back8"]["mean"]), f1(A2["P1_band8"]["mean"]), f1(A2["P1_pixel_grey"]["mean"])
v["p1_diff"], v["p1_p"] = f1(A2["P1_band8"]["minus_back8"]["diff"]), p3(A2["P1_band8"]["minus_back8"]["p"])
v["p2_bg"], v["p2_band"], v["p2_chance"] = f1(A2["P2_back8"]["mean"]), f1(A2["P2_band8"]["mean"]), f1(A2["P2_chance_mean"])
v["p3_bg"], v["p3_band"], v["p3_ref"] = f"{A2['P3_back8']['mae_ranks']:.1f}", f"{A2['P3_band8']['mae_ranks']:.1f}", f"{A2['P3_back8']['reference_mae_ranks']:.1f}"
bgc = [r["background_change_pct"] for r in pdr]; bac = [r["band_change_pct"] for r in pdr]
v["bg_lo"], v["bg_hi"] = f"${min(bgc):+.1f}$", f"${max(bgc):+.1f}$"
v["band_lo"], v["band_hi"] = f"${min(bac):+.1f}$", f"${max(bac):+.1f}$"
for name in ("sec73", "sec82", "appbg"):
    t = (H / f"{name}_template.tex").read_text()
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: v[m.group(1)], t)
    assert "{{" not in out, name
    (H / f"{name}_filled.tex").write_text(out)
    print("wrote", H / f"{name}_filled.tex")
(H / "fill_sec73_values.json").write_text(json.dumps(v, indent=1))
