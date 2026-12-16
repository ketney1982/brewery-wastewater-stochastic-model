"""Digitise Xu et al. (2022), Mathematics 10:4283, Figure 5a (inlet COD, blue series) from the embedded JPEG.

Usage: python digitize_xu2022_fig5a.py <img-000.jpg> <out.csv> <overlay.png> [<error.csv>]
The JPEG is the embedded raster image of PDF page 12 (extracted with pdfimages); the article (CC BY 4.0) is not redistributed here.
If <error.csv> is given, the marker-centre and the column-based estimates of every bin that contains a detected marker are written
side by side: their difference is the empirical error of the column-based estimator used for the bins without a detected marker."""
import sys, json, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
img = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(int); out_csv = sys.argv[2]; out_png = sys.argv[3]
H, W, _ = img.shape
gray = img.mean(axis=2); dark = gray < 150
XL, XR, YT, YB = 101.5, 806.0, 20.0, 735.0           # spines of the left panel (detected)
# --- ticks
ycand = [y for y in range(int(YT) + 3, int(YB)) if dark[y, 97:101].sum() >= 4]
yt_groups = []; 
for y in ycand:
    if yt_groups and y - yt_groups[-1][-1] <= 1: yt_groups[-1].append(y)
    else: yt_groups.append([y])
yt_px = [np.mean(g) for g in yt_groups]
xcand = [x for x in range(int(XL) + 3, int(XR)) if dark[736:739, x].sum() >= 3]
xt_groups = []
for x in xcand:
    if xt_groups and x - xt_groups[-1][-1] <= 1: xt_groups[-1].append(x)
    else: xt_groups.append([x])
xt_px = [np.mean(g) for g in xt_groups]
print("y ticks px:", [round(v, 1) for v in yt_px]); print("x ticks px:", [round(v, 1) for v in xt_px])
yvals = np.array([3500, 3000, 2500, 2000, 1500, 1000, 500, 0.0]); xvals = np.array([0, 50, 100, 150, 200, 250, 300.0])
assert len(yt_px) == 8 and len(xt_px) == 7, (len(yt_px), len(xt_px))
ay, by = np.polyfit(yt_px, yvals, 1); ax, bx = np.polyfit(xt_px, xvals, 1)
res_y = yvals - (ay * np.array(yt_px) + by); res_x = xvals - (ax * np.array(xt_px) + bx)
print(f"y calibration: {ay:.4f} unit/px, max residual {np.abs(res_y).max():.2f} mg/L; x: {ax:.4f} unit/px, max residual {np.abs(res_x).max():.3f}")
px_per_unit_x = 1 / ax
# --- blue mask (tab:blue 31,119,180), excluding the legend box
r, g, b = img[..., 0], img[..., 1], img[..., 2]
blue = (np.abs(r - 31) < 45) & (np.abs(g - 119) < 45) & (np.abs(b - 180) < 45)
blue[:, :int(XL) + 2] = False; blue[:, int(XR) - 2:] = False; blue[:int(YT) + 2, :] = False; blue[int(YB) - 2:, :] = False
blue[300:450, 660:810] = False                         # legend
# --- markers by opening with a 5x5 disc (removes the ~2 px dashed line, keeps ~6 px discs)
yy, xx = np.mgrid[-2:3, -2:3]; disc = (xx**2 + yy**2) <= 5
op = ndi.binary_opening(blue, structure=disc)
lab, n = ndi.label(op)
cent = np.array(ndi.center_of_mass(op, lab, range(1, n + 1))); area = ndi.sum(op, lab, range(1, n + 1))
print("blue pixels", int(blue.sum()), " marker components", n, " median area", np.median(area), " max area", area.max())
# --- assign to integer timestamps
t_of = ax * cent[:, 1] + bx
rows = []; errrows = []
for t in range(300):
    m = np.where(np.abs(t_of - t) < 0.5)[0]
    xcol = (t - bx) / ax
    col = blue[:, int(round(xcol)) - 1:int(round(xcol)) + 2]
    ys = np.where(col.any(axis=1))[0]
    if len(m) >= 1:
        j = m[np.argmin(np.abs(t_of[m] - t))]
        yc = cent[j, 0]; method = "marker"; n_in = len(m)
        if len(ys): errrows.append((t, ay * yc + by, ay * ys.mean() + by, n_in))
    elif len(ys):
        yc = ys.mean(); method = "column"; n_in = 0
    else:
        yc = np.nan; method = "missing"; n_in = 0
    span = (ys.max() - ys.min()) if len(ys) else np.nan
    rows.append((t, ay * yc + by if np.isfinite(yc) else np.nan, method, n_in, span * abs(ay) if np.isfinite(span) else np.nan))
import csv
if len(sys.argv) > 4:
    with open(sys.argv[4], "w", newline="") as f:
        w = csv.writer(f); w.writerow(["timestamp", "marker_mg_L", "column_mg_L", "markers_in_bin"]); w.writerows(errrows)
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["timestamp", "COD_mg_L", "method", "markers_in_bin", "column_extent_mg_L"]); w.writerows(rows)
vals = np.array([r_[1] for r_ in rows]); meth = [r_[2] for r_ in rows]
print("points:", len(vals), "marker:", meth.count("marker"), "column:", meth.count("column"), "missing:", meth.count("missing"))
print("COD mean %.1f  sd %.1f  CV %.4f  min %.0f max %.0f" % (np.nanmean(vals), np.nanstd(vals, ddof=1), np.nanstd(vals, ddof=1) / np.nanmean(vals), np.nanmin(vals), np.nanmax(vals)))
# --- QA overlay
im = Image.open(sys.argv[1]).convert("RGB"); d = ImageDraw.Draw(im)
for t, v, m_, _, _ in rows:
    if np.isfinite(v):
        x = (t - bx) / ax; y = (v - by) / ay
        d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(255, 0, 0) if m_ == "marker" else (0, 160, 0), width=1)
im.crop((100, 40, 810, 340)).resize((1420, 600)).save(out_png)
