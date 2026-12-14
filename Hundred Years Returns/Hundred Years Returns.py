"""
Hundred Years Returns.py
========================
Vertical reel: every calendar year of S&P 500 daily returns since 1928,
stacked as 3D ridgelines in a black void.

THE MATHS
Daily % returns of the S&P 500 index (^GSPC):  r_t = 100 * (P_t / P_t-1 - 1).
For each calendar year y, a smoothed density of that year's daily returns on a
fixed grid x in [-6%, +6%] (Gaussian kernel density, Silverman bandwidth):

    f_y(x) = 1 / (n_y h_y) * sum_t phi((x - r_t) / h_y)

Each year is one ridge: x = daily return, y = year, z = density. Colour is that
year's annualised realised volatility, sigma_y = std(r_t) * sqrt(252), on the
house ramp (blue calm -> red violent).

THE CLAIM
Calm years look alike: tall, narrow ridges. Crisis years are the wide, flat
ones. The widest year's volatility is several times the median year's. The
numbers are computed and asserted in validate().

WHAT THIS IS NOT
Not a forecast, not a price chart, not a return-by-year bar chart. The ridges
show the SHAPE of daily moves within each year, not whether the year ended up
or down. Densities are smoothed estimates; the tails are thinner on screen
than the raw extremes (e.g. the -20% day of Oct 1987 is off the grid).

NO SYNTHETIC FALLBACK. A failed fetch is a hard failure.

    python "Hundred Years Returns.py" --smoke   # preview frames
    python "Hundred Years Returns.py"           # full reel -> hundred_years_returns.mp4

Resolution: 1440x2560 @ 30 FPS, 15 s, motion on every frame
(no held hook or end frame)
Pipeline: DATA -> COMPUTE -> VALIDATE (figures.json) -> RENDER -> COMPILE
"""
import os, json, time, shutil, argparse, subprocess, warnings
import multiprocessing as mp
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

warnings.filterwarnings("ignore")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FONT_DIR = os.path.join(os.path.dirname(BASE_DIR), "Demiurge", "fonts")
for _f in ["Inter-Regular.ttf", "Inter-Medium.ttf", "Inter-SemiBold.ttf",
           "Inter-Bold.ttf", "JetBrainsMono-Regular.ttf", "JetBrainsMono-Bold.ttf"]:
    _p = os.path.join(FONT_DIR, _f)
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)
_AVAIL = {f.name for f in fm.fontManager.ttflist}
FONT_SANS = "Inter" if "Inter" in _AVAIL else "DejaVu Sans"
FONT_MONO = "JetBrains Mono" if "JetBrains Mono" in _AVAIL else "DejaVu Sans Mono"

CONFIG = {
    "TICKER": "^GSPC",
    "FIRST_YEAR": 1928,
    "XMAX": 6.0,              # grid spans +/-6% daily return
    "NX": 241,
    "MIN_DAYS": 150,          # skip a partial year with too few sessions
    "Z_SCALE": 1.0,
    "FPS": 30, "DUR_SEC": 15.0,
    "W": 1440, "H": 2560, "DPI": 400 / 3,
    "BOX_ASPECT": (1.0, 1.5, 1.35),
    "ZOOM": 1.08,
}
THEME = {
    "BG": "#000000", "TEXT": "#ffffff", "TEXT_DIM": "#8a8a8a",
    "ORANGE": "#ff9500", "CYAN": "#00f2ff", "YELLOW": "#ffd400",
    "RED": "#ff3050", "GREEN": "#00ff8c", "FONT": FONT_SANS,
}
CMAP = LinearSegmentedColormap.from_list(
    "vol", ["#123a8c", "#0066ff", "#00f2ff", "#00ff8c", "#ffd400", "#ff9500",
            "#ff3050"], N=256)
CRISIS = (1929, 1987, 2008, 2020)


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ---------------------------------------------------------------- DATA
def fetch():
    path = os.path.join(BASE_DIR, "_cache", "gspc_daily.csv")
    if os.path.exists(path):
        log(f"[Data] cache {path}")
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    log("[Data] fetching ^GSPC max")
    px = yf.download(CONFIG["TICKER"], period="max", interval="1d",
                     progress=False, auto_adjust=True)["Close"]
    if isinstance(px, pd.DataFrame):
        px = px.iloc[:, 0]
    px = px.dropna().to_frame("close")
    if len(px) < 20000:
        raise SystemExit(f"only {len(px)} rows; refusing to draw a synthetic tape")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    px.to_csv(path)
    return px


# ------------------------------------------------------------- COMPUTE
def compute(px):
    c = CONFIG
    r = px["close"].pct_change().dropna() * 100
    r = r[r.index.year >= c["FIRST_YEAR"]]
    xs = np.linspace(-c["XMAX"], c["XMAX"], c["NX"])
    years, dens, vols, counts = [], [], [], []
    for y, g in r.groupby(r.index.year):
        v = g.values
        if len(v) < c["MIN_DAYS"]:
            continue
        sd = v.std(ddof=1)
        h = 1.06 * sd * len(v) ** (-1 / 5)
        f = np.exp(-0.5 * ((xs[:, None] - v[None, :]) / h) ** 2).sum(1) / (len(v) * h * np.sqrt(2 * np.pi))
        years.append(int(y)); dens.append(f); vols.append(sd * np.sqrt(252)); counts.append(len(v))
    dens = np.array(dens)
    return {"years": np.array(years), "xs": xs, "dens": dens,
            "vols": np.array(vols), "counts": np.array(counts)}


# ------------------------------------------------------------ VALIDATE
def validate(d):
    yrs, vols = d["years"], d["vols"]
    med = float(np.median(vols))
    i_max = int(np.argmax(vols)); i_min = int(np.argmin(vols))
    ratio = vols[i_max] / med
    assert yrs[0] <= 1929 and yrs[-1] >= 2025, f"years {yrs[0]}-{yrs[-1]} too short"
    assert 8 < med < 25, f"median annual vol {med:.1f}% implausible"
    assert 1.5 < ratio < 8, f"widest/median ratio {ratio:.1f} implausible"
    crisis_rank = {y: int((vols > vols[list(yrs).index(y)]).sum()) + 1
                   for y in CRISIS if y in yrs}
    figs = {
        "n_years": str(len(yrs)),
        "first_year": str(yrs[0]),
        "last_year": str(yrs[-1]),
        "n_days": f"{int(d['counts'].sum()):,}",
        "median_vol": f"{med:.0f}%",
        "widest_year": str(yrs[i_max]),
        "widest_vol": f"{vols[i_max]:.0f}%",
        "widest_ratio": f"{ratio:.1f}x",
        "calmest_year": str(yrs[i_min]),
        "calmest_vol": f"{vols[i_min]:.0f}%",
    }
    for y, rk in crisis_rank.items():
        figs[f"vol_{y}"] = f"{vols[list(yrs).index(y)]:.0f}%"
        figs[f"rank_{y}"] = str(rk)
    with open(os.path.join(BASE_DIR, "figures.json"), "w") as fh:
        json.dump(figs, fh, indent=1)
    log(f"[Validate] {figs}")
    d["figs"] = figs
    d["med"] = med
    return figs


def prepare():
    d = compute(fetch())
    validate(d)
    # labelled years: crisis years that really are wide (top quintile of vol)
    q80 = np.quantile(d["vols"], 0.80)
    d["labels"] = [y for y in CRISIS if y in d["years"]
                   and d["vols"][list(d["years"]).index(y)] >= q80]
    return d


# -------------------------------------------------------------- RENDER
def render_frame(idx, d, total, out_path):
    c, f = CONFIG, d["figs"]
    yrs, xs, dens, vols = d["years"], d["xs"], d["dens"], d["vols"]
    n = len(yrs)
    t = idx / max(total - 1, 1)
    # ridges rise one by one across the whole reel; the newest one grows in
    # continuously, so every frame moves (sub-year steps are interpolated)
    shown = 3 + t * (n - 3)
    zmax = float(np.quantile(dens.max(1), 0.5))

    fig = plt.figure(figsize=(c["W"] / c["DPI"], c["H"] / c["DPI"]),
                     dpi=c["DPI"], facecolor=THEME["BG"])
    fig.text(0.5, 0.962, "CALM YEARS LOOK ALIKE. CRASHES DON'T", ha="center",
             fontsize=24, fontweight="bold", color=THEME["TEXT"], family=THEME["FONT"])
    fig.text(0.5, 0.936,
             f"S&P 500  ·  every year of daily returns  ·  {f['first_year']} to {f['last_year']}",
             ha="center", fontsize=13, color=THEME["ORANGE"], family=THEME["FONT"])
    fig.text(0.5, 0.905,
             "X  daily return     Y  year     height  how often     colour  volatility",
             ha="center", fontsize=10.5, color=THEME["TEXT_DIM"], family=FONT_MONO)

    ax = fig.add_axes([-0.22, 0.10, 1.44, 0.82], projection="3d",
                      facecolor=THEME["BG"])

    # the camera sits on the oldest side, so older ridges are nearer: fix the
    # zorder by hand (matplotlib's own depth sort mixes lines and polygons)
    ax.computed_zorder = False
    for i in range(n):
        grow = np.clip(shown - i, 0, 1)
        if grow <= 0:
            break
        z = np.minimum(dens[i], zmax * 2.6) * grow
        col = CMAP(np.clip((vols[i] - 6) / 34, 0, 1))
        yy = np.full_like(xs, yrs[i], dtype=float)
        verts = [list(zip(xs, yy, z)) + [(xs[-1], yrs[i], 0), (xs[0], yrs[i], 0)]]
        poly = Poly3DCollection(verts, facecolors=(0, 0, 0, 0.96),
                                edgecolors="none", zorder=2 * (n - i))
        ax.add_collection3d(poly)
        lw = 1.6 if yrs[i] in d["labels"] else 1.05
        ax.plot(xs, yy, z, color=col, linewidth=lw, alpha=0.95,
                zorder=2 * (n - i) + 1)
        if yrs[i] in d["labels"] and grow >= 1:
            ax.text(c["XMAX"] * 0.62, yrs[i], zmax * 0.12, f"{yrs[i]}",
                    color=col, fontsize=11, ha="left", va="center",
                    fontweight="bold", family=FONT_MONO, zorder=10 * n)

    # x ticks drawn as data on the oldest edge so they orbit with the stack
    y0 = yrs[0] - 3
    ax.plot([-c["XMAX"], c["XMAX"]], [y0, y0], [0, 0], color="#2a3550", lw=1.0)
    for v in (-4, -2, 0, 2, 4):
        ax.text(v, y0 - 2, 0, f"{v:+d}%" if v else "0", color=THEME["TEXT_DIM"],
                fontsize=10, ha="center", va="top", family=FONT_MONO)

    ax.set_xlim(-c["XMAX"], c["XMAX"]); ax.set_ylim(yrs[0] - 4, yrs[-1] + 1)
    ax.set_zlim(0, zmax * 2.6)
    ax.view_init(elev=30 + 6 * np.sin(t * np.pi), azim=-112 + 32 * t)
    ax.set_box_aspect(c["BOX_ASPECT"], zoom=c["ZOOM"])
    ax.axis("off")

    k = int(min(np.floor(shown), n - 1))
    fig.text(0.5, 0.135, f"{yrs[k]}   vol {vols[k]:.0f}%", ha="center",
             fontsize=15, color=THEME["TEXT_DIM"], family=FONT_MONO)
    fig.text(0.5, 0.090,
             f"{f['widest_year']}: {f['widest_vol']} VOLATILITY  ·  "
             f"{f['widest_ratio']} THE MEDIAN YEAR",
             ha="center", fontsize=17, color=THEME["CYAN"], fontweight="bold",
             family=THEME["FONT"])
    fig.text(0.5, 0.062,
             f"median year {f['median_vol']}  ·  calmest {f['calmest_year']} at {f['calmest_vol']}",
             ha="center", fontsize=12, color=THEME["TEXT_DIM"], family=THEME["FONT"])
    fig.text(0.075, 0.018, f"{f['n_years']} years  ·  {f['n_days']} sessions",
             ha="left", va="bottom", fontsize=10.5, color=THEME["TEXT_DIM"],
             alpha=0.75, family=FONT_MONO)
    fig.text(0.925, 0.018, "@quant.dhawan", ha="right", va="bottom",
             fontsize=11, color=THEME["TEXT_DIM"], alpha=0.75, family=THEME["FONT"])

    fig.savefig(out_path, dpi=c["DPI"], facecolor=THEME["BG"])
    plt.close(fig)


# ------------------------------------------------------------- COMPILE
_D = None


def _init():
    global _D
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        _D = prepare()


def _job(args):
    idx, total, path = args
    render_frame(idx, _D, total, path)
    return idx


def frame_total():
    c = CONFIG
    return int(round(c["FPS"] * c["DUR_SEC"]))


def main(smoke=False, frames=None, workers=6):
    t0 = time.time(); log("=== HUNDRED YEARS OF RETURNS REEL ===")
    d = prepare()
    total = frame_total()
    if smoke or frames:
        tmp = os.path.join(BASE_DIR, "temp_frames_smoke")
        shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
        picks = [int(x) for x in frames.split(",")] if frames else \
            [0, int(total * 0.3), int(total * 0.6), total - 1]
        for j, idx in enumerate(picks):
            render_frame(idx, d, total, os.path.join(tmp, f"smoke_{j}_f{idx:03d}.png"))
        log(f"smoke frames -> {tmp} ({time.time() - t0:.1f}s)")
        return
    tmp = os.path.join(BASE_DIR, "temp_frames")
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    jobs = [(i, total, os.path.join(tmp, f"f_{i:05d}.png")) for i in range(total)]
    with mp.get_context("fork").Pool(workers, initializer=_init) as pool:
        for n_done, _ in enumerate(pool.imap_unordered(_job, jobs, chunksize=2)):
            if n_done % 30 == 0:
                log(f"frame {n_done}/{total} ({time.time() - t0:.0f}s)")
    out = os.path.join(BASE_DIR, "hundred_years_returns.mp4")
    src = os.path.join(tmp, "f_%05d.png")
    base = ["ffmpeg", "-y", "-framerate", str(CONFIG["FPS"]), "-i", src]
    r = subprocess.run(base + ["-c:v", "h264_nvenc", "-preset", "p7", "-cq", "18",
                               "-pix_fmt", "yuv420p", out], capture_output=True, text=True)
    if r.returncode != 0:
        r = subprocess.run(base + ["-c:v", "libx264", "-preset", "slow", "-crf", "18",
                                   "-pix_fmt", "yuv420p", out], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr[-1500:])
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"OK {out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--frames", default=None)
    ap.add_argument("--workers", type=int, default=6)
    main(**vars(ap.parse_args()))
