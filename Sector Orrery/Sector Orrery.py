"""
Sector Orrery.py
================
Vertical reel: the 11 US sector ETFs as planets orbiting the S&P 500.

THE MATHS
For each sector ETF i and SPY, daily adjusted closes. Relative price:

    R_i,t = P_i,t / P_SPY,t

RS-ratio (is the sector beating the market, relative to its own recent norm):

    X_i,t = 100 * R_i,t / SMA_63(R_i)_t          (> 100 = stronger than usual)

RS-momentum (is that relative strength rising or fading):

    Y_i,t = 100 * X_i,t / X_i,t-10               (> 100 = improving)

Each sector is a planet at (X - 100, Y - 100) on the orbit plane, with SPY as
the sun at the origin. The four quadrants are the standard relative-rotation
reading: LEADING (+,+), WEAKENING (+,-), LAGGING (-,-), IMPROVING (-,+).
Sectors tend to move clockwise through them, which is why it looks like orbits.
Colour = RS-ratio on the house ramp (blue lagging -> red leading).

THE CLAIM
Sector leadership does not stay put. Over the last year the top sector by
RS-ratio changed hands many times, and most sectors passed through all four
quadrants. Both numbers are computed in validate().

WHAT THIS IS NOT
Not a forecast and not a trading signal. Not the proprietary JdK RS-Ratio; it
is a transparent RRG-style approximation (63-day normalisation, 10-day
momentum) and the docstring says so. The planet orbits are a picture of
relative strength and its change, not physical motion.

NO SYNTHETIC FALLBACK. A failed fetch is a hard failure.

    python "Sector Orrery.py" --smoke   # 4 preview frames
    python "Sector Orrery.py"           # full reel -> sector_orrery.mp4

Resolution: 1440x2560 @ 30 FPS, 15 s, the planets move on every frame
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
    "BENCH": "SPY",
    "SECTORS": ["XLK", "XLC", "XLY", "XLF", "XLI", "XLV",
                "XLP", "XLE", "XLB", "XLU", "XLRE"],
    "PERIOD": "2y",
    "NORM": 63,
    "MOM": 10,
    "SHOW_DAYS": 252,
    "TAIL": 16,
    "SMOOTH": 8,
    "FPS": 30, "DUR_SEC": 15.0,
    "W": 1440, "H": 2560, "DPI": 400 / 3,
    "BOX_ASPECT": (1.0, 1.0, 0.42),
    "ZOOM": 1.62,
}
THEME = {
    "BG": "#000000", "TEXT": "#ffffff", "TEXT_DIM": "#8a8a8a",
    "ORANGE": "#ff9500", "CYAN": "#00f2ff", "YELLOW": "#ffd400",
    "RED": "#ff3050", "GREEN": "#00ff8c", "FONT": FONT_SANS,
}
CMAP = LinearSegmentedColormap.from_list(
    "rs", ["#123a8c", "#0066ff", "#00f2ff", "#00ff8c", "#ffd400", "#ff9500",
           "#ff3050"], N=256)
QUAD = {(1, 1): "LEADING", (1, -1): "WEAKENING",
        (-1, -1): "LAGGING", (-1, 1): "IMPROVING"}


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ---------------------------------------------------------------- DATA
def fetch():
    path = os.path.join(BASE_DIR, "_cache", "closes.csv")
    if os.path.exists(path):
        log(f"[Data] cache {path}")
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    tick = [CONFIG["BENCH"]] + CONFIG["SECTORS"]
    log(f"[Data] fetching {tick}")
    px = yf.download(tick, period=CONFIG["PERIOD"], interval="1d",
                     progress=False, auto_adjust=True)["Close"]
    px = px[tick].dropna()
    if len(px) < CONFIG["SHOW_DAYS"] + CONFIG["NORM"] + CONFIG["MOM"]:
        raise SystemExit(f"only {len(px)} rows; refusing to draw a synthetic tape")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    px.to_csv(path)
    return px


# ------------------------------------------------------------- COMPUTE
def compute(px):
    c = CONFIG
    rel = px[c["SECTORS"]].div(px[c["BENCH"]], axis=0)
    X = 100 * rel / rel.rolling(c["NORM"]).mean()
    Y = 100 * X / X.shift(c["MOM"])
    X = X.ewm(span=CONFIG["SMOOTH"]).mean().dropna()
    Y = Y.ewm(span=CONFIG["SMOOTH"]).mean().dropna()
    idx = X.index.intersection(Y.index)[-c["SHOW_DAYS"]:]
    X, Y = X.loc[idx] - 100, Y.loc[idx] - 100
    # soft compression: tanh keeps the busy centre readable and the far
    # excursions on the disc; it is monotone, so quadrant and order are kept
    sx = float(np.quantile(np.abs(X.values), 0.80))
    sy = float(np.quantile(np.abs(Y.values), 0.80))
    return {"X": X, "Y": Y, "px": np.tanh(X.values / (1.4 * sx)),
            "py": np.tanh(Y.values / (1.4 * sy)),
            "dates": idx, "sectors": c["SECTORS"]}


# ------------------------------------------------------------ VALIDATE
def validate(d):
    X, Y = d["X"], d["Y"]
    leader = X.idxmax(axis=1)
    changes = int((leader != leader.shift(1)).sum() - 1)
    quads = {s: {(int(np.sign(a)), int(np.sign(b)))
                 for a, b in zip(X[s], Y[s]) if a != 0 and b != 0}
             for s in d["sectors"]}
    all4 = sum(len(q) == 4 for q in quads.values())
    first_leader, last_leader = leader.iloc[0], leader.iloc[-1]
    lead_days = leader.value_counts()

    assert len(X) == CONFIG["SHOW_DAYS"], f"{len(X)} sessions, want {CONFIG['SHOW_DAYS']}"
    assert 0 <= changes < len(X), f"leader changes {changes} out of range"
    assert 0 <= all4 <= len(d["sectors"])
    assert float(np.abs(X.values).max()) < 40, "RS-ratio offset implausible"

    figs = {
        "n_sectors": str(len(d["sectors"])),
        "n_sessions": str(len(X)),
        "leader_changes": str(changes),
        "all_four": str(all4),
        "first_leader": str(first_leader),
        "last_leader": str(last_leader),
        "most_days_leader": str(lead_days.index[0]),
        "most_days": str(int(lead_days.iloc[0])),
        "start": d["dates"][0].strftime("%b %Y"),
        "end": d["dates"][-1].strftime("%b %Y"),
    }
    with open(os.path.join(BASE_DIR, "figures.json"), "w") as fh:
        json.dump(figs, fh, indent=1)
    log(f"[Validate] {figs}")
    d["figs"] = figs
    d["leader"] = list(leader.values)
    return figs


def prepare():
    d = compute(fetch())
    validate(d)
    return d


# -------------------------------------------------------------- RENDER
def _day_at(idx, total, n):
    """Fractional day: time runs from the first frame to the last, with no
    held frames, so every frame moves (sub-day steps are interpolated)."""
    c = CONFIG
    b = idx / max(total - 1, 1)
    return c["TAIL"] + b * (n - 1 - c["TAIL"])


def render_frame(idx, d, total, out_path):
    c, f = CONFIG, d["figs"]
    n = len(d["dates"])
    kf = _day_at(idx, total, n)
    k = int(np.floor(kf)); fr = kf - k; k2 = min(k + 1, n - 1)
    kd = int(round(kf))
    t = idx / max(total - 1, 1)
    PX, PY = d["px"], d["py"]
    lim = 1.12

    fig = plt.figure(figsize=(c["W"] / c["DPI"], c["H"] / c["DPI"]),
                     dpi=c["DPI"], facecolor=THEME["BG"])
    fig.text(0.5, 0.962, "LEADERSHIP NEVER STAYS", ha="center",
             fontsize=26, fontweight="bold", color=THEME["TEXT"],
             family=THEME["FONT"])
    fig.text(0.5, 0.936,
             f"{f['n_sectors']} US sector ETFs orbiting the S&P 500  ·  daily",
             ha="center", fontsize=13, color=THEME["ORANGE"], family=THEME["FONT"])
    fig.text(0.5, 0.905,
             "X  strength vs market     Y  is it rising     colour  strength",
             ha="center", fontsize=10.5, color=THEME["TEXT_DIM"], family=FONT_MONO)

    ax = fig.add_axes([-0.22, 0.16, 1.44, 0.74], projection="3d",
                      facecolor=THEME["BG"])

    # orbit guides on the plane
    th = np.linspace(0, 2 * np.pi, 240)
    for r in (0.33, 0.66, 1.0):
        ax.plot(r * np.cos(th), r * np.sin(th), 0 * th, color="#2a3550",
                linewidth=0.8, alpha=0.9, zorder=1)
    ax.plot([-lim, lim], [0, 0], [0, 0], color="#2a3550", lw=0.8, zorder=1)
    ax.plot([0, 0], [-lim, lim], [0, 0], color="#2a3550", lw=0.8, zorder=1)
    for (sx, sy), name in QUAD.items():
        ax.text(sx * 0.80, sy * 0.80, 0, name, color=THEME["TEXT_DIM"],
                fontsize=9.5, ha="center", va="center", family=FONT_MONO,
                zorder=5)

    # the sun
    for s, a in ((2600, 0.05), (1300, 0.10), (520, 0.25), (170, 1.0)):
        ax.scatter([0], [0], [0], s=s, color=THEME["YELLOW"], alpha=a,
                   edgecolors="none", depthshade=False, zorder=10)
    ax.text(0, 0, -0.16, "SPY", color=THEME["YELLOW"], fontsize=11,
            ha="center", va="top", fontweight="bold", family=FONT_MONO, zorder=30)

    # planets with fading comet tails
    lo = max(k - c["TAIL"], 0)
    for j, name in enumerate(d["sectors"]):
        x0 = PX[k, j] * (1 - fr) + PX[k2, j] * fr
        y0 = PY[k, j] * (1 - fr) + PY[k2, j] * fr
        xs = np.append(PX[lo:k + 1, j], x0)
        ys = np.append(PY[lo:k + 1, j], y0)
        m = len(xs)
        col = CMAP(np.clip(0.5 + 0.5 * x0, 0, 1))
        for q in range(m - 1):
            a = 0.05 + 0.75 * ((q + 1) / m) ** 1.5
            ax.plot(xs[q:q + 2], ys[q:q + 2], [0, 0], color=col, alpha=a,
                    linewidth=1.0 + 4.0 * (q + 1) / m, zorder=15)
        for s, a in ((1400, 0.08), (520, 0.22), (170, 1.0)):
            ax.scatter([x0], [y0], [0], s=s, color=col, alpha=a,
                       edgecolors="none", depthshade=False, zorder=20)
        ax.text(x0, y0, 0.09, name, color=THEME["TEXT"], fontsize=11.5,
                ha="center", va="bottom", family=FONT_MONO, zorder=40)

    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-0.6, 0.6)
    ax.view_init(elev=50 + 4 * np.sin(t * np.pi), azim=-72 + 40 * t)
    ax.set_box_aspect(c["BOX_ASPECT"], zoom=c["ZOOM"])
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_alpha(0); pane.pane.set_edgecolor((0, 0, 0, 0))
    ax.axis("off")

    # live readout: the date and the current leader, from computed arrays
    fig.text(0.5, 0.165, d["dates"][kd].strftime("%d %b %Y").upper(),
             ha="center", fontsize=14, color=THEME["TEXT_DIM"], family=FONT_MONO)
    fig.text(0.5, 0.140, f"leader today  {d['leader'][kd]}", ha="center",
             fontsize=13, color=THEME["ORANGE"], family=FONT_MONO)
    fig.text(0.5, 0.090,
             f"THE LEADER CHANGED {f['leader_changes']} TIMES IN {f['n_sessions']} SESSIONS",
             ha="center", fontsize=17, color=THEME["CYAN"], fontweight="bold",
             family=THEME["FONT"])
    fig.text(0.5, 0.062,
             f"{f['all_four']} of {f['n_sectors']} sectors passed through all four quadrants",
             ha="center", fontsize=12, color=THEME["TEXT_DIM"], family=THEME["FONT"])
    fig.text(0.075, 0.018, f"{f['start']} to {f['end']}", ha="left", va="bottom",
             fontsize=10.5, color=THEME["TEXT_DIM"], alpha=0.75, family=FONT_MONO)
    fig.text(0.925, 0.018, "@quant.dhawan", ha="right", va="bottom",
             fontsize=11, color=THEME["TEXT_DIM"], alpha=0.75, family=THEME["FONT"])

    fig.savefig(out_path, dpi=c["DPI"], facecolor=THEME["BG"])
    plt.close(fig)


# ------------------------------------------------------------- COMPILE
_D = None


def _init():
    global _D
    _D = prepare_quiet()


def prepare_quiet():
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        return prepare()


def _job(args):
    idx, total, path = args
    render_frame(idx, _D, total, path)
    return idx


def frame_total():
    c = CONFIG
    return int(round(c["FPS"] * c["DUR_SEC"]))


def main(smoke=False, frames=None, workers=6):
    t0 = time.time(); log("=== SECTOR ORRERY REEL ===")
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
    out = os.path.join(BASE_DIR, "sector_orrery.mp4")
    log("Encoding (h264_nvenc, CPU fallback)...")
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
