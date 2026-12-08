"""Poster figures (EECS 182/282A poster session, Dec 2026).

Reads results/ and logs/ only (no training, no datasets) and writes, under
figures/poster/ by default:

  training_loss.{svg,png}  training loss vs data seen, mean of the 3 fresh
                           seeds, for every optimizer on MLP-128/256/512, the
                           dense and the MoE transformer (Fig. 1 of the paper
                           shows validation loss and has no MoE panel)
  speedups.{svg,png}       token and FLOP speedup over AdamW per model:
                           dot = geometric mean over the 3x3 seed pairs,
                           bar = min-max, hollow = extrapolated past AdamW's 2x

    uv run python scripts/poster_figures.py [--out DIR] [--no-flop-fix]

FLOP fix (peer review, R5): muonarch/flops.py counts the backward pass of the
MLP's first layer as 4*fan_in*fan_out per example, but its input is the image,
which needs no gradient, so training spends only 2*fan_in*fan_out there. By
default this script removes that term from the MLP runs' model FLOPs before
computing FLOP speedups; --no-flop-fix reproduces the paper's current numbers.
The transformers are unaffected (their first matrices take trained embeddings).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from muonarch import analysis as an  # noqa: E402

STUDIES = ["mlp128", "mlp256", "mlp512", "dense", "moe"]
OPTS = ["adamw", "muon", "moonlight", "muonall", "lionmuon", "manifold"]
VARIANTS = OPTS[1:]
NAME = {"adamw": "AdamW", "muon": "Muon", "moonlight": "Moonlight", "muonall": "MuonAll",
        "lionmuon": "Lion-Muon", "manifold": "Manifold Muon"}
# Same colours as the paper figures (muonarch/figures.py OPT_COLOR); AdamW
# dashed as the baseline.
COL = {"adamw": "#3a3a38", "muon": "#2a78d6", "moonlight": "#eda100", "muonall": "#e87ba4",
       "lionmuon": "#6b3fa0", "manifold": "#008300"}
TITLE = {"mlp128": "MLP-128", "mlp256": "MLP-256", "mlp512": "MLP-512",
         "dense": "Dense transformer", "moe": "MoE transformer"}
DASH = (0, (5, 2.5))
MLP_IN = 3072

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "svg.fonttype": "path",
    "axes.edgecolor": "#c9c9c9", "axes.linewidth": 1, "axes.labelcolor": "#444",
    "xtick.color": "#666", "ytick.color": "#666", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 1})


def training_curves(root: Path) -> dict:
    """study -> optimizer -> (x, mean training loss) over the fresh seeds."""
    out = {}
    for st in STUDIES:
        by = {}
        for f in sorted((root / "results" / st).glob("*.json")):
            d = json.loads(f.read_text())
            c = d["config"]
            if (c["phase"] == "fresh_seed" and c["budget_multiplier"] == 1.0
                    and d["status"] == "completed"):
                by.setdefault(c["optimizer"], []).append(d["hash"])
        out[st] = {}
        for opt in OPTS:
            runs = []
            for h in by.get(opt, []):
                pts = []
                for line in (root / "logs" / st / f"{h}.jsonl").read_text().splitlines():
                    e = json.loads(line)
                    if e.get("t") == "eval" and e.get("train_loss") is not None:
                        pts.append((e["images_or_tokens"], e["train_loss"]))
                runs.append(pts)
            if not runs:
                continue
            n = min(len(r) for r in runs)
            x = np.array([runs[0][i][0] for i in range(n)], dtype=float)
            y = np.mean([[r[i][1] for i in range(n)] for r in runs], axis=0)
            out[st][opt] = (x, y)
    return out


def fix_mlp_flops(df):
    """Drop the MLP first layer's input-gradient FLOPs (see module docstring)."""
    df = df.copy()
    for c in ("flops_model", "flops_optimizer", "flops_total"):
        df[c] = df[c].astype(float)
    for st in ("mlp128", "mlp256", "mlp512"):
        w = int(st[3:])
        dims = [MLP_IN, w, w, w, 10]
        share = 2 * MLP_IN * w / (6 * sum(a * b for a, b in zip(dims, dims[1:])))
        m = df["study"] == st
        df.loc[m, "flops_model"] = df.loc[m, "flops_model"] * (1 - share)
        df.loc[m, "flops_total"] = df.loc[m, "flops_model"] + df.loc[m, "flops_optimizer"].fillna(0)
    return df


def speedups(df) -> dict:
    out = {"tok": {}, "flop": {}}
    gm = lambda m: float(np.exp(np.nanmean(np.log(m))))  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for st in STUDIES:
            tok = an.token_speedup_range(st, df)
            fl = an.flop_speedup_range(st, df)
            ex = an.speedup_extrapolation(st, df)
            out["tok"][st] = {o: (tok.loc[o, "speedup_min"], tok.loc[o, "speedup_max"],
                                  gm(tok.loc[o, "matrix"]),
                                  bool(ex.loc[o, "extrapolated"]) if o in ex.index else False)
                              for o in tok.index}
            out["flop"][st] = {o: (fl.loc[o, "speedup_min"], fl.loc[o, "speedup_max"],
                                   gm(fl.loc[o, "matrix"]), False) for o in fl.index}
    return out


START_FRAC = 0.2  # training-loss panels show 20%-100% of training


def plot_training_loss(curves: dict, out: Path) -> None:
    fig, axs = plt.subplots(3, 2, figsize=(6.5, 7.0))
    for ax, st in zip(axs.flat, STUDIES):
        img = st.startswith("mlp")
        full = max(x.max() for x, _ in curves[st].values()) / 1e6
        full = 0.901 if img else 20.0 if st in ("dense", "moe") else full
        for opt in OPTS:
            if opt not in curves[st]:
                continue
            x, y = curves[st][opt]
            ax.plot(x / 1e6, y, color=COL[opt], lw=2, ls=DASH if opt == "adamw" else "-",
                    solid_capstyle="round", zorder=4 if opt == "adamw" else 3)
        ax.axvspan(0.8 * full, full, color="#f3f3f3", zorder=0, lw=0)
        ax.text(0.9 * full, 1.0, "LR decay", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8.5, color="#777")
        # Start at START_FRAC of training and fit the y-axis to every visible
        # point, so no curve leaves the frame (early loss is far higher).
        x0 = START_FRAC * full
        vis = [v for x, y in curves[st].values() for xx, v in zip(x / 1e6, y) if xx >= x0 - 1e-9]
        lo, hi = min(vis), max(vis)
        pad = 0.04 * (hi - lo)
        ax.set_ylim(lo - pad, hi + 1.6 * pad)
        ax.set_xlim(x0, full)
        ax.set_title(TITLE[st], fontsize=10.5, loc="left", color="#222", pad=11, fontweight="bold")
        ax.set_xlabel("Images seen (millions)" if img else "Tokens seen (millions)", fontsize=9)
        if st in ("mlp128", "mlp512", "moe"):
            ax.set_ylabel("Training loss", fontsize=9)
    lg = axs.flat[5]
    lg.axis("off")
    handles = [Line2D([0], [0], color=COL[o], lw=2.5, ls=DASH if o == "adamw" else "-") for o in OPTS]
    lg.legend(handles, [NAME[o] + (" (baseline)" if o == "adamw" else "") for o in OPTS],
              loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False, fontsize=10,
              handlelength=2.4, labelspacing=0.55)
    fig.tight_layout(h_pad=1.6, w_pad=1.2)
    for ext in ("svg", "png"):
        fig.savefig(out / f"training_loss.{ext}", dpi=300)
    plt.close(fig)


def plot_speedups(sp: dict, out: Path, flop_fixed: bool) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 7.5), sharey=True)
    rows, y, seps = [], 0.0, []
    for st in STUDIES:
        for v in VARIANTS:
            rows.append((st, v, y))
            y += 1
        seps.append(y - 0.5)
        y += 1.5
    flop_title = "Per FLOP (optimizer included)" + ("" if flop_fixed else " — uncorrected")
    for ax, key, title in [(axs[0], "tok", "Per example"), (axs[1], "flop", flop_title)]:
        ax.axvspan(0.005, 1, color="#f6f6f6", zorder=0, lw=0)
        ax.axvline(1, color=COL["adamw"], lw=1.2, ls=DASH, zorder=1)
        for st, v, yy in rows:
            lo, hi, g, ext = sp[key][st][v]
            ax.plot([lo, hi], [yy, yy], color=COL[v], lw=3, solid_capstyle="round", alpha=0.45, zorder=2)
            ax.scatter([g], [yy], s=42, facecolor="white" if ext else COL[v],
                       edgecolor=COL[v] if ext else "white", linewidth=2, zorder=3)
            ax.text(hi * 1.06, yy, f"{g:.2f}×", va="center", fontsize=8, color="#444")
        ax.set_xscale("log")
        ax.set_xlim(0.007 if key == "flop" else 0.6, 4.2 if key == "flop" else 4.0)
        ax.set_xticks([0.01, 0.1, 1] if key == "flop" else [0.7, 1, 2, 3])
        ax.tick_params(labelsize=8.5)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.minorticks_off()
        ax.set_title(title, fontsize=10, loc="left", color="#222", fontweight="bold")
        ax.grid(axis="y", visible=False)
        ax.text(0.98 if key == "tok" else 0.02, 0.006, "◀ slower than AdamW", transform=ax.transAxes,
                fontsize=8, color="#666", va="bottom", ha="right" if key == "tok" else "left")
        for g in seps[:-1]:
            ax.axhline(g + 0.45, color="#dddddd", lw=1)
    axs[0].set_yticks([r[2] for r in rows])
    axs[0].set_yticklabels([NAME[r[1]] for r in rows], fontsize=8.5)
    for i, st in enumerate(STUDIES):
        axs[0].text(-0.62, rows[i * len(VARIANTS)][2] - 1.0, TITLE[st],
                    transform=axs[0].get_yaxis_transform(), fontsize=9.5, fontweight="bold",
                    color="#222", ha="left", va="bottom")
    axs[0].invert_yaxis()
    leg = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#666", markeredgecolor="white",
                  markersize=9, label="geometric mean, 3×3 seed pairs"),
           Line2D([0], [0], color="#999", lw=4, alpha=0.6, label="min–max over seed pairs"),
           Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#666",
                  markeredgewidth=2, markersize=9, label="hollow: extrapolated past 2×"),
           Line2D([0], [0], color=COL["adamw"], lw=1.2, ls=DASH, label="AdamW = 1×")]
    fig.legend(handles=leg, loc="lower center", ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.55, -0.005), columnspacing=1.2)
    fig.tight_layout(rect=(0.03, 0.07, 1, 1), w_pad=1.2)
    for ext in ("svg", "png"):
        fig.savefig(out / f"speedups.{ext}", dpi=300)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "figures" / "poster")
    p.add_argument("--no-flop-fix", action="store_true")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    df = an.load_results(ROOT)
    if not a.no_flop_fix:
        df = fix_mlp_flops(df)
    plot_training_loss(training_curves(ROOT), a.out)
    plot_speedups(speedups(df), a.out, flop_fixed=not a.no_flop_fix)
    print(f"wrote {a.out.relative_to(ROOT) if a.out.is_relative_to(ROOT) else a.out}/"
          "{training_loss,speedups}.{svg,png}")


if __name__ == "__main__":
    main()
