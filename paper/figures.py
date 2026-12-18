"""Figures and generated LaTeX (numbers, tables) for the paper, from paper/data/results.json only.

python paper/figures.py            -> paper/figures/*.pdf, paper/generated/*.tex
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "data" / "results.json").read_text())
NAMES = json.loads((HERE / "data" / "task_names.json").read_text())
FIG, GEN = HERE / "figures", HERE / "generated"
DOCS_FIG = HERE.parent / "docs" / "figures"
FIG.mkdir(exist_ok=True)
GEN.mkdir(exist_ok=True)
DOCS_FIG.mkdir(parents=True, exist_ok=True)

# Fixed body-identity color palette:
BODY = {"franka": "#257de0", "aloha": "#f47230"}
CROSS = "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL = {"franka": "Franka (LIBERO)", "aloha": "ALOHA (RoboTwin)"}
SPEC = {"franka": "sf", "aloha": "sa"}
TEXTWIDTH = 6.5  # inches, article class with 1in margins

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

M = D["matrix"]
RUNS = M["runs"]
SEEDS = list(M["plan"]["seeds"])
MARGIN = D["meta"]["equivalence_margin"]


def run(arm: str, k: int, block: dict = M) -> dict:
    return block["runs"][f"cp_{arm}_s{k}"]


# --- Figure: H1 -----------------------------------------------------------------------------------------


def fig_h1() -> None:
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.66, 1.8))
    h = M["h1"]["effect"]
    ax.axvspan(-12, -MARGIN, color="#f3f3f3", lw=0, zorder=0)
    ax.axvline(-MARGIN, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.axvline(0, color=INK2, lw=0.8)
    ax.text(-MARGIN - 0.25, 1.48, f"outside the\n$-{MARGIN:g}$ margin", ha="right", va="center", fontsize=7, color=INK2)
    for y, e in enumerate(["aloha", "franka"]):
        r = h[e]
        # Deterministic vertical stagger so tied seeds (e.g., two -1.2 ALOHA seeds) stay distinct.
        order = np.argsort(r["per_seed"])
        offsets = np.zeros(len(r["per_seed"]))
        for rank, idx in enumerate(order):
            offsets[idx] = ((rank % 3) - 1) * 0.045
        ax.scatter(r["per_seed"], y + 0.24 + offsets, s=16, color=BODY[e], alpha=0.65, lw=0, zorder=3)
        ax.plot([r["low"], r["high"]], [y, y], color=BODY[e], lw=2, solid_capstyle="round", zorder=4)
        ax.scatter([r["mean"]], [y], s=34, color=BODY[e], edgecolor="white", lw=1.2, zorder=5)
        ax.plot([r["lower_bound"]] * 2, [y - 0.13, y + 0.13], color=INK, lw=1.1, zorder=5)
        ax.text(
            r["high"] + 0.35,
            y,
            f"{r['mean']:+.1f} [{r['low']:+.1f}, {r['high']:+.1f}]".replace("-", "\u2212"),
            va="center",
            fontsize=7.5,
            color=INK,
        )
    ax.set_yticks([0, 1], [LABEL["aloha"], LABEL["franka"]])
    ax.set_ylim(-0.5, 1.85)
    ax.set_xlim(-8.6, 9.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"$T_{\mathrm{VLM}}$ = shared VLM $-$ specialist (success, points)")
    fig.savefig(FIG / "h1.pdf")
    fig.savefig(DOCS_FIG / "h1.png", dpi=220)
    plt.close(fig)


# --- Figure: H4 per layer and over training ------------------------------------------------------------


def fig_h4() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.15), gridspec_kw={"width_ratios": [1.05, 1.05]})
    per = M["h4"]["per_layer_descriptive"]
    L = D["meta"]["n_vlm_layers"]
    arr = np.array([[np.nan if v is None else v for v in per[str(k)]] for k in SEEDS])
    x = np.arange(L)
    for row in arr:
        a.plot(x, row, color="#b8b8b8", lw=0.7, zorder=2)
    mean = np.nanmean(arr, axis=0)
    a.plot(x, mean, color=CROSS, lw=2, marker="o", ms=3.5, zorder=3)
    a.axhline(0, color=INK2, lw=0.8)
    a.axvspan(L / 2 - 0.5, L - 0.5, color="#f6f6f6", lw=0, zorder=0)
    a.text(L * 0.75 - 0.5, 0.17, "upper half", ha="center", fontsize=7, color=INK2)
    a.text(L * 0.25 - 0.5, 0.17, "lower half", ha="center", fontsize=7, color=INK2)
    a.set_xlim(-0.5, L - 0.5)
    a.set_ylim(-0.2, 0.2)
    a.set_xlabel("VLM layer feeding the action expert")
    a.set_ylabel(r"debiased cosine $\hat\rho_{l}$")
    a.set_title("(a) Cross-body cosine, per layer", loc="left")
    a.text(L - 0.7, -0.17, "grey: seeds; green: mean", ha="right", fontsize=7, color=INK2)

    keys = (
        ("raw_aloha", BODY["aloha"], "ALOHA vs ALOHA"),
        ("raw_franka", BODY["franka"], "Franka vs Franka"),
        ("raw_cross", CROSS, "Franka vs ALOHA"),
    )
    steps = np.array(M["h4_course"][str(SEEDS[0])]["step"]) / 1000
    for key, c, name in keys:
        vals = np.array([M["h4_course"][str(k)][key] for k in SEEDS])
        m, s = vals.mean(0), vals.std(0, ddof=1)
        b.fill_between(steps, m - s, m + s, color=c, alpha=0.15, lw=0)
        b.plot(steps, m, color=c, lw=2, label=name)
    b.axhline(0, color=INK2, lw=0.8)
    b.set_xlim(0, steps[-1] + 1.0)
    b.set_xlabel("training step (thousands)")
    b.set_ylabel("cosine of VLM gradients")
    b.set_title("(b) Two mini-batches, over training", loc="left")
    b.legend(loc="upper right", fontsize=7, handlelength=1.6)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG / "h4.pdf")
    fig.savefig(DOCS_FIG / "h4.png", dpi=220)
    plt.close(fig)


# --- Figure: pilot ---------------------------------------------------------------------------------------


def fig_pilot() -> None:
    p = D["pilot"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 1.95))
    ks = sorted(int(k) for k in p["open_loop"])
    for e in ("franka", "aloha"):
        y = np.array([p["open_loop"][str(k)][e]["mean"] for k in ks])
        a.plot(np.array(ks) / 1000, y / y[0], color=BODY[e], lw=2, marker="o", ms=3.5)
        a.text(ks[-1] / 1000 + 0.6, y[-1] / y[0], LABEL[e].split()[0], va="center", fontsize=7, color=INK)
    a.set_xlim(4, 34)
    a.set_xlabel("pilot checkpoint (k steps)")
    a.set_ylabel("held-out action MSE\n(relative to 5k)")
    a.set_title("(a) Open-loop error keeps falling", loc="left")

    ss = sorted(int(k) for k in p["success"])
    for e in ("franka", "aloha"):
        y = [p["success"][str(k)][e] for k in ss]
        b.plot(np.array(ss) / 1000, y, color=BODY[e], lw=2, marker="o", ms=4)
        lo, hi = p["final_interval"][e]
        b.plot([30.0, 30.0], [lo, hi], color=BODY[e], lw=1, alpha=0.6)
        b.text(31, y[-1], LABEL[e].split()[0], va="center", fontsize=7, color=INK)
    b.set_xticks([20, 30])
    b.set_xlim(17, 35)
    b.set_ylim(0, 70)
    b.set_xlabel("checkpoint + cool-down (k steps)")
    b.set_ylabel("closed-loop success (%)")
    b.set_title("(b) Success still rising at 30k", loc="left")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG / "pilot.pdf")
    plt.close(fig)


# --- Figure: per-task ------------------------------------------------------------------------------------


def task_diffs(e: str) -> list[tuple[str, float, int, int]]:
    out = []
    for t in run("usep", SEEDS[0])["tasks"][e]:
        u = sum(run("usep", k)["tasks"][e][t][0] for k in SEEDS)
        s = sum(run(SPEC[e], k)["tasks"][e][t][0] for k in SEEDS)
        n = sum(run("usep", k)["tasks"][e][t][1] for k in SEEDS)
        out.append((t, 100 * (u - s) / n, u, s))
    return out


def short(t: str, *, truncate: bool = True) -> str:
    if t in NAMES:
        suite, i = t.split("/")
        name = NAMES[t]
        if truncate and len(name) > 46:
            name = name[:44] + "…"
        return f"{'Goal' if suite == 'libero_goal' else 'Long'}-{i}: {name}"
    return t.replace("_", " ")


def fig_tasks() -> None:
    rows = {e: sorted(task_diffs(e), key=lambda r: r[1]) for e in ("franka", "aloha")}
    fig, axes = plt.subplots(2, 1, figsize=(TEXTWIDTH, 4.9), sharex=True, gridspec_kw={"height_ratios": [20, 11]})
    for ax, e in zip(axes, ("franka", "aloha"), strict=True):
        r = rows[e]
        y = np.arange(len(r))
        ax.barh(y, [d for _, d, _, _ in r], color=BODY[e], height=0.72, lw=0)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(y, [short(t) for t, _, _, _ in r], fontsize=6.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-12, 12)
        ax.set_title(LABEL[e], loc="left")
    axes[-1].set_xlabel("shared $-$ specialist (points)")
    fig.tight_layout(h_pad=0.8)
    fig.savefig(FIG / "tasks.pdf")
    plt.close(fig)


# --- Generated LaTeX ----------------------------------------------------------------------------------------


def paired(a: list[float], b: list[float]) -> tuple[float, float, float]:
    d = np.array(a) - np.array(b)
    t = stats.ttest_1samp(d, 0.0)
    return float(d.mean()), float(d.std(ddof=1)), float(t.pvalue)


def tex_row(*cells: object) -> str:
    return " & ".join(str(c) for c in cells) + " \\\\"


def mnum(s: str) -> str:
    """Wrap signed numbers in \\ensuremath so LaTeX uses proper minus signs and never line-breaks after '-'."""
    return f"\\ensuremath{{{s}}}"


def gen() -> None:
    h = M["h1"]["effect"]
    n4 = M["h4"]["network"]
    l4 = M["h4"]["layers"]
    share = {e: np.mean([M["gradient_norm_share"][str(k)][e] for k in SEEDS]) for e in ("franka", "aloha")}
    raw = {
        key: np.mean([np.mean(M["h4_course"][str(k)][key][1:]) for k in SEEDS])
        for key in ("raw_franka", "raw_aloha", "raw_cross")
    }
    raw_cross_disp = 0.0 if abs(raw["raw_cross"]) < 5e-4 else raw["raw_cross"]
    ol = {
        e: paired(
            [run("usep", k)["open_loop"][e]["mean"] for k in SEEDS],
            [run(SPEC[e], k)["open_loop"][e]["mean"] for k in SEEDS],
        )
        for e in ("franka", "aloha")
    }
    ol_spec = {e: float(np.mean([run(SPEC[e], k)["open_loop"][e]["mean"] for k in SEEDS])) for e in ("franka", "aloha")}
    spec_mean = {e: np.mean([run(SPEC[e], k)["success"][e] for k in SEEDS]) for e in ("franka", "aloha")}
    usep_mean = {e: np.mean([run("usep", k)["success"][e] for k in SEEDS]) for e in ("franka", "aloha")}
    layer11 = float(np.mean([M["h4"]["per_layer_descriptive"][str(k)][11] for k in SEEDS]))
    vlm_clip = {
        arm: float(100 * np.mean([run(arm, k)["vlm_clip_frac"] for k in SEEDS])) for arm in ("sf", "sa", "usep")
    }
    rg = M["render_gap"]["h1"]
    macros = {
        "NSeeds": len(SEEDS),
        "Steps": f"{M['plan']['steps'] // 1000}k",
        "TotalSteps": f"{int(M['plan']['steps'] * (1 + M['plan']['cooldown_frac'])):,}".replace(",", "{,}"),
        "Margin": f"{MARGIN:g}",
        "FrankaMean": mnum(f"{h['franka']['mean']:+.1f}"),
        "FrankaLow": mnum(f"{h['franka']['low']:+.1f}"),
        "FrankaHigh": mnum(f"{h['franka']['high']:+.1f}"),
        "FrankaP": f"{h['franka']['p']:.3f}",
        "FrankaPHolm": f"{h['franka']['p_holm']:.3f}",
        "FrankaLB": mnum(f"{h['franka']['lower_bound']:+.1f}"),
        "FrankaSD": f"{h['franka']['sd']:.1f}",
        "FrankaMDE": f"{h['franka']['mde']:.1f}",
        "AlohaMean": mnum(f"{h['aloha']['mean']:+.1f}"),
        "AlohaLow": mnum(f"{h['aloha']['low']:+.1f}"),
        "AlohaHigh": mnum(f"{h['aloha']['high']:+.1f}"),
        "AlohaP": f"{h['aloha']['p']:.3f}",
        "AlohaPHolm": f"{h['aloha']['p_holm']:.3f}",
        "AlohaLB": mnum(f"{h['aloha']['lower_bound']:+.1f}"),
        "AlohaSD": f"{h['aloha']['sd']:.1f}",
        "AlohaMDE": f"{h['aloha']['mde']:.1f}",
        "AlohaSpec": f"{spec_mean['aloha']:.1f}",
        "FrankaSpec": f"{spec_mean['franka']:.1f}",
        "AlohaShared": f"{usep_mean['aloha']:.1f}",
        "FrankaShared": f"{usep_mean['franka']:.1f}",
        "AlohaLBRel": f"{-100 * h['aloha']['lower_bound'] / spec_mean['aloha']:.0f}",
        "AlohaMarginRel": f"{100 * MARGIN / spec_mean['aloha']:.0f}",
        "ShareFranka": f"{share['franka']:.2f}",
        "ShareAloha": f"{share['aloha']:.2f}",
        "PilotShareAloha": f"{D['pilot']['gradient_norm_share']['aloha']:.2f}",
        "RhoMean": mnum(f"{n4['test']['mean']:+.3f}"),
        "RhoLow": mnum(f"{n4['test']['low']:+.3f}"),
        "RhoHigh": mnum(f"{n4['test']['high']:+.3f}"),
        "RhoP": f"{n4['test']['p']:.2f}",
        "RhoSignP": f"{n4['sign_test_p']:.2f}",
        "RhoMin": mnum(f"{min(n4['per_seed'].values()):+.3f}"),
        "RhoMax": mnum(f"{max(n4['per_seed'].values()):+.3f}"),
        "LayerElevenMean": mnum(f"{layer11:+.3f}"),
        "LayerContrastMean": mnum(f"{l4['test']['mean']:+.3f}"),
        "LayerContrastP": f"{l4['test']['p']:.2f}",
        "RawFranka": f"{raw['raw_franka']:.2f}",
        "RawAloha": f"{raw['raw_aloha']:.2f}",
        "RawCross": f"{raw_cross_disp:.3f}",
        "OLFrankaDiff": mnum(f"{ol['franka'][0]:+.4f}"),
        "OLFrankaP": f"{ol['franka'][2]:.2f}",
        "OLFrankaSpec": f"{ol_spec['franka']:.2f}",
        "OLAlohaDiff": mnum(f"{ol['aloha'][0]:+.4f}"),
        "OLAlohaP": f"{ol['aloha'][2]:.2f}",
        "OLAlohaSpec": f"{ol_spec['aloha']:.3f}",
        "RenderGapP": f"{rg['p']:.2f}",
        "VlmClipUsep": f"{vlm_clip['usep']:.1f}",
        "VlmClipSF": f"{vlm_clip['sf']:.1f}",
        "VlmClipSA": f"{vlm_clip['sa']:.1f}",
        "PilotFrankaTwenty": f"{D['pilot']['success']['20000']['franka']:.1f}",
        "PilotFrankaThirty": f"{D['pilot']['success']['30000']['franka']:.1f}",
        "PilotAlohaTwenty": f"{D['pilot']['success']['20000']['aloha']:.1f}",
        "PilotAlohaThirty": f"{D['pilot']['success']['30000']['aloha']:.1f}",
    }
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (GEN / "numbers.tex").write_text("% generated by paper/figures.py; do not edit\n" + "\n".join(lines) + "\n")

    # Main results table: per seed, then mean (sd).
    rows = []
    for k in SEEDS:
        sf, sa, u = run("sf", k)["success"]["franka"], run("sa", k)["success"]["aloha"], run("usep", k)["success"]
        rows.append(
            tex_row(
                k,
                f"{sf:.1f}",
                f"{u['franka']:.1f}",
                mnum(f"{u['franka'] - sf:+.1f}"),
                f"{sa:.1f}",
                f"{u['aloha']:.1f}",
                mnum(f"{u['aloha'] - sa:+.1f}"),
            )
        )

    def ms(xs: list[float], signed: bool = False) -> str:
        mean_str = mnum(f"{np.mean(xs):+.1f}") if signed else f"{np.mean(xs):.1f}"
        return f"{mean_str} ({np.std(xs, ddof=1):.1f})"

    sf = [run("sf", k)["success"]["franka"] for k in SEEDS]
    sa = [run("sa", k)["success"]["aloha"] for k in SEEDS]
    uf = [run("usep", k)["success"]["franka"] for k in SEEDS]
    ua = [run("usep", k)["success"]["aloha"] for k in SEEDS]
    rows.append("\\midrule")
    rows.append(
        tex_row(
            "mean (sd)",
            ms(sf),
            ms(uf),
            ms(h["franka"]["per_seed"], signed=True),
            ms(sa),
            ms(ua),
            ms(h["aloha"]["per_seed"], signed=True),
        )
    )
    (GEN / "table_main.tex").write_text("% generated by paper/figures.py\n" + "\n".join(rows) + "\n")

    # H4 table, per seed.
    rows = []
    for k in SEEDS:
        s = str(k)
        rows.append(
            tex_row(
                k,
                f"{M['gradient_norm_share'][s]['aloha']:.2f}",
                mnum(f"{n4['per_seed'][s]:+.3f}"),
                mnum(f"{l4['per_seed'][s]:+.3f}"),
            )
        )
    rows.append("\\midrule")
    n4_mean, l4_mean = n4["test"]["mean"], l4["test"]["mean"]
    rows.append(f"mean & {share['aloha']:.2f} & {mnum(f'{n4_mean:+.3f}')} & {mnum(f'{l4_mean:+.3f}')} \\\\")
    (GEN / "table_h4.tex").write_text("% generated by paper/figures.py\n" + "\n".join(rows) + "\n")

    # Per-task table (appendix).
    rows = []
    for e in ("franka", "aloha"):
        for t, d, u, s in task_diffs(e):
            rows.append(f"{short(t, truncate=False)} & {s} & {u} & {mnum(f'{d:+.1f}')} \\\\")
        rows.append("\\midrule")
    (GEN / "table_tasks.tex").write_text("% generated by paper/figures.py\n" + "\n".join(rows[:-1]) + "\n")

    # Exploratory 30k block (not pre-specified), if exported.
    B = D.get("budget30k")
    if B:
        bs = list(B["plan"]["seeds"])
        bh, bn = B["h1"]["effect"], B["h4"]["network"]["test"]
        bshare = np.mean([B["gradient_norm_share"][str(k)]["aloha"] for k in bs])
        bsf = [run("sf", k, B)["success"]["franka"] for k in bs]
        bsa = [run("sa", k, B)["success"]["aloha"] for k in bs]
        buf = [run("usep", k, B)["success"]["franka"] for k in bs]
        bua = [run("usep", k, B)["success"]["aloha"] for k in bs]
        ba_diff = np.array(bh["aloha"]["per_seed"], dtype=np.float64)
        ba_lb95 = float(
            ba_diff.mean() - stats.t.ppf(0.95, len(ba_diff) - 1) * ba_diff.std(ddof=1) / np.sqrt(len(ba_diff))
        )
        # Same seeds at 20k, for a like-for-like comparison.
        tf = [run("usep", k)["success"]["franka"] - run("sf", k)["success"]["franka"] for k in bs]
        ta = [run("usep", k)["success"]["aloha"] - run("sa", k)["success"]["aloha"] for k in bs]
        bm = {
            "BNSeeds": len(bs),
            "BFrankaMean": mnum(f"{bh['franka']['mean']:+.1f}"),
            "BFrankaLow": mnum(f"{bh['franka']['low']:+.1f}"),
            "BFrankaHigh": mnum(f"{bh['franka']['high']:+.1f}"),
            "BFrankaLB": mnum(f"{bh['franka']['lower_bound']:+.1f}"),
            "BAlohaMean": mnum(f"{bh['aloha']['mean']:+.1f}"),
            "BAlohaLow": mnum(f"{bh['aloha']['low']:+.1f}"),
            "BAlohaHigh": mnum(f"{bh['aloha']['high']:+.1f}"),
            "BAlohaLB": mnum(f"{bh['aloha']['lower_bound']:+.1f}"),
            "BAlohaLBNinetyFive": mnum(f"{ba_lb95:+.1f}"),
            "BFrankaSpec": f"{np.mean(bsf):.1f}",
            "BAlohaSpec": f"{np.mean(bsa):.1f}",
            "BFrankaShared": f"{np.mean(buf):.1f}",
            "BAlohaShared": f"{np.mean(bua):.1f}",
            "BRhoMean": mnum(f"{bn['mean']:+.3f}"),
            "BRhoLow": mnum(f"{bn['low']:+.3f}"),
            "BRhoHigh": mnum(f"{bn['high']:+.3f}"),
            "BShareAloha": f"{bshare:.2f}",
            "TFrankaMean": mnum(f"{np.mean(tf):+.1f}"),
            "TAlohaMean": mnum(f"{np.mean(ta):+.1f}"),
            "TFrankaSpec": f"{np.mean([run('sf', k)['success']['franka'] for k in bs]):.1f}",
            "TAlohaSpec": f"{np.mean([run('sa', k)['success']['aloha'] for k in bs]):.1f}",
        }
        with open(GEN / "numbers.tex", "a") as f:
            f.write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in bm.items()) + "\n")
        rows = []
        for i, k in enumerate(bs):
            rows.append(
                tex_row(
                    k,
                    f"{bsf[i]:.1f}",
                    f"{buf[i]:.1f}",
                    mnum(f"{buf[i] - bsf[i]:+.1f}"),
                    f"{bsa[i]:.1f}",
                    f"{bua[i]:.1f}",
                    mnum(f"{bua[i] - bsa[i]:+.1f}"),
                )
            )
        rows.append("\\midrule")
        rows.append(
            tex_row(
                "mean (sd)",
                ms(bsf),
                ms(buf),
                ms(bh["franka"]["per_seed"], signed=True),
                ms(bsa),
                ms(bua),
                ms(bh["aloha"]["per_seed"], signed=True),
            )
        )
        (GEN / "table_budget.tex").write_text("% generated by paper/figures.py\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    fig_h1()
    fig_h4()
    fig_pilot()
    fig_tasks()
    gen()
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))
