"""Slide-ready figures for Demo 2. One visual style for every figure in the talk."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sensing as s

OUT = Path(__file__).parent / "figures"

# Validated categorical palette (slot 1 blue, slot 2 orange) + recessive inks.
BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 13, "axes.titlesize": 16, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
})


def _save(fig, name: str) -> Path:
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return path


def _fringe(ax, t, p, model, color, label):
    ax.plot(t * 1e3, model, color=color, linewidth=2, alpha=0.9)
    ax.plot(t * 1e3, p, "o", color=color, markersize=6, markeredgecolor=SURFACE,
            markeredgewidth=1.2, label=label)
    ax.annotate(label, xy=(t[-1] * 1e3, model[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", color=INK_2, fontsize=12)


def fig_circuits():
    paths = []
    for n, name in ((1, "fig1a_ramsey_circuit.png"), (3, "fig1b_ghz_circuit.png")):
        qc = s.sensing_circuit(n, db_nt=100, t_s=1e-3, t2_s=None)
        fig = qc.draw("mpl", style={"backgroundcolor": SURFACE})
        paths.append(_save(fig, name))
        plt.close(fig)
    return paths


def fig_two_fields(t2_s=2e-3, shots=2000, seed=11):
    t = np.linspace(0, 4e-3, 61)
    fig, ax = plt.subplots(figsize=(10, 5))
    for db, color in ((50, BLUE), (150, ORANGE)):
        p = s.run_sweep(1, db, t, t2_s, shots, seed)
        _fringe(ax, t, p, s.fringe_model(t, db, np.exp(-t / t2_s), 1), color, f"{db} nT")
    ax.set_title("A stronger field makes the fringes oscillate faster")
    ax.set_xlabel("Free-evolution time t (ms)")
    ax.set_ylabel("P(measure 0)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper right", ncol=2)
    fig.text(0.01, -0.04, f"1 qubit, Qiskit Aer, {shots} shots per point, dephasing T2 = "
             f"{t2_s * 1e3:.0f} ms. The fading envelope is decoherence.", color=INK_2, fontsize=11)
    path = _save(fig, "fig2_ramsey_two_fields.png")
    plt.close(fig)
    return path


def fig_single_vs_ghz(db=100, t2_s=2e-3, shots=2000, seed=12):
    t = np.linspace(0, 3e-3, 91)
    fig, ax = plt.subplots(figsize=(10, 5))
    for n, color, label in ((1, BLUE, "1 qubit"), (3, ORANGE, "GHZ, 3 qubits")):
        p = s.run_sweep(n, db, t, t2_s, shots, seed)
        _fringe(ax, t, p, s.fringe_model(t, db, np.exp(-n * t / t2_s), n), color, label)
    ax.set_title("Entangled qubits pick up the phase 3x faster, and lose it 3x faster")
    ax.set_xlabel("Free-evolution time t (ms)")
    ax.set_ylabel("P(measure 0)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper right", ncol=2)
    fig.text(0.01, -0.04, f"Field offset {db} nT, dephasing T2 = {t2_s * 1e3:.0f} ms per qubit, "
             f"{shots} shots per point.", color=INK_2, fontsize=11)
    path = _save(fig, "fig3_single_vs_ghz.png")
    plt.close(fig)
    return path


def precision_table(t2_values_ms=(0.25, 0.5, 1, 2, 4, 8, None), db=100,
                    shots_per_point=200, repeats=60):
    t = np.linspace(0.05e-3, 1e-3, 12)
    rows = []
    for t2_ms in t2_values_ms:
        est = s.precision_study(db, t, None if t2_ms is None else t2_ms * 1e-3,
                                shots_per_point, repeats)
        rows.append({"t2_ms": t2_ms,
                     **{k: float(np.nanstd(v)) for k, v in est.items()},
                     **{f"failed {k}": int(np.isnan(v).sum()) for k, v in est.items()}})
    return rows


def fig_precision(rows):
    finite = [r for r in rows if r["t2_ms"] is not None]
    ideal = next((r for r in rows if r["t2_ms"] is None), None)
    x = [r["t2_ms"] for r in finite]
    fig, ax = plt.subplots(figsize=(10, 5))
    for key, color, label in (("1 qubit, 3x shots", BLUE, "1 qubit, 3x shots"),
                              ("GHZ-3, 1x shots", ORANGE, "GHZ, 3 qubits, 1x shots")):
        y = [r[key] for r in finite]
        ax.plot(x, y, "-o", color=color, markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label=label)
        ax.annotate(label, xy=(x[-1], y[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", color=INK_2, fontsize=12)
        if ideal:
            ax.axhline(ideal[key], color=color, linewidth=1, linestyle=":", alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in x])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_title("Entanglement helps only while coherence lasts")
    ax.set_xlabel("Coherence time T2 (ms, log scale)")
    ax.set_ylabel("Error of the field estimate (nT, log)")
    ax.legend(loc="upper right")
    fig.text(0.01, -0.04, "Same resources: 3x shots for 1 qubit vs. 1x shots for 3 entangled "
             "qubits. Dotted lines: no decoherence. Lower is better.", color=INK_2, fontsize=11)
    path = _save(fig, "fig4_precision_vs_t2.png")
    plt.close(fig)
    return path
