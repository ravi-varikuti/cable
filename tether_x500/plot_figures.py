"""Paper-style figures (cf. Figs. 2-4, Table 1) and MP4 animations for all cases."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from matplotlib import animation

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

# palette (validated reference palette; diverging blue<->red with neutral grey midpoint)
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600",
         ink="#191919", ink2="#666666", grid="#e6e6e6")
STRAIN_CMAP = LinearSegmentedColormap.from_list(
    "strain", ["#0f4a96", "#519ced", "#a8a8a8", "#f08a8b", "#b3191a"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": C["ink"], "xtick.color": C["ink2"], "ytick.color": C["ink2"],
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
})

TITLES = {"case1_fixed": "Case 1 - fixed-length string pendulum (L - s_p = 10 m)",
          "case2_deploy": "Case 2 - deployment due to gravity (u = 0)",
          "case3_retrieve": "Case 3 - retrieval with constant control moment u = 2.09 N m"}

A_, B_, H_ = 0.5, 0.4, 0.8
RHO_C = np.array([0.3, 0.2, 0.4])


def body_mesh(nphi=28):
    phi = np.linspace(0, 2 * np.pi, nphi + 1)
    ring = np.stack([A_ * np.cos(phi), B_ * np.sin(phi)], 1)
    top = np.c_[ring, np.full(len(phi), -H_ / 2)] + RHO_C
    bot = np.c_[ring, np.full(len(phi), H_ / 2)] + RHO_C
    sides = [np.array([top[i], top[i + 1], bot[i + 1], bot[i]]) for i in range(nphi)]
    return sides, top, bot


SIDES, TOP, BOT = body_mesh()
LIGHT = np.array([0.4, -0.5, -0.75]); LIGHT /= np.linalg.norm(LIGHT)


def to_plot(x):
    """world (e3 down) -> plotting coords (z up)"""
    x = np.asarray(x)
    return np.stack([x[..., 0], x[..., 1], -x[..., 2]], -1)


def draw_body(ax, qN, R, alpha=1.0):
    polys, cols = [], []
    for face in SIDES + [TOP[:-1], BOT[:-1]]:
        w = qN + face @ R.T
        n = np.cross(w[1] - w[0], w[2] - w[0])
        nn = np.linalg.norm(n)
        shade = 0.55 + 0.45 * abs(n @ LIGHT) / nn if nn > 0 else 0.7
        polys.append(to_plot(w))
        cols.append((0.20 * shade, 0.24 * shade, 0.30 * shade + 0.1, alpha))
    pc = Poly3DCollection(polys, facecolors=cols, edgecolors="none")
    ax.add_collection3d(pc)
    return pc


def draw_reel(ax):
    th = np.linspace(0, 2 * np.pi, 60)
    rd = np.array([-0.5, 0, -0.5])
    ring = np.stack([rd[0] + 0.5 * np.cos(th), np.zeros_like(th), rd[2] + 0.5 * np.sin(th)], 1)
    ax.plot(*to_plot(ring).T, color=C["ink2"], lw=1.2)
    ax.plot(*to_plot(np.array([[0, 0, -0.5], [0, 0, 0]])).T, color=C["ink2"], lw=1.2)


def strain_segments(q):
    P = to_plot(q)
    return np.stack([P[:-1], P[1:]], 1)


def set_equal(ax, pts, pad=0.6):
    P = to_plot(pts.reshape(-1, 3))
    lo, hi = P.min(0) - pad, P.max(0) + pad
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))


def style3d(ax):
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((0.97, 0.97, 0.97, 1)); a.pane.set_edgecolor("#dddddd")
        a._axinfo["grid"]["color"] = (0.88, 0.88, 0.88, 1)
    ax.set_xlabel("e1 [m]"); ax.set_ylabel("e2 [m]"); ax.set_zlabel("-e3 (up) [m]")
    ax.tick_params(labelsize=8)


def snapshots(ax, D, dt_snap, tmax, norm):
    t = D["t"]
    idx = [np.argmin(np.abs(t - x)) for x in np.arange(0, tmax + 1e-9, dt_snap)]
    for i in idx:
        lc = Line3DCollection(strain_segments(D["q"][i]), cmap=STRAIN_CMAP, norm=norm, linewidths=1.4)
        lc.set_array(D["strain"][i]); ax.add_collection3d(lc)
        draw_body(ax, D["q"][i][-1], D["R"][i])
    draw_reel(ax)
    set_equal(ax, D["q"][idx])
    style3d(ax)
    return lc


def case_figure(name, D, RK=None):
    snap = {"case1_fixed": (0.2, 5.0), "case2_deploy": (0.4, 8.0), "case3_retrieve": (0.5, 10.0)}[name]
    vmax = np.percentile(np.abs(D["strain"]), 99.5)
    norm = TwoSlopeNorm(0.0, -vmax, vmax)
    fig = plt.figure(figsize=(14, 10.5))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.05, 1], hspace=0.6, wspace=0.18, top=0.93)
    fig.suptitle(TITLES[name], x=0.06, y=0.985, ha="left", fontsize=14, fontweight="bold")
    t = D["t"]

    ax = fig.add_subplot(gs[0:2, 0], projection="3d")
    ax.view_init(elev=18, azim=-60)
    lc = snapshots(ax, D, *snap, norm)
    ax.set_title(f"(a) snapshots every {snap[0]} s, t in [0, {snap[1]:g}] s", pad=0)
    cb = fig.colorbar(lc, ax=ax, shrink=0.6, pad=0.04, orientation="horizontal", aspect=35)
    cb.set_label("element strain  (blue = compression, red = tension)")

    ax = fig.add_subplot(gs[0:2, 1])
    for k, lab, col, ls in [("T", "T  kinetic", C["blue"], "-"), ("Trot", "T_rot  body rotation", C["yellow"], "-"),
                            ("Vg", "V_gravity", C["orange"], "-"), ("Ve", "V_elastic", C["aqua"], "-"),
                            ("E", "E  total", C["ink"], "-")]:
        ax.plot(t, D[k], color=col, ls=ls, lw=2.2 if k == "E" else 1.5, label=lab)
    ax.set_xlabel("t [s]"); ax.set_ylabel("energy [J]"); ax.set_title("(b) energy exchange", pad=26)
    ax.legend(frameon=False, ncol=5, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0),
              handlelength=1.5, columnspacing=1.2)
    ax.set_xlim(0, t[-1])

    ax = fig.add_subplot(gs[2, 0])
    ax.plot(t, D["len"], color=C["blue"], label="stretched (LGVI)")
    if name != "case1_fixed":
        ax.plot(t, D["unstr_len"], color=C["ink2"], ls="--", lw=1.2, label="unstretched L - s_p")
    if RK is not None:
        ax.plot(RK["t"], RK["len"], color=C["orange"], ls="--", lw=1.2, label="stretched (RK2)")
    ax.set_ylabel("length [m]"); ax.set_title("(c) deployed string length"); ax.legend(frameon=False, fontsize=9)
    ax.set_xlim(0, t[-1])
    ax = fig.add_subplot(gs[3, 0])
    ax.plot(t, D["Om"][:, 1], color=C["blue"], lw=1.2, label="LGVI")
    if RK is not None:
        ax.plot(RK["t"], RK["Om"][:, 1], color=C["orange"], lw=1.0, ls="--", label="RK2")
        ax.legend(frameon=False, fontsize=9)
    ax.set_xlabel("t [s]"); ax.set_ylabel("Omega_2 [rad/s]"); ax.set_title("     body angular velocity, 2nd component")
    ax.set_xlim(0, t[-1])

    ax1 = fig.add_subplot(gs[2, 1]); ax2 = fig.add_subplot(gs[3, 1])
    if name == "case1_fixed":
        ax1.plot(t, D["E"] - D["E"][0], color=C["blue"], lw=1.0, label="LGVI")
        ax1.plot(RK["t"], RK["E"] - RK["E"][0], color=C["orange"], ls="--", label="RK2")
        ax1.set_ylabel("E - E0 [J]"); ax1.set_title("(d) conservation: total energy"); ax1.legend(frameon=False, fontsize=9)
        ax1.annotate(f"LGVI max |E - E0| = {np.abs(D['E'] - D['E'][0]).max():.1e} J", xy=(0.02, 0.55),
                     xycoords="axes fraction", fontsize=9, color=C["ink"])
        ax2.plot(t, D["pi3"] - D["pi3"][0], color=C["blue"], lw=1.0, label="LGVI")
        ax2.plot(RK["t"], RK["pi3"] - RK["pi3"][0], color=C["orange"], ls="--", label="RK2")
        ax2.set_ylabel("pi3 - pi3(0) [N m s]"); ax2.set_title("     angular momentum about gravity axis")
        ax2.legend(frameon=False, fontsize=9)
    else:
        lbl = "E - E0 - int(Q s') dt" if name == "case2_deploy" else "E - E0 - int((Q + u/d) s') dt"
        ax1.plot(t, D["E"] - D["E"][0] - D["W"], color=C["blue"], lw=1.0)
        ax1.set_ylabel("[J]"); ax1.set_title(f"(d) energy balance error: {lbl}")
        ax2.plot(t, D["orth"], color=C["blue"], lw=1.0)
        ax2.set_ylabel("||I - R^T R||"); ax2.set_title("     orthogonality error of R")
    for a in (ax1, ax2):
        a.set_xlim(0, t[-1]); a.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax2.set_xlabel("t [s]")
    out = os.path.join(FIG, f"{name}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


def table_figure(A, B):
    tab = json.load(open(os.path.join(RES, "table1.json")))
    paper = {"LGVI": [2.4029e-4, 5.6279e-10, 4.0743e-14], "RK": [2.7677e-3, 7.2184e-6, 2.7750e-6]}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    fig.suptitle("Table 1 reproduced - mean error in conserved quantities, case 1 (log scale)",
                 x=0.02, ha="left", fontweight="bold")
    names = ["mean |dE| [J]", "mean |d pi3| [N m s]", "mean ||I - R^T R||"]
    keys = ["dE", "dpi3", "orth"]
    for j, ax in enumerate(axs):
        vals = [tab["LGVI"][keys[j]], paper["LGVI"][j], tab["RK2"][keys[j]], paper["RK"][j]]
        labs = ["LGVI (this code)", "LGVI (paper)", "RK2 (this code)", "RK (paper)"]
        cols = [C["blue"], "#84b9f3", C["orange"], "#f8b08c"]
        y = np.arange(4)[::-1]
        ax.barh(y, vals, color=cols, height=0.6); ax.set_xscale("log")
        ax.set_yticks(y); ax.set_yticklabels(labs if j == 0 else [""] * 4)
        for yi, v in zip(y, vals):
            ax.text(v * 1.6, yi, f"{v:.2e}", va="center", fontsize=9, color=C["ink"])
        ax.set_xlim(min(vals) / 5, max(vals) * 200); ax.set_title(names[j]); ax.grid(axis="y", visible=False)
    fig.tight_layout()
    out = os.path.join(FIG, "table1_comparison.png")
    fig.savefig(out, dpi=150, facecolor="white"); plt.close(fig); print("wrote", out)


def animate(name, D, fps=25, stride=4):
    t = D["t"]; frames = range(0, len(t), stride)
    vmax = np.percentile(np.abs(D["strain"]), 99.5); norm = TwoSlopeNorm(0.0, -vmax, vmax)
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], hspace=0.45)
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    axE = fig.add_subplot(gs[0, 1]); axL = fig.add_subplot(gs[1, 1])
    fig.suptitle(TITLES[name], x=0.03, ha="left", fontweight="bold")
    for k, lab, col in [("T", "T", C["blue"]), ("Vg", "V_gravity", C["orange"]),
                        ("Ve", "V_elastic", C["aqua"]), ("E", "E", C["ink"])]:
        axE.plot(t, D[k], color=col, lw=1.3, label=lab)
    axE.legend(frameon=False, ncol=4, fontsize=8, loc="upper left"); axE.set_ylabel("energy [J]")
    axL.plot(t, D["len"], color=C["blue"], lw=1.3, label="stretched")
    axL.plot(t, D["unstr_len"], color=C["ink2"], ls="--", lw=1.0, label="unstretched")
    axL.legend(frameon=False, fontsize=8); axL.set_ylabel("length [m]"); axL.set_xlabel("t [s]")
    cur = [a.axvline(0, color=C["ink"], lw=0.8) for a in (axE, axL)]
    allq = D["q"]
    view = {"case1_fixed": 1.0, "case2_deploy": 1.0, "case3_retrieve": 1.0}

    def upd(i):
        ax.cla(); style3d(ax); ax.view_init(elev=16, azim=-60 + 0.03 * i)
        lc = Line3DCollection(strain_segments(allq[i]), cmap=STRAIN_CMAP, norm=norm, linewidths=2.2)
        lc.set_array(D["strain"][i]); ax.add_collection3d(lc)
        ax.scatter(*to_plot(allq[i]).T, s=4, color=C["ink"])
        draw_body(ax, allq[i][-1], D["R"][i]); draw_reel(ax)
        set_equal(ax, allq)
        ax.set_title(f"t = {t[i]:5.2f} s", loc="left")
        for c in cur: c.set_xdata([t[i], t[i]])
        return []

    anim = animation.FuncAnimation(fig, upd, frames=frames, blit=False)
    out = os.path.join(FIG, f"{name}.mp4")
    anim.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=2400), dpi=110)
    plt.close(fig); print("wrote", out)


if __name__ == "__main__":
    D1 = np.load(os.path.join(RES, "case1_fixed.npz")); RK = np.load(os.path.join(RES, "case1_rk2.npz"))
    data = {"case1_fixed": D1, "case2_deploy": np.load(os.path.join(RES, "case2_deploy.npz")),
            "case3_retrieve": np.load(os.path.join(RES, "case3_retrieve.npz"))}
    for n, D in data.items():
        case_figure(n, D, RK if n == "case1_fixed" else None)
    table_figure(D1, RK)
    if "--anim" in sys.argv:
        for n, D in data.items():
            animate(n, D)
