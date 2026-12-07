"""Figures + animations for the tethered X500 on a copper/Kevlar cable, damped vs undamped."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from matplotlib import animation
from plot_figures import C, draw_reel, to_plot, set_equal, style3d

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_tether")
FIG = os.path.join(HERE, "figures_tether")
os.makedirs(FIG, exist_ok=True)

TENS = LinearSegmentedColormap.from_list("tens", ["#e8e8e8", "#f6b9a8", "#f08a5a", "#d2442a", "#8a1a0e"])
MODE_COL = {"undamped": C["blue"], "damped": C["orange"]}
TITLES = {"case1": "Case 1 - fixed 10 m tether",
          "case2": "Case 2 - free reel, deployment under gravity",
          "case3": "Case 3 - retrieval, u = 13.5 N m"}
EPS_CU, EPS_BRK, EA = 0.0015, 0.025, 1e5

# ---------------- X500 drawing (body frame FRD, origin = tether attachment, CoM at [0,0,-0.05])
COM = np.array([0.0, 0.0, -0.05])
ARM = 0.174 * np.sqrt(2)           # 0.246 m from centre to motor
RP = 0.127                         # 10 in propeller disc radius


def _disc(c, r, n=18):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return c + np.stack([r * np.cos(th), r * np.sin(th), np.zeros(n)], 1)


def drone_parts():
    tris, lines = [], []
    hb, hz = 0.07, 0.03                               # centre plate box
    b = np.array([[x, y, z] for z in (-hz, hz) for y in (-hb, hb) for x in (-hb, hb)]) + COM
    for f in [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]:
        tris.append(("body", b[list(f)]))
    motors = []
    for sx, sy in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
        m = COM + np.array([0.174 * sx, 0.174 * sy, 0.0])
        lines.append(("arm", np.array([COM, m])))
        lines.append(("arm", np.array([m, m + [0, 0, -0.06]])))
        tris.append(("prop", _disc(m + [0, 0, -0.06], RP)))
        motors.append(m)
    for sy in (-1, 1):                                  # landing gear (two skids, toward +z = down)
        lines.append(("gear", np.array([COM + [0.05, sy * 0.06, hz], COM + [0.05, sy * 0.12, 0.20],
                                        COM + [-0.05, sy * 0.12, 0.20], COM + [-0.05, sy * 0.06, hz]])))
    lines.append(("front", np.array([COM + [hb, 0, -hz], COM + [0.16, 0, -hz]])))
    return tris, lines


DRONE_TRIS, DRONE_LINES = drone_parts()
DRONE_COL = dict(body="#2b3440", prop="#8fb4dc", arm="#2b3440", gear="#6b7280", front=C["orange"])


def draw_drone(ax, qN, R, scale=1.0, alpha=1.0):
    polys, cols = [], []
    for kind, pts in DRONE_TRIS:
        polys.append(to_plot(qN + scale * pts @ R.T))
        cols.append(matplotlib.colors.to_rgba(DRONE_COL[kind], 0.55 * alpha if kind == "prop" else alpha))
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors="none"))
    for kind, pts in DRONE_LINES:
        ax.plot(*to_plot(qN + scale * pts @ R.T).T, color=DRONE_COL[kind], lw=1.6 if kind == "arm" else 1.1,
                alpha=alpha)


# ---------------- helpers
def load(case, mode):
    fn = os.path.join(RES, f"{case}_{mode}.npz")
    return dict(np.load(fn, allow_pickle=True)) if os.path.exists(fn) else None


def Wsum(D):
    return D["W_reel"] + D["W_kv"] + D["W_cdrag"] + D["W_bdrag"]


def segs(r):
    P = to_plot(r)
    return np.stack([P[:-1], P[1:]], 1)


def tnorm(Ds):
    hi = max(np.percentile(D["tension"], 99.5) for D in Ds)
    return PowerNorm(0.5, 0, max(hi, 1.0))


def snapshots(ax, D, times, norm, scale):
    idx = [np.argmin(np.abs(D["t"] - x)) for x in times]
    for i in idx:
        lc = Line3DCollection(segs(D["curve"][i]), cmap=TENS, norm=norm, linewidths=1.5)
        v = D["tension"][i]; lc.set_array(0.5 * (v[:-1] + v[1:])); ax.add_collection3d(lc)
        draw_drone(ax, D["q"][i][-1], D["R"][i], scale)
    draw_reel(ax); set_equal(ax, D["curve"][idx]); style3d(ax)
    return lc


def drone_scale(D):
    span = np.ptp(to_plot(D["curve"].reshape(-1, 3)), 0).max()
    return float(np.clip(span / 12.0, 1.0, 3.0))   # enlarged for visibility on long tethers


# ---------------- per-case figure: damped vs undamped
def case_figure(case):
    Ds = {m: load(case, m) for m in ["undamped", "damped"]}
    Ds = {m: D for m, D in Ds.items() if D is not None}
    if not Ds:
        return
    norm = tnorm(Ds.values())
    fig = plt.figure(figsize=(16, 15))
    gs = fig.add_gridspec(5, 2, hspace=0.62, wspace=0.18, top=0.93, height_ratios=[1.6, 1, 1, 1, 1])
    D0 = next(iter(Ds.values()))
    fig.suptitle(f"{TITLES[case]}: X500 ({D0['M']:.2f} kg) on copper/Kevlar tether, EA = 1e5 N, EI = 0.03 N m^2, "
                 f"N = {int(D0['N'])} cubic elements, h = {D0['h']*1e3:g} ms",
                 x=0.03, y=0.985, ha="left", fontsize=13, fontweight="bold")
    for j, m in enumerate(["undamped", "damped"]):
        if m not in Ds:
            continue
        D = Ds[m]; t = D["t"]
        times = np.linspace(0, t[-1], 9)
        ax = fig.add_subplot(gs[0, j], projection="3d"); ax.view_init(16, -62)
        lc = snapshots(ax, D, times, norm, drone_scale(D))
        lab = "no damping, no drag" if m == "undamped" else f"axial damping zeta1 = 2% (Ca = {D['Ca']:.0f} N s) + air drag"
        ax.set_title(f"({'ab'[j]}) {lab}\nsnapshots every {times[1]:.2f} s; colour = tension; drone x{drone_scale(D):.1f}",
                     pad=0, fontsize=10)
        if j == 1:
            cb = fig.colorbar(lc, ax=ax, shrink=0.6, pad=0.06); cb.set_label("tension EA*max(eps,0) [N]")
        ax = fig.add_subplot(gs[1, j])
        Z = D["tension"].T
        im = ax.imshow(Z, aspect="auto", origin="lower", cmap=TENS, norm=norm,
                       extent=[t[0], t[-1], 0, 1], interpolation="nearest")
        ax.set_ylabel("along cable\n(0 reel, 1 drone)"); ax.grid(False)
        ax.set_title(f"({'cd'[j]}) tension in space-time (white = slack)", pad=6)
        slack = (D["eps"] <= 0).mean(1)
        ax2 = ax.twinx(); ax2.plot(t, slack, color=C["ink"], lw=0.9, alpha=0.8)
        ax2.set_ylim(0, 1.0); ax2.set_ylabel("slack fraction", fontsize=8); ax2.grid(False)
        ax2.spines["right"].set_visible(True)

    ax = fig.add_subplot(gs[2, :])
    for m, D in Ds.items():
        ax.semilogy(D["t"], np.maximum(D["peakT"], 1e-2), color=MODE_COL[m], lw=1.2, label=f"{m}: peak per 10 ms")
    W = D0["M"] * 9.81
    ax.axhline(W, color=C["ink2"], ls=":", lw=1); ax.text(0.01, W * 1.15, "drone weight", color=C["ink2"], fontsize=8,
                                                        transform=ax.get_yaxis_transform())
    ax.axhline(EA * EPS_CU, color=C["yellow"], ls="--", lw=1)
    ax.text(0.01, EA * EPS_CU * 1.15, "copper yield (eps = 0.15%)", color="#9a6a00", fontsize=8,
            transform=ax.get_yaxis_transform())
    ax.set_ylabel("max cable force [N]"); ax.set_xlim(0, D0["t"][-1])
    ax.set_title("(e) peak cable force (snap loads), incl. damper force in the damped run", pad=6)
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower right")

    ax = fig.add_subplot(gs[3, 0])
    for m, D in Ds.items():
        ax.plot(D["t"], D["E"] - D["E"][0], color=MODE_COL[m], lw=1.4, label=f"{m}: E - E0")
        ax.plot(D["t"], Wsum(D), color=MODE_COL[m], lw=1.0, ls="--", label=f"{m}: work of non-cons. forces")
    ax.set_ylabel("[J]"); ax.set_xlim(0, D0["t"][-1]); ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("(f) energy budget: E - E0 = W_reel + W_damper + W_drag", pad=6)
    ax = fig.add_subplot(gs[3, 1])
    if "damped" in Ds:
        D = Ds["damped"]
        for k, lab, col in [("W_kv", "axial damper", C["orange"]), ("W_cdrag", "cable air drag", C["aqua"]),
                            ("W_bdrag", "drone air drag", "#6a4ce2"), ("W_reel", "reel (Carnot + control)", C["ink2"])]:
            ax.plot(D["t"], -D[k], color=col, lw=1.4, label=lab)
        ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_ylabel("energy removed [J]"); ax.set_xlim(0, D0["t"][-1])
    ax.set_title("(g) damped run: where the energy goes (-W per mechanism)", pad=6)

    ax = fig.add_subplot(gs[4, 0])
    for m, D in Ds.items():
        ax.semilogy(D["t"], np.abs(D["E"] - D["E"][0] - Wsum(D)) + 1e-12, color=MODE_COL[m], lw=1, label=m)
    ax.set_ylabel("|E - E0 - W| [J]"); ax.set_xlabel("t [s]"); ax.set_xlim(0, D0["t"][-1])
    ax.legend(frameon=False, fontsize=8); ax.set_title("(h) energy-budget closure (integrator error)", pad=6)
    ax = fig.add_subplot(gs[4, 1])
    for m, D in Ds.items():
        ax.plot(D["t"], D["unstr_len"], color=MODE_COL[m], lw=1.4, label=f"{m}: deployed L - s_p")
    ax.set_ylabel("[m]"); ax.set_xlabel("t [s]"); ax.set_xlim(0, D0["t"][-1]); ax.legend(frameon=False, fontsize=8)
    ax.set_title("(i) deployed (unstretched) cable length", pad=6)
    fn = os.path.join(FIG, f"{case}_compare.png"); fig.savefig(fn, dpi=110); plt.close(fig); print(fn)


def summary_figure():
    rows = []
    for c in ["case1", "case2", "case3"]:
        for m in ["undamped", "damped"]:
            D = load(c, m)
            if D is not None:
                rows.append((c, m, D))
    if not rows:
        return
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    lab = [f"{c}\n{m}" for c, m, _ in rows]; x = np.arange(len(rows))
    col = [MODE_COL[m] for _, m, _ in rows]
    axs[0].bar(x, [D["peakT"].max() for *_, D in rows], color=col)
    axs[0].axhline(EA * EPS_CU, color=C["yellow"], ls="--", lw=1); axs[0].set_title("peak cable force [N]")
    axs[1].bar(x, [100 * D["peak_eps"].max() for *_, D in rows], color=col)
    axs[1].axhline(100 * EPS_CU, color=C["yellow"], ls="--", lw=1, label="copper yield 0.15%")
    axs[1].set_title("peak axial strain [%] (Kevlar breaks at 2.5%)"); axs[1].legend(frameon=False, fontsize=8)
    axs[2].bar(x, [100 * (D["eps"] <= 0).mean() for *_, D in rows], color=col)
    axs[2].set_title("time-averaged slack fraction of cable [%]")
    for a in axs:
        a.set_xticks(x); a.set_xticklabels(lab, fontsize=8)
    fig.tight_layout(); fn = os.path.join(FIG, "summary.png"); fig.savefig(fn, dpi=110); plt.close(fig); print(fn)


def validation_figure():
    fn = os.path.join(RES, "validation.json")
    if not os.path.exists(fn):
        return
    V = json.load(open(fn))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for m in ["undamped", "damped"]:
        p = os.path.join(RES, f"valid_snap_{m}.npz")
        if os.path.exists(p):
            D = np.load(p)
            axs[0].plot(D["t"], D["peakT"], color=MODE_COL[m], lw=1.2, label=f"{m}: peak {V['snap'][m]['peakT']:.0f} N")
    axs[0].axhline(V["snap"]["undamped"]["formula"], color=C["ink"], ls="--", lw=1,
                   label=f"drop formula W + sqrt(W^2 + 2Wkh) = {V['snap']['undamped']['formula']:.0f} N")
    axs[0].set_title("snap test: 10 m tether, 1 m slack drop"); axs[0].set_xlabel("t [s]"); axs[0].set_ylabel("[N]")
    axs[0].legend(frameon=False, fontsize=8)
    p = os.path.join(RES, "valid_damping.npz")
    if os.path.exists(p):
        D = np.load(p); z = D["q"][:, -1, 2]
        axs[1].plot(D["t"], 1e3 * (z - z[len(z) // 2:].mean()), color=C["orange"], lw=1.2)
        d = V["damping"]
        axs[1].set_title(f"damping test: omega {d['omega_measured']:.1f} rad/s (design {d['omega1_design']:.1f}), "
                         f"zeta {100*d['zeta_measured']:.2f}% (design {100*d['zeta_design']:.0f}%)", fontsize=10)
        axs[1].set_xlabel("t [s]"); axs[1].set_ylabel("drone vertical offset [mm]")
    fig.tight_layout(); fn = os.path.join(FIG, "validation.png"); fig.savefig(fn, dpi=110); plt.close(fig); print(fn)


def animate(case, fps=25, stride=4):
    Ds = [(m, load(case, m)) for m in ["undamped", "damped"]]
    Ds = [(m, D) for m, D in Ds if D is not None]
    norm = tnorm([D for _, D in Ds])
    n = min(len(D["t"]) for _, D in Ds)
    fig = plt.figure(figsize=(12, 6))
    axs = [fig.add_subplot(1, len(Ds), j + 1, projection="3d") for j in range(len(Ds))]
    allp = np.concatenate([D["curve"][:n] for _, D in Ds], 1)

    def frame(k):
        i = k * stride
        for ax, (m, D) in zip(axs, Ds):
            ax.cla()
            lc = Line3DCollection(segs(D["curve"][i]), cmap=TENS, norm=norm, linewidths=2.2)
            v = D["tension"][i]; lc.set_array(0.5 * (v[:-1] + v[1:])); ax.add_collection3d(lc)
            draw_drone(ax, D["q"][i][-1], D["R"][i], drone_scale(D)); draw_reel(ax)
            set_equal(ax, allp[::5]); style3d(ax); ax.view_init(16, -62)
            ax.set_title(f"{m}   t = {D['t'][i]:.2f} s   max T = {v.max():.0f} N", fontsize=10)
        fig.suptitle(TITLES[case], x=0.03, ha="left", fontweight="bold")
    anim = animation.FuncAnimation(fig, frame, frames=n // stride)
    fn = os.path.join(FIG, f"{case}_compare.mp4")
    anim.save(fn, writer=animation.FFMpegWriter(fps=fps, bitrate=2400), dpi=90); plt.close(fig); print(fn)


if __name__ == "__main__":
    which = sys.argv[1:] or ["case1", "case2", "case3", "summary", "validation", "anim"]
    for w in which:
        if w.startswith("case"):
            case_figure(w)
        elif w == "summary":
            summary_figure()
        elif w == "validation":
            validation_figure()
        elif w == "anim":
            for c in ["case1", "case2", "case3"]:
                animate(c)
