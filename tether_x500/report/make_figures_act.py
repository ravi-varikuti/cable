"""Figures and summary numbers for the actuated chapter of the report, made from the saved results.
usage: python3 make_figures_act.py <results_actuated dir> <output figures dir>
Nothing is re-simulated: every curve comes from the .npz files written by run_actuated.py."""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import PowerNorm
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paths_actuated import terrain, make_case_fns, LABELS, H_GUIDE  # noqa: E402

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5,
                     "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "lines.linewidth": 1.0,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "legend.frameon": False})
CU, CD, CF = "#1f6fd1", "#e8661f", "0.35"
COL = {"undamped": CU, "damped": CD}
LAB = {"undamped": "no damping", "damped": "damping + drag"}
CASES = ["straight", "serpentine", "circle", "figure8"]
MODES = ("undamped", "damped")
MG, YIELD, TMAX = 2.0643 * 9.81, 150.0, 8.54858
T_CRUISE = 4.0          # end of hold + speed ramp
W6 = 6.0


def load(name):
    return dict(np.load(os.path.join(RES, name), allow_pickle=True))


D = {(c, m): load(f"{c}_{m}.npz") for c in CASES for m in MODES}
for d in D.values():
    tn = d["tension"].copy(); P = tn.shape[1]
    nodes = np.arange(0, P, 6)
    src = np.where(nodes + 1 < P, nodes + 1, nodes - 1)
    tn[:, nodes] = tn[:, src]
    d["tension"] = tn


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


def Wtot(d):
    return d["W_kv"] + d["W_cdrag"] + d["W_bdrag"] + d["W_act"] + d["W_base"]


def attach_dist(d):
    return np.linalg.norm(d["q"][:, -1] - d["base"], axis=1)


def tilt(R):
    return np.degrees(np.arccos(np.clip(R[:, 2, 2], -1, 1)))


def clearance(d):
    c = d["curve"]                                     # (T, P, 3)
    ground = -np.asarray(terrain(c[..., 0], c[..., 1]))  # ground z (NED)
    return (ground - c[..., 2]).min(1)                 # height of the lowest cable point above ground


# ------------------------------------------------------------------ summary numbers
stats = {}
for (c, m), d in D.items():
    t = d["t"]; i = t >= T_CRUISE
    err = np.linalg.norm(d["com"] - d["ref"], axis=1)
    ff_err = np.linalg.norm(d["ff_x"] - d["ref"][:len(d["ff_x"])], axis=1)
    slack = (d["eps"] <= 0).mean(1)
    ib, idr = int(np.argmax(d["peak_base"])), int(np.argmax(d["peak_drone"]))
    cap = d["its"] >= 60
    ok = np.ones(len(t), bool)
    for tc in t[cap]:
        ok &= np.abs(t - tc) >= 0.05                   # 10 ms windows within 50 ms of a capped step
    d["ok"] = ok
    cl = clearance(d)
    stats[f"{c}_{m}"] = dict(
        status=str(d["status"]), t_end=float(t[-1]), wall_s=float(d["wall"]),
        peak_base=float(d["peak_base"].max()), t_peak_base=float(t[ib]),
        peak_base_axial=float(d["peak_base_axial"].max()),
        peak_drone=float(d["peak_drone"].max()), t_peak_drone=float(t[idr]),
        peakT=float(d["peakT"].max()), max_eps=float(d["peak_eps"].max()), min_eps=float(d["min_eps"].min()),
        p95_base=float(np.percentile(d["peak_base"][i], 95)), p95_drone=float(np.percentile(d["peak_drone"][i], 95)),
        mean_drone=float(d["N_drone"][i].mean()), mean_base=float(np.linalg.norm(d["f_base"][i], axis=1).mean()),
        n_yield_base=int((d["peak_base"][i] > YIELD).sum()), n_yield_drone=int((d["peak_drone"][i] > YIELD).sum()),
        slack_mean=float(slack[i].mean()),
        err_rms=float(np.sqrt((err[i] ** 2).mean())), err_max=float(err[i].max()),
        ff_err_rms=float(np.sqrt((ff_err[i[:len(ff_err)]] ** 2).mean())), ff_err_max=float(ff_err[i[:len(ff_err)]].max()),
        tilt_max=float(tilt(d["R"])[i].max()), ff_tilt_max=float(tilt(d["ff_R"])[i[:len(d["ff_R"])]].max()),
        sat_frac=float((d["sat"][i] > 0).mean()), full_frac=float((d["u"][i] >= 0.999).any(1).mean()),
        peak_base_ok=float(d["peak_base"][ok].max()), peak_drone_ok=float(d["peak_drone"][ok].max()),
        peak_base_axial_ok=float(d["peak_base_axial"][ok].max()), peakT_ok=float(d["peakT"][ok].max()),
        t_cap=[float(x) for x in t[cap]],
        hold_std_drone=float(d["N_drone"][t < 1].std()), hold_mean_drone=float(d["N_drone"][t < 1].mean()),
        below_frac=float((cl < 0).mean()),
        peak_drone_first=float(d["peak_drone"][(t >= T_CRUISE) & (t < 12)].max()),
        peak_drone_last=float(d["peak_drone"][t >= 12].max()), motor_max=float(d["T_mot"][i].max()),
        motor_min=float(d["T_mot"][i].min()),
        dist_max=float(attach_dist(d).max()),
        clear_min=float(cl.min()), t_clear_min=float(t[int(np.argmin(cl))]),
        W_act=float(d["W_act"][-1]), W_base=float(d["W_base"][-1]), W_kv=float(d["W_kv"][-1]),
        W_cdrag=float(d["W_cdrag"][-1]), W_bdrag=float(d["W_bdrag"][-1]),
        E0=float(d["E"][0]), dE=float(d["E"][-1] - d["E"][0]),
        budget_err=float(np.abs(d["E"] - d["E"][0] - Wtot(d)).max()),
        its_max=int(d["its"].max()), its_cap_frac=float((d["its"] >= 60).mean()),
        orth=float(d["orth"].max()), Ca=float(d["Ca"]))
with open(os.path.join(OUT, "stats_act.json"), "w") as f:
    json.dump(stats, f, indent=1)

# ------------------------------------------------------------------ controller block diagram
fig, ax = plt.subplots(figsize=(W6, 2.6))
ax.set_xlim(0, 112); ax.set_ylim(-11, 31); ax.axis("off")
BW = 13.0
boxes = [(0, "reference\n$x_r, v_r, a_r$"), (16, "position P\n100 Hz"), (32, "velocity PID\n100 Hz"),
         (48, "thrust vector,\nattitude setp."), (64, "attitude P\n250 Hz"), (80, "rate PID\n1 kHz"),
         (96, "allocation,\ndesaturation")]
for x, s_ in boxes:
    ax.add_patch(FancyBboxPatch((x, 15), BW, 10, boxstyle="round,pad=0.4", fc="#eef3fb", ec="0.3", lw=0.7))
    ax.text(x + BW / 2, 20, s_, ha="center", va="center", fontsize=6.3)
for (x, _), s_ in zip(boxes[:-1], ["$x_r, v_r, a_r$", "$v_{sp}$", "$a_{sp}$", "$R_{sp}, \\|\\tau_{sp}\\|$",
                                   r"$\Omega_{sp}$", r"$\tau_n$"]):
    ax.annotate("", (x + BW + 2.6, 20), (x + BW + 0.4, 20), arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.text(x + BW + 1.5, 27.2, s_, ha="center", fontsize=6.3)
ax.add_patch(FancyBboxPatch((96, 1), BW, 8, boxstyle="round,pad=0.4", fc="#fbefe6", ec="0.3", lw=0.7))
ax.text(96 + BW / 2, 5, "motors, lag\n12.5 / 25 ms", ha="center", va="center", fontsize=6.3)
ax.annotate("", (96 + BW / 2, 9.6), (96 + BW / 2, 14.4), arrowprops=dict(arrowstyle="->", lw=0.7))
ax.text(96 + BW / 2 + 1, 11.3, "$u_i$", fontsize=6.3)
ax.add_patch(FancyBboxPatch((56, 1), 26, 8, boxstyle="round,pad=0.4", fc="#f3f3f3", ec="0.3", lw=0.7))
ax.text(69, 5, "tethered X500\n(LGVI model)", ha="center", va="center", fontsize=6.3)
ax.annotate("", (82.6, 5), (95.4, 5), arrowprops=dict(arrowstyle="->", lw=0.7))
ax.text(88.5, 6.2, "$T_i$", fontsize=6.3)
# feedback: state to the five loops (dashed bus below the boxes)
ax.plot([55.4, 22.5], [5, 5], color="k", lw=0.6, ls="--")
ax.plot([22.5, 22.5], [5, 12], color="k", lw=0.6, ls="--")
ax.plot([22.5, 86.5], [12, 12], color="k", lw=0.6, ls="--")
for x in [16, 32, 48, 64, 80]:
    ax.annotate("", (x + BW / 2, 14.4), (x + BW / 2, 12), arrowprops=dict(arrowstyle="->", lw=0.6, ls="--"))
ax.text(1, -8.5, r"dashed: state $x_c, \dot x_c, R, \Omega$ fed back to every loop (ideal; no tether data)", fontsize=6.3)
ax.annotate("", (75, 0.4), (75, -5.5), arrowprops=dict(arrowstyle="->", lw=0.6))
ax.text(76, -3.5, "base motion $p_b(t), v_b(t)$\nprescribed", ha="left", va="center", fontsize=6.3)
save(fig, "fig_act_control")

# ------------------------------------------------------------------ paths (top view on terrain)
tt = np.linspace(0, 20, 2001)
fig, axd = plt.subplot_mosaic([["straight", "straight"], ["serpentine", "serpentine"], ["circle", "figure8"]],
                              figsize=(W6, 6.6), layout="constrained", height_ratios=[0.8, 1.0, 2.0])
axs = np.array(list(axd.values()))
for c in CASES:
    ax = axd[c]
    base, ref = make_case_fns(c)
    B = np.array([np.asarray(base(x)) for x in tt]); Rf = np.array([np.asarray(ref(x)) for x in tt])
    pad = 3
    xs = np.linspace(min(B[:, 0].min(), Rf[:, 0].min()) - pad, max(B[:, 0].max(), Rf[:, 0].max()) + pad, 300)
    ys = np.linspace(min(B[:, 1].min(), Rf[:, 1].min()) - pad, max(B[:, 1].max(), Rf[:, 1].max()) + pad, 200)
    X, Y = np.meshgrid(xs, ys)
    im = ax.pcolormesh(X, Y, 100 * np.asarray(terrain(X, Y)), cmap="gist_earth", vmin=-15, vmax=15, shading="auto", alpha=0.75, rasterized=True)
    ax.plot(B[:, 0], B[:, 1], "k", lw=1.2, label="base (prescribed)")
    ax.plot(Rf[:, 0], Rf[:, 1], color=CU, ls="--", lw=1.0, label="drone reference")
    d = D[(c, "damped")]
    ax.plot(d["com"][:, 0], d["com"][:, 1], color=CD, lw=0.8, label="drone, damped run")
    ax.plot(B[0, 0], B[0, 1], "ko", ms=3); ax.plot(Rf[0, 0], Rf[0, 1], "o", color=CU, ms=3)
    ax.set_title(LABELS[c]); ax.set_xlabel("$x$ (north) [m]"); ax.set_ylabel("$y$ (east) [m]")
    ax.set_aspect("equal"); ax.grid(False)
axd["circle"].legend(loc="upper left", fontsize=6, frameon=True)
fig.colorbar(im, ax=axs, shrink=0.6, pad=0.01).set_label("terrain height [cm]")
save(fig, "fig_act_paths")

# ------------------------------------------------------------------ prescribed geometry: distance and base height
fig, axs = plt.subplots(1, 2, figsize=(W6, 2.2), layout="constrained")
for c, ls in zip(CASES, ["-", "--", "-.", ":"]):
    base, ref = make_case_fns(c)
    B = np.array([np.asarray(base(x)) for x in tt]); Rf = np.array([np.asarray(ref(x)) for x in tt])
    axs[0].plot(tt, np.linalg.norm(Rf + [0, 0, 0.05] - B, axis=1), ls=ls, color="k", lw=0.9, label=LABELS[c])
    axs[1].plot(tt, -B[:, 2] - H_GUIDE, ls=ls, color="k", lw=0.9)
axs[0].axhline(10, color=CD, lw=0.8); axs[0].text(0.3, 10.2, "tether length 10 m", color=CD, fontsize=6.5)
axs[0].set_ylabel("[m]"); axs[0].set_xlabel("t [s]"); axs[0].set_title("(a) reference distance, base to drone attachment")
fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=7); axs[0].set_ylim(7.5, 10.6)
axs[1].set_ylabel("[m]"); axs[1].set_xlabel("t [s]"); axs[1].set_title("(b) terrain height under the base")
save(fig, "fig_act_geometry")


# ------------------------------------------------------------------ per-case histories
def histories(c):
    fig, ax = plt.subplots(4, 2, figsize=(W6, 7.6), layout="constrained")
    vmax = max(D[(c, m)]["tension"].max() for m in MODES)
    vmax = min(vmax, np.percentile(np.concatenate([D[(c, m)]["tension"].ravel() for m in MODES]), 99.9))
    for m in MODES:
        d = D[(c, m)]; t = d["t"]
        ax[0, 0].semilogy(t, np.maximum(d["peak_base"], 1e-2), color=COL[m], lw=0.7, label=LAB[m])
        ax[0, 1].semilogy(t, np.maximum(d["peak_drone"], 1e-2), color=COL[m], lw=0.7, label=LAB[m])
        ax[1, 0].plot(t, attach_dist(d), color=COL[m], lw=0.8, label=LAB[m])
        ax[1, 1].plot(t, np.linalg.norm(d["com"] - d["ref"], axis=1), color=COL[m], lw=0.8, label=LAB[m])
        ax[3, 0].plot(t, d["T_mot"].max(1), color=COL[m], lw=0.7, label=f"{LAB[m]}: max of 4")
        ax[3, 0].plot(t, d["T_mot"].min(1), color=COL[m], lw=0.7, ls=":", label=f"{LAB[m]}: min of 4")
        ax[3, 1].plot(t, tilt(d["R"]), color=COL[m], lw=0.8, label=LAB[m])
    d = D[(c, "damped")]
    ax[1, 1].plot(d["ff_t"], np.linalg.norm(d["ff_x"] - d["ref"][:len(d["ff_x"])], axis=1), color=CF, lw=0.8,
                  ls="--", label="no tether")
    ax[3, 1].plot(d["ff_t"], tilt(d["ff_R"]), color=CF, lw=0.8, ls="--", label="no tether")
    for a in ax[0]:
        a.axhline(YIELD, color="k", ls="--", lw=0.6); a.axhline(MG, color="0.4", ls=":", lw=0.6)
        a.set_ylim(1e-1, max(a.get_ylim()[1], 2 * YIELD))
        a.text(0.02, YIELD * 1.2, "copper yield 150 N", fontsize=6, transform=a.get_yaxis_transform())
        a.text(0.02, MG * 1.2, "drone weight", fontsize=6, transform=a.get_yaxis_transform())
    ax[0, 0].set_title("(a) force on the base, peak per 10 ms"); ax[0, 0].set_ylabel("[N]")
    ax[0, 1].set_title("(b) tension at the drone, peak per 10 ms"); ax[0, 1].set_ylabel("[N]")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=CU), Line2D([], [], color=CD), Line2D([], [], color=CF, ls="--")],
               [LAB["undamped"], LAB["damped"], "no tether (same controller and reference)"],
               loc="outside upper center", ncol=3, fontsize=7)
    ax[1, 0].axhline(10, color="k", lw=0.6, ls="--")
    ax[1, 0].set_title("(c) distance base to attachment point"); ax[1, 0].set_ylabel("[m]")
    ax[1, 1].set_title("(d) drone position error $|x - x_r|$"); ax[1, 1].set_ylabel("[m]")
    for j, m in enumerate(MODES):
        d = D[(c, m)]
        im = ax[2, j].imshow(d["tension"].T, aspect="auto", origin="lower", cmap="inferno_r",
                             extent=[d["t"][0], d["t"][-1], 0, 1], norm=PowerNorm(0.5, 0, max(vmax, 1)),
                             interpolation="nearest")
        ax[2, j].set_ylabel(r"$\bar s$ (base 0, drone 1)"); ax[2, j].grid(False)
        ax[2, j].set_title(f"({'ef'[j]}) elastic tension along cable, {LAB[m]}")
        fig.colorbar(im, ax=ax[2, j], pad=0.01, aspect=12).set_label("[N]")
    ax[3, 0].axhline(TMAX, color="k", lw=0.6, ls="--"); ax[3, 0].axhline(MG / 4, color="0.4", lw=0.6, ls=":")
    ax[3, 0].set_title("(g) rotor thrusts, largest and smallest (dotted) of 4"); ax[3, 0].set_ylabel("[N]")
    ax[3, 0].set_xlabel("t [s]"); ax[3, 0].set_ylim(-0.3, TMAX + 0.6)
    ax[3, 1].set_title("(h) drone tilt"); ax[3, 1].set_ylabel("[deg]"); ax[3, 1].set_xlabel("t [s]")
    for a in ax.flat:
        a.axvspan(0, T_CRUISE, color="0.85", alpha=0.35, lw=0, zorder=0)
    save(fig, f"fig_act_{c}_histories")


for c in CASES:
    histories(c)


# ------------------------------------------------------------------ zoom on base/drone forces
def zoom(c, t0, t1):
    fig, axs = plt.subplots(1, 2, figsize=(W6, 2.0), layout="constrained")
    for a, m in zip(axs, MODES):
        d = D[(c, m)]; t = d["t"]; i = (t >= t0) & (t <= t1)
        a.plot(t[i], d["peak_base"][i], color="k", lw=0.8, label=r"base reaction $|f_{\rm base}|$")
        a.plot(t[i], d["peak_base_axial"][i], color="0.55", lw=0.8, ls="--", label="axial force at base end")
        a.plot(t[i], d["peak_drone"][i], color=COL[m], lw=0.8, label="axial force at drone end")
        a.set_title(f"{LABELS[c]}, {LAB[m]}"); a.set_xlabel("t [s]")
    axs[0].set_ylabel("peak per 10 ms [N]"); axs[1].set_ylabel("[N]")
    for a in axs:
        a.set_ylim(bottom=0)
    fig.legend(*axs[1].get_legend_handles_labels(), loc="outside upper center", ncol=3, fontsize=7)
    save(fig, f"fig_act_{c}_zoom")


ZOOM = {}
for c in CASES:
    d = D[(c, "undamped")]; t = d["t"]
    tp = t[int(np.argmax(np.where(t >= T_CRUISE, d["peak_drone"], 0)))]
    ZOOM[c] = (max(T_CRUISE, tp - 1.5), min(t[-1], tp + 1.5))
    zoom(c, *ZOOM[c])


# ------------------------------------------------------------------ snapshots
def snapshots(c):
    """cable relative to the guide way (moving with the base) at 8 instants spread over the zoom window"""
    t0, t1 = ZOOM[c]
    fig, axs = plt.subplots(2, 2, figsize=(W6, 4.8), layout="constrained")
    vmax = max(max(D[(c, m)]["tension"][(D[(c, m)]["t"] >= t0) & (D[(c, m)]["t"] <= t1)].max() for m in MODES), 1.0)
    norm = PowerNorm(0.5, vmin=0, vmax=vmax)
    for j, m in enumerate(MODES):
        d = D[(c, m)]; t = d["t"]
        ks = np.linspace(np.searchsorted(t, t0), np.searchsorted(t, t1) - 1, 8).astype(int)
        for row, (i1, i2, lab) in enumerate([(0, 2, "side view ($x$--height)"), (1, 2, "front view ($y$--height)")]):
            a = axs[row, j]
            for k in ks:
                r = d["curve"][k] - d["base"][k]; tn = d["tension"][k]
                pts = np.stack([r[:, i1], -r[:, i2]], 1)
                seg = np.stack([pts[:-1], pts[1:]], 1)
                lc = LineCollection(seg, cmap="inferno_r", norm=norm, lw=1.3)
                lc.set_array(0.5 * (tn[:-1] + tn[1:])); a.add_collection(lc)
                a.plot(*pts[-1], "o", color="k", ms=2.0)
                a.annotate(str(list(ks).index(k) + 1), pts[-1], xytext=(2, 2), textcoords="offset points",
                           fontsize=5.5, color="0.25")
            a.plot(0, 0, "s", color="k", ms=3.5)
            a.autoscale(); a.set_aspect("equal", adjustable="datalim")
            a.set_title(f"{LAB[m]}: {lab}")
            a.set_xlabel(f"${'xy'[i1]}-{'xy'[i1]}_b$ [m]"); a.set_ylabel("height above guide way [m]")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="inferno_r"), ax=axs, shrink=0.5, pad=0.01)
    cb.set_label(r"elastic tension $EA\max(\varepsilon,0)$ [N]")
    tl = ", ".join(f"{i + 1}: {D[(c, 'damped')]['t'][k]:.2f}" for i, k in enumerate(ks))
    fig.suptitle(f"{LABELS[c].capitalize()}: cable relative to the guide way (square); drone dots numbered by time "
                 f"[s]:\n{tl}", fontsize=7)
    save(fig, f"fig_act_{c}_snapshots")


for c in CASES:
    snapshots(c)

# ------------------------------------------------------------------ summary
fig, axs = plt.subplots(1, 3, figsize=(W6, 2.4), layout="constrained")
x = np.arange(len(CASES)); w = 0.38
for j, m in enumerate(MODES):
    for a, k in [(axs[0], "peak_base"), (axs[1], "peak_drone")]:
        ok = np.array([stats[f"{c}_{m}"][k + "_ok"] for c in CASES])
        raw = np.array([stats[f"{c}_{m}"][k] for c in CASES])
        a.bar(x + (j - 0.5) * w, ok, w, color=COL[m], label=LAB[m])
        a.bar(x + (j - 0.5) * w, raw - ok, w, bottom=ok, color="none", ec=COL[m], hatch="////", lw=0.5,
              label="at a capped Newton step" if (j == 1 and a is axs[0]) else None)
w3 = 0.27
for j, m in enumerate(MODES):
    axs[2].bar(x + (j - 1) * w3, [stats[f"{c}_{m}"]["err_rms"] for c in CASES], w3, color=COL[m], label=LAB[m])
axs[2].bar(x + w3, [stats[f"{c}_damped"]["ff_err_rms"] for c in CASES], w3, color=CF, label="no tether")
for a, ttl in zip(axs, ["(a) largest force on the base", "(b) largest tension at the drone",
                        r"(c) RMS position error, $t \geq 4$ s"]):
    a.set_xticks(x); a.set_xticklabels(["straight", "serp.", "circle", "fig. 8"], fontsize=7); a.set_title(ttl)
for a in axs[:2]:
    a.set_yscale("log"); a.axhline(YIELD, color="k", ls="--", lw=0.6); a.set_ylabel("[N]")
axs[2].set_ylabel("[m]"); axs[2].legend(fontsize=6); axs[0].legend(fontsize=6, loc="upper right")
for a in axs[:2]:
    a.set_ylim(1, 5e3)
save(fig, "fig_act_summary")

# ------------------------------------------------------------------ energy and numerics
fig, axs = plt.subplots(2, 2, figsize=(W6, 4.4), layout="constrained")
LS = dict(zip(CASES, ["-", "--", "-.", ":"]))
for (c, m), d in D.items():
    t = d["t"]
    axs[0, 0].semilogy(t, np.maximum(np.abs(d["E"] - d["E"][0] - Wtot(d)), 1e-14), color=COL[m], ls=LS[c], lw=0.7,
                       label=f"{c}, {LAB[m]}")
    axs[1, 0].plot(t, d["its"], color=COL[m], ls=LS[c], lw=0.5)
    axs[0, 1].plot(t, d["W_base"], color=COL[m], ls=LS[c], lw=0.8)
    axs[1, 1].plot(t, d["W_act"], color=COL[m], ls=LS[c], lw=0.8)
axs[0, 0].set_title(r"(a) energy-budget error $|E-E_0-W|$"); axs[0, 0].set_ylabel("[J]")
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=6)
axs[1, 0].set_title("(c) max Newton iterations per 10 ms"); axs[1, 0].axhline(60, color="k", lw=0.5)
axs[0, 1].set_title(r"(b) work done by the base $W_{\rm base}$"); axs[0, 1].set_ylabel("[J]")
axs[1, 1].set_title(r"(d) work done by the rotors $W_{\rm act}$"); axs[1, 1].set_ylabel("[J]")
for a in axs[1]:
    a.set_xlabel("t [s]")
save(fig, "fig_act_numerics")

# energy removed in damped runs
fig, ax = plt.subplots(figsize=(W6 * 0.55, 2.2), layout="constrained")
bot = np.zeros(len(CASES))
for k, lab, col in [("W_kv", "axial damper", CD), ("W_cdrag", "cable air drag", "#00a88a"),
                    ("W_bdrag", "drone air drag", "#6a4ce2")]:
    v = np.array([-stats[f"{c}_damped"][k] for c in CASES])
    ax.bar(x, v, 0.6, bottom=bot, color=col, label=lab); bot += v
ax.set_xticks(x); ax.set_xticklabels(["straight", "serp.", "circle", "fig. 8"], fontsize=7)
ax.set_ylabel("[J]"); ax.set_title("energy removed in the damped runs"); ax.legend(fontsize=6)
save(fig, "fig_act_dissipation")

# ground clearance of the cable and slack share
fig, axs = plt.subplots(2, 4, figsize=(W6, 3.4), layout="constrained", sharex=True)
for j, c in enumerate(CASES):
    for m in MODES:
        d = D[(c, m)]; t = d["t"]
        axs[0, j].plot(t, 100 * clearance(d), color=COL[m], lw=0.7, label=LAB[m])
        axs[1, j].plot(t, 100 * (d["eps"] <= 0).mean(1), color=COL[m], lw=0.5)
    axs[0, j].axhline(0, color="k", lw=0.6)
    axs[0, j].set_title(LABELS[c].split(",")[0]); axs[1, j].set_xlabel("t [s]")
    axs[1, j].set_ylim(0, 100)
axs[0, 0].set_ylabel("lowest cable point\nabove ground [cm]"); axs[1, 0].set_ylabel("slack share [%]")
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2, fontsize=7)
save(fig, "fig_act_ground")

with open(os.path.join(OUT, "zoom_act.json"), "w") as f:
    json.dump(ZOOM, f)
print(json.dumps(stats, indent=1))
