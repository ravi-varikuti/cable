"""Figures and summary numbers for the technical report, made from the saved simulation results.
usage: python3 make_figures.py <results_tether dir> <output figures dir>
Nothing is re-simulated: every curve comes from the .npz / .json files written by run_tether.py and
validate_tether.py."""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import PowerNorm
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5,
                     "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "lines.linewidth": 1.0,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "legend.frameon": False})
CU, CD = "#1f6fd1", "#e8661f"
COL = {"undamped": CU, "damped": CD}
LAB = {"undamped": "no damping", "damped": "damping + drag"}
CASES = [("case1", "Case 1: fixed 10 m tether"), ("case2", "Case 2: free fall off the reel"),
         ("case3", "Case 3: retrieval by the reel motor")]
MODES = ("undamped", "damped")
L, EA, MG, YIELD = 100.0, 1e5, 2.0643 * 9.81, 150.0
W6 = 6.0  # text width in inches


def load(name):
    return dict(np.load(os.path.join(RES, name), allow_pickle=True))


D = {(c, m): load(f"{c}_{m}.npz") for c, _ in CASES for m in MODES}


def Wtot(d):
    return d["W_reel"] + d["W_kv"] + d["W_cdrag"] + d["W_bdrag"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ summary numbers
stats = {}
for (c, m), d in D.items():
    t = d["t"]
    slack = (d["eps"] <= 0).mean(1)
    ip = int(np.argmax(d["peakT"]))
    Rz = d["R"][:, :, 2]                       # body z axis in world
    tilt = np.degrees(np.arccos(np.clip(-Rz[:, 2], -1, 1)))
    stats[f"{c}_{m}"] = dict(
        status=str(d["status"]), t_end=float(t[-1]), wall_s=float(d["wall"]),
        peakT=float(d["peakT"].max()), t_peak=float(t[ip]), max_eps=float(d["peak_eps"].max()),
        min_eps=float(d["min_eps"].min()), slack_mean=float(slack.mean()),
        W_reel=float(d["W_reel"][-1]), W_kv=float(d["W_kv"][-1]), W_cdrag=float(d["W_cdrag"][-1]),
        W_bdrag=float(d["W_bdrag"][-1]), E0=float(d["E"][0]), dE=float(d["E"][-1] - d["E"][0]),
        budget_err=float(np.abs(d["E"] - d["E"][0] - Wtot(d)).max()),
        max_its=float(d["its"].max()), frac_intervals_cap=float((d["its"] >= 60).mean()),
        max_newton_err=float(d["newton_err"].max()), orth=float(d["orth"].max()),
        pi3_0=float(d["pi3"][0]), pi3_drift=float(np.abs(d["pi3"] - d["pi3"][0]).max()),
        max_tilt_deg=float(tilt.max()), deployed_end=float(d["unstr_len"][-1]),
        com_z_end=float(d["com"][-1, 2]))
# case 2: before the drum empties (guide-way strain still small); see report Sec. on limitations
WIN = {"case2_undamped": 6.4, "case2_damped": 7.2}
for key, tw in WIN.items():
    d = D[tuple(key.split("_"))]; t = d["t"]; i = int(np.searchsorted(t, tw + 1e-9))
    ep = np.linalg.norm(d["dv"][:, 0], axis=1) - 1
    stats[key]["window"] = dict(t_end=float(t[i - 1]), peakT=float(d["peakT"][:i].max()),
                                t_peak=float(t[int(np.argmax(d["peakT"][:i]))]), max_eps=float(d["peak_eps"][:i].max()),
                                W_reel=float(d["W_reel"][i - 1]), W_kv=float(d["W_kv"][i - 1]),
                                W_cdrag=float(d["W_cdrag"][i - 1]), W_bdrag=float(d["W_bdrag"][i - 1]),
                                budget_err=float(np.abs(d["E"][:i] - d["E"][0] - Wtot(d)[:i]).max()),
                                slack_mean=float((d["eps"][:i] <= 0).mean()), deployed=float(d["unstr_len"][i - 1]),
                                eps_guide_max=float(ep[:i].max()), eps_guide_end=float(ep[-1]))
V = json.load(open(os.path.join(RES, "validation.json")))
stats["validation"] = V
json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1)

# ------------------------------------------------------------------ Fig: geometry
def arrow(a, p0, p1, **k):
    a.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, lw=0.8, **k))


fig, a1 = plt.subplots(figsize=(W6, 3.3), layout="constrained")
a1.set_aspect("equal"); a1.grid(False); a1.set_xticks([]); a1.set_yticks([])
for sp in a1.spines.values():
    sp.set_visible(False)
d_, b_ = 0.5, 0.5
a1.add_patch(Circle((-d_, b_), d_, fill=False, lw=1.2))
th = np.linspace(0.0, 2.6, 60)
a1.plot(-d_ + (d_ + 0.035) * np.cos(th), b_ + (d_ + 0.035) * np.sin(th), color="0.35", lw=2.4)
a1.plot([0.035, 0.035], [b_, 0], color="0.35", lw=2.4)
a1.plot([-d_], [b_], "k+", ms=6)
a1.annotate(r"drum (radius $d$, equivalent mass $k_d$)", (-0.85, 0.95), (-3.6, 1.55), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.5))
a1.annotate(r"wound length $s_p-b$", (-0.95, 0.75), (-3.6, 0.55), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.5))
a1.annotate(r"straight run, length $b$", (0.06, 0.3), (0.6, 1.25), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.5))
a1.plot([0.035], [0], "ks", ms=5)
a1.annotate(r"guide way: $q_0=0$, material point $\bar s=s_p$", (0.0, -0.02), (-3.6, -0.45), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.5))
xs = np.linspace(0.035, 3.2, 80)
ys = -0.62 * (xs - 0.035) + 0.55 * np.sin(np.pi * (xs - 0.035) / 3.165)
a1.plot(xs, ys, color=CU, lw=1.5)
for k in np.linspace(0, 79, 6).astype(int):
    a1.plot(xs[k], ys[k], "o", ms=3, color=CU)
a1.text(2.1, -0.15, r"deployed cable: unstretched length $L-s_p$," "\n" r"$N$ cubic elements of length $\ell$",
        fontsize=8, color=CU)
qN = np.array([xs[-1], ys[-1]])
com = qN + np.array([0, -0.38])
a1.add_patch(Rectangle((com[0] - 0.22, com[1] - 0.07), 0.44, 0.14, fc="0.85", ec="k", lw=0.7))
for sx in (-1, 1):
    a1.plot([com[0], com[0] + sx * 0.6], [com[1], com[1]], color="k", lw=1.0)
    a1.plot([com[0] + sx * 0.6] * 2, [com[1], com[1] - 0.14], color="k", lw=1.0)
    a1.plot([com[0] + sx * 0.6 - 0.28, com[0] + sx * 0.6 + 0.28], [com[1] - 0.14] * 2, color="#8fb4dc", lw=2.2)
a1.plot(*qN, "ko", ms=3.5); a1.plot(*com, "kx", ms=5)
arrow(a1, qN, com + np.array([0, 0.03]), color="k")
a1.annotate(r"tether point $q_N$ (bottom of the X500)", qN, (qN[0] + 0.45, qN[1] + 0.35), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.5))
a1.annotate(r"centre of mass $q_N+R\rho_c$", com, (com[0] + 0.95, com[1] - 0.05), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.5))
a1.text(com[0] - 0.9, com[1] - 0.55, r"X500 upside down: mass $M$, inertia $J$, attitude $R\in SO(3)$", fontsize=8)
o = np.array([-3.4, -1.9])
arrow(a1, o, o + [0.55, 0], color="k"); arrow(a1, o, o + [0, -0.55], color="k")
a1.text(*(o + [0.62, -0.06]), r"$e_1$", fontsize=9); a1.text(*(o + [0.08, -0.62]), r"$e_3$ (gravity, down)", fontsize=9)
a1.set_xlim(-3.7, 5.4); a1.set_ylim(-2.7, 1.8)
save(fig, "fig_geometry")

fig, a2 = plt.subplots(figsize=(W6 * 0.62, 2.2), layout="constrained")
a2.set_aspect("equal"); a2.grid(False); a2.set_xticks([]); a2.set_yticks([])
for sp in a2.spines.values():
    sp.set_visible(False)
z = np.linspace(0, 1, 100)
H = np.stack([2 * z**3 - 3 * z**2 + 1, z**3 - 2 * z**2 + z, -2 * z**3 + 3 * z**2, z**3 - z**2], 1)
qa, qb = np.array([0.0, 0.0]), np.array([2.0, -0.3])
da, db = np.array([1.0, 0.9]), np.array([1.0, -0.9])
lel = 2.0
r = H[:, :1] * qa + lel * H[:, 1:2] * da + H[:, 2:3] * qb + lel * H[:, 3:4] * db
a2.plot(r[:, 0], r[:, 1], color=CU, lw=1.5)
gz = (np.polynomial.legendre.leggauss(5)[0] + 1) / 2
Hg = np.stack([2 * gz**3 - 3 * gz**2 + 1, gz**3 - 2 * gz**2 + gz, -2 * gz**3 + 3 * gz**2, gz**3 - gz**2], 1)
rg = Hg[:, :1] * qa + lel * Hg[:, 1:2] * da + Hg[:, 2:3] * qb + lel * Hg[:, 3:4] * db
a2.plot(rg[:, 0], rg[:, 1], "o", ms=3.5, mfc="w", color="k")
for p, dv, lab, off in ((qa, da, "a", (-0.25, -0.3)), (qb, db, "a+1", (-0.1, 0.12))):
    a2.plot(*p, "ko", ms=4)
    arrow(a2, p, p + 0.5 * dv, color=CD)
    a2.text(p[0] + off[0], p[1] + off[1], rf"$q_{{{lab}}}$", fontsize=9)
    a2.text(*(p + 0.5 * dv + [0.06, -0.05]), rf"$d_{{{lab}}}$", fontsize=9, color=CD)
a2.text(2.75, 0.2, r"$\zeta=0$ at $q_a$, $\zeta=1$ at $q_{a+1}$" "\n" r"$\circ$: 5 Gauss points", fontsize=8)
a2.set_xlim(-0.4, 4.6); a2.set_ylim(-0.95, 0.95)
save(fig, "fig_element")

# ------------------------------------------------------------------ Fig: constitutive laws and DG
w = 5e-7


def psi(e):
    rt = np.sqrt(e * e + w * w)
    return EA * (0.25 * e * e + 0.25 * (e * rt + w * w * np.arcsinh(e / w)))


def dpsi(e):
    return EA * 0.5 * (e + np.sqrt(e * e + w * w))


def phi(G):
    return psi(np.sqrt(1 + 2 * G) - 1)


def dphi(G):
    e = np.sqrt(1 + 2 * G) - 1
    return dpsi(e) / (1 + e)


fig, ax = plt.subplots(1, 3, figsize=(W6, 2.15), layout="constrained")
e = np.linspace(-6e-6, 6e-6, 400)
ax[0].plot(e * 1e6, dpsi(e), color=CU, label=r"$\psi'(\varepsilon)$ (used)")
ax[0].plot(e * 1e6, EA * np.maximum(e, 0), "k--", lw=0.7, label=r"$EA\max(\varepsilon,0)$")
ax[0].set_xlabel(r"strain $\varepsilon$ [$10^{-6}$]"); ax[0].set_ylabel("axial force [N]")
ax[0].set_title("(a) smoothed tension-only law"); ax[0].legend(loc="upper left")
ed = np.linspace(-0.6, 0.6, 400)
Ca = 58.628
for ee, ls in ((1e-4, "-"), (3e-4, "--")):
    x = EA * ee + Ca * ed
    ax[1].plot(ed, 0.5 * (x + np.sqrt(x * x + 0.05**2)), ls, color=CD,
               label=rf"$\varepsilon={ee*100:.2f}\,\%$")
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_xlabel(r"strain rate $\dot\varepsilon$ [1/s]"); ax[1].set_ylabel(r"$N_{\rm tot}$ [N]")
ax[1].set_title("(b) clamped Kelvin--Voigt force"); ax[1].legend(loc="upper left")
G0, G1 = -2e-4, 3e-4
G = np.linspace(-3e-4, 4e-4, 400)
ax[2].plot(G * 1e4, 1e3 * phi(G), color="k", lw=1)
ax[2].plot([G0 * 1e4, G1 * 1e4], [1e3 * phi(G0), 1e3 * phi(G1)], color=CU, lw=1.2, label=r"secant (DG), slope $N_{\rm alg}$")
Gm = 0.5 * (G0 + G1)
ax[2].plot((G * 1e4), 1e3 * (phi(Gm) + dphi(Gm) * (G - Gm)), color=CD, lw=1, ls="--",
           label=r"midpoint slope $\varphi'(G_m)$")
ax[2].plot([G0 * 1e4, G1 * 1e4], [1e3 * phi(G0), 1e3 * phi(G1)], "ko", ms=3)
ax[2].set_ylim(-1.5, 7)
ax[2].set_xlabel(r"Green strain $G$ [$10^{-4}$]"); ax[2].set_ylabel(r"$\varphi(G)$ [mJ/m]")
ax[2].set_title("(c) one slack-to-taut step"); ax[2].legend(loc="lower right")
save(fig, "fig_constitutive")
dg_example = dict(G0=G0, G1=G1, Nalg=float((phi(G1) - phi(G0)) / (G1 - G0)), dphi_mid=float(dphi(Gm)),
                  work_secant=float(phi(G1) - phi(G0)), work_mid=float(dphi(Gm) * (G1 - G0)))
stats["dg_example"] = dg_example


# ------------------------------------------------------------------ Fig: snapshots per case
def snapshots(c, title):
    du, dd = D[(c, "undamped")], D[(c, "damped")]
    vmax = np.percentile(np.concatenate([du["tension"].ravel(), dd["tension"].ravel()]), 99.5)
    norm = PowerNorm(0.5, vmin=0, vmax=max(vmax, 1))
    fig, ax = plt.subplots(2, 2, figsize=(W6, 5.6), layout="constrained")
    for i, m in enumerate(MODES):
        d = D[(c, m)]
        tt = d["t"]
        idx = np.unique(np.searchsorted(tt, np.linspace(0, tt[-1], 9)).clip(0, len(tt) - 1))
        for j, (k1, lab1) in enumerate(((0, r"$x=e_1$ [m]"), (1, r"$y=e_2$ [m]"))):
            a = ax[i, j]
            a.plot(d["com"][:, k1], -d["com"][:, 2], color="0.6", lw=0.5)
            for n, k in enumerate(idx):
                pts = np.stack([d["curve"][k, :, k1], -d["curve"][k, :, 2]], 1)
                seg = np.stack([pts[:-1], pts[1:]], 1)
                ten = 0.5 * (d["tension"][k, :-1] + d["tension"][k, 1:])
                lc = LineCollection(seg, cmap="inferno_r", norm=norm, lw=1.2)
                lc.set_array(ten); a.add_collection(lc)
                a.plot(d["com"][k, k1], -d["com"][k, 2], "o", ms=2.5, color="k")
                a.annotate(f"{tt[k]:.1f}", (d["com"][k, k1], -d["com"][k, 2]), fontsize=5.5,
                           xytext=(2, 2), textcoords="offset points", color="0.3")
            a.plot([0], [0], "ks", ms=3)
            if c == "case2":   # nearly vertical fall: stretch the horizontal axis
                xr = max(np.abs(d["curve"][:, :, k1]).max(), 1.0) * 1.15
                a.set_xlim(-xr, xr)
            else:
                a.set_aspect("equal", adjustable="datalim")
            a.set_xlabel(lab1); a.set_ylabel(r"height $-z$ [m]")
            a.set_title(f"{LAB[m]}: {'side' if j == 0 else 'front'} view")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="inferno_r"), ax=ax, shrink=0.5, pad=0.01)
    cb.set_label(r"elastic tension $EA\max(\varepsilon,0)$ [N]")
    note = " (horizontal axes stretched)" if c == "case2" else ""
    fig.suptitle(title + ": cable at 9 instants (numbers: t in s); grey line: drone CoM path" + note, fontsize=8.5)
    save(fig, f"fig_{c}_snapshots")


for c, title in CASES:
    snapshots(c, title)


# ------------------------------------------------------------------ Fig: time histories per case
def histories(c, title):
    fig, ax = plt.subplots(4, 2, figsize=(W6, 8.2), layout="constrained")
    vmax = max(np.percentile(D[(c, m)]["tension"], 99.5) for m in MODES)
    for m in MODES:
        d = D[(c, m)]; t = d["t"]
        ax[0, 0].semilogy(t, np.maximum(d["peakT"], 1e-2), color=COL[m], lw=0.7, label=LAB[m])
        ax[0, 1].plot(t, 100 * (d["eps"] <= 0).mean(1), color=COL[m], lw=0.7, label=LAB[m])
        ax[2, 0].plot(t, d["E"] - d["E"][0], color=COL[m], lw=1.0, label=fr"{LAB[m]}: $E-E_0$")
        ax[2, 0].plot(t, Wtot(d), color=COL[m], lw=1.6, ls=":", label=fr"{LAB[m]}: $W_{{\rm nc}}$")
        if c == "case1":
            ax[3, 1].plot(t, d["len"], color=COL[m], label=f"{LAB[m]}: stretched length")
        else:
            ax[3, 1].plot(t, d["unstr_len"], color=COL[m], label=f"{LAB[m]}: $L-s_p$")
        tilt = np.degrees(np.arccos(np.clip(-d["R"][:, 2, 2], -1, 1)))
        ax[3, 0].plot(t, tilt, color=COL[m], lw=0.8, label=LAB[m])
    ax[0, 0].axhline(YIELD, color="k", ls="--", lw=0.6); ax[0, 0].text(0.02, YIELD * 1.25, "copper yield 150 N",
                                                                        fontsize=6.5, transform=ax[0, 0].get_yaxis_transform())
    ax[0, 0].axhline(MG, color="0.4", ls=":", lw=0.6); ax[0, 0].text(0.02, MG * 0.55, "drone weight",
                                                                    fontsize=6.5, transform=ax[0, 0].get_yaxis_transform())
    ax[0, 0].set_ylabel("peak cable force [N]"); ax[0, 0].set_title("(a) peak axial force per 10 ms interval")
    ax[0, 0].legend(loc="lower right"); ax[0, 0].set_ylim(top=max(ax[0, 0].get_ylim()[1], YIELD * 8))
    ax[0, 1].set_ylabel("slack share [%]"); ax[0, 1].set_title("(b) share of the cable length that is slack")
    for j, m in enumerate(MODES):
        d = D[(c, m)]
        im = ax[1, j].imshow(d["tension"].T, aspect="auto", origin="lower", cmap="inferno_r",
                             extent=[d["t"][0], d["t"][-1], 0, 1], norm=PowerNorm(0.5, 0, vmax), interpolation="nearest")
        ax[1, j].set_ylabel(r"$(\bar s-s_p)/(L-s_p)$"); ax[1, j].grid(False)
        ax[1, j].set_title(f"({'cd'[j]}) elastic tension along cable, {LAB[m]}")
        fig.colorbar(im, ax=ax[1, j], pad=0.01, aspect=12).set_label("[N]")
    ax[2, 0].set_ylabel("[J]"); ax[2, 0].set_title(r"(e) $E-E_0$ (solid) and $W_{\rm nc}$ (dotted)")
    ax[2, 0].legend(fontsize=6, ncol=1)
    d = D[(c, "damped")]; t = d["t"]
    ax[2, 1].plot(t, -d["W_kv"], color=CD, label="axial damper")
    ax[2, 1].plot(t, -d["W_cdrag"], color="#00a88a", label="cable air drag")
    ax[2, 1].plot(t, -d["W_bdrag"], color="#6a4ce2", label="drone air drag")
    if c != "case1":
        ax[2, 1].plot(t, -d["W_reel"], color="0.3", ls="--", label=r"reel: $-W_{\rm reel}$")
    ax[2, 1].set_ylabel("energy removed [J]"); ax[2, 1].set_title("(f) damped run: energy removed")
    ax[2, 1].legend()
    ax[3, 0].set_ylabel("tilt [deg]"); ax[3, 0].set_xlabel("t [s]")
    ax[3, 0].set_title("(g) drone tilt from hanging upright")
    ax[3, 1].set_ylabel("[m]"); ax[3, 1].set_xlabel("t [s]"); ax[3, 1].legend(loc="lower left" if c == "case1" else "upper left")
    ax[3, 1].set_title("(h) " + ("stretched cable length" if c == "case1" else "deployed (unstretched) length"))
    for a in ax[1, :]:
        a.set_xlabel("t [s]")
    fig.suptitle(title, fontsize=9)
    save(fig, f"fig_{c}_histories")


for c, title in CASES:
    histories(c, title)

# ------------------------------------------------------------------ Fig: validation (snap test + damping)
fig, ax = plt.subplots(1, 3, figsize=(W6, 2.3), layout="constrained")
for j, m in enumerate(MODES):
    d = load(f"valid_snap_{m}.npz"); r = load(f"valid_snap_ref_{m}.npz")
    ax[j].plot(r["t"], r["peakT"], color="k", lw=0.6, label="1D reference (400 masses)")
    ax[j].plot(d["t"], d["peakT"], color=COL[m], lw=0.8, label="3D LGVI model")
    ax[j].axhline(V["snap"][m]["formula"], color="0.4", ls="--", lw=0.6, label="massless-rope formula")
    ax[j].set_title(f"({'ab'[j]}) snap test, {'undamped' if m == 'undamped' else 'damped'}"); ax[j].set_xlabel("t [s]"); ax[j].set_ylabel("peak force [N]")
    if m == "damped":
        ax[j].set_yscale("log"); ax[j].set_ylim(1, 3e4)
    ax[j].legend(fontsize=6, loc="upper left")
    ax[2].plot(d["t"], d["q"][:, -1, 2], color=COL[m], lw=1.0, label=f"3D, {LAB[m]}")
    ax[2].plot(r["t"], r["zN"], color=COL[m], lw=1.6, ls=":", label=f"1D ref., {LAB[m]}")
ax[2].set_xlabel("t [s]"); ax[2].set_ylabel(r"tether point depth $z$ [m]"); ax[2].invert_yaxis()
ax[2].set_title("(c) tether-point drop and rebound"); ax[2].legend(fontsize=6)
save(fig, "fig_validation_snap")

d = load("valid_damping.npz")
z = d["q"][:, -1, 2]; t = d["t"]; zc = z - np.mean(z[len(z) // 2:])
om, ze = V["damping"]["omega_measured"], V["damping"]["zeta_measured"]
pk = [i for i in range(1, len(zc) - 1) if zc[i] > zc[i - 1] and zc[i] >= zc[i + 1] and zc[i] > 0]
fig, a = plt.subplots(figsize=(W6 * 0.75, 2.0), layout="constrained")
a.plot(t, 1e3 * zc, color=CD, lw=0.9, label="drone tether point, about the mean")
env = zc[pk[0]] * np.exp(-ze * om * (t - t[pk[0]]))
a.plot(t, 1e3 * env, "k--", lw=0.6, label=rf"envelope $e^{{-\zeta\omega t}}$, $\zeta={100*ze:.2f}\%$")
a.plot(t, -1e3 * env, "k--", lw=0.6)
a.plot(t[pk], 1e3 * zc[pk], "ko", ms=2.5)
a.set_xlabel("t [s]"); a.set_ylabel("offset [mm]"); a.legend(fontsize=6.5, loc="upper right")
a.set_title(rf"damping test: $\omega$ = {om:.2f} rad/s (design {V['damping']['omega1_design']:.2f})")
save(fig, "fig_validation_damping")

# ------------------------------------------------------------------ Fig: numerical diagnostics
fig, ax = plt.subplots(2, 2, figsize=(W6, 4.3), layout="constrained")
for c, _ in CASES:
    for m in MODES:
        d = D[(c, m)]; t = d["t"]
        ls = {"case1": "-", "case2": "--", "case3": ":"}[c]
        lab = f"{c[-1]}, {LAB[m]}"
        ax[0, 0].semilogy(t, np.abs(d["E"] - d["E"][0] - Wtot(d)) + 1e-14, color=COL[m], ls=ls, lw=0.8, label=lab)
        ax[0, 1].plot(t, d["its"], color=COL[m], ls=ls, lw=0.6, label=lab)
        if m == "undamped":
            ax[1, 0].semilogy(t, np.abs(d["pi3"] - d["pi3"][0]) + 1e-16, color=COL[m], ls=ls, lw=0.8, label=f"case {c[-1]}")
        ax[1, 1].semilogy(t, d["orth"] + 1e-17, color=COL[m], ls=ls, lw=0.7, label=lab)
ax[0, 0].set_title(r"(a) energy-budget error $|E-E_0-W_{\rm nc}|$"); ax[0, 0].set_ylabel("[J]")
ax[0, 0].legend(fontsize=5.5, ncol=2, title="case, run", title_fontsize=6)
ax[0, 1].set_title("(b) max Newton iterations per 10 ms"); ax[0, 1].axhline(60, color="k", lw=0.5)
ax[0, 1].text(0.2, 56, "iteration cap", fontsize=6.5)
ax[1, 0].set_title(r"(c) undamped runs: drift of $\pi_3$")
ax[1, 0].set_ylabel(r"[kg m$^2$/s]"); ax[1, 0].legend(fontsize=6)
ax[1, 1].set_title(r"(d) $\|I-R^TR\|$");
for a in ax[1, :]:
    a.set_xlabel("t [s]")
save(fig, "fig_diagnostics")

# ------------------------------------------------------------------ Fig: summary bars
fig, ax = plt.subplots(1, 2, figsize=(W6, 2.4), layout="constrained")
x = np.arange(3)
for k, m in enumerate(MODES):
    v = [stats[f"{c}_{m}"]["peakT"] for c, _ in CASES]
    ax[0].bar(x + (k - 0.5) * 0.36, v, 0.36, color=COL[m], label=LAB[m])
    for xi, vi in zip(x, v):
        ax[0].text(xi + (k - 0.5) * 0.36, vi * 1.08, f"{vi:.0f}", ha="center", fontsize=6.5)
ax[0].set_yscale("log"); ax[0].set_ylim(10, 4000); ax[0].axhline(YIELD, color="k", ls="--", lw=0.6)
ax[0].set_xticks(x, ["case 1", "case 2", "case 3"]); ax[0].set_ylabel("peak cable force [N]")
ax[0].set_title("(a) largest cable force in each run"); ax[0].legend(fontsize=6.5, loc="upper right")
bot = np.zeros(3)
for key, col, lab in (("W_kv", CD, "axial damper"), ("W_cdrag", "#00a88a", "cable air drag"),
                      ("W_bdrag", "#6a4ce2", "drone air drag")):
    v = np.array([-stats[f"{c}_damped"][key] if c != "case2" else -stats["case2_damped"]["window"][key]
                  for c, _ in CASES])
    ax[1].bar(x, v, 0.5, bottom=bot, color=col, label=lab); bot += v
rest = sum(-stats["case2_damped"][k] + stats["case2_damped"]["window"][k] for k in ("W_kv", "W_cdrag", "W_bdrag"))
ax[1].bar([1], [rest], 0.5, bottom=[bot[1]], color="w", edgecolor="0.4", hatch="///", lw=0.6,
          label="case 2, last 0.17 s (run-out, unreliable)")
ax[1].set_xticks(x, ["case 1", "case 2", "case 3"]); ax[1].set_ylabel("[J]")
ax[1].set_title("(b) damped runs: energy removed by mechanism"); ax[1].set_ylim(0, 3300); ax[1].legend(fontsize=6, loc="upper right")
save(fig, "fig_summary")
json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in stats.items() if k != "validation"}, indent=1))
