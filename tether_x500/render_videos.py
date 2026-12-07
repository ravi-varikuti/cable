"""Render one MP4 per actuated run from the saved results (nothing is re-simulated).
usage: python3 render_videos.py <path> <damped|undamped> [out_dir] [fps] [follow|fixed]

follow (default): camera follows the base and turns slowly.  fixed: one static view of the whole
path, true proportions, with the full base path and drone reference drawn from the start.

Left: 3D view in east-north-up axes that follows the base. Cable coloured by elastic tension
EA max(eps, 0); drone drawn at its true attitude, 2x size; dashed blue: drone reference; grey: recent
drone path. Right: force on the base and tension at the drone (largest per 10 ms, log scale), tracking
error, with a cursor at the current time."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import PowerNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths_actuated import terrain, LABELS, H_GUIDE  # noqa: E402

name, mode = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "videos")
FPS = int(sys.argv[4]) if len(sys.argv) > 4 else 25
CAM = sys.argv[5] if len(sys.argv) > 5 else "follow"
os.makedirs(OUT, exist_ok=True)
d = dict(np.load(os.path.join(HERE, "results_actuated", f"{name}_{mode}.npz"), allow_pickle=True))

# same correction as the report: node-located tension samples replaced by neighbouring interior values
tn = d["tension"].copy(); P = tn.shape[1]
nodes = np.arange(0, P, 6); src = np.where(nodes + 1 < P, nodes + 1, nodes - 1)
tn[:, nodes] = tn[:, src]

t = d["t"]
dt_s = t[1] - t[0]                       # 10 ms between saved states
step = max(1, int(round(1.0 / (FPS * dt_s))))
frames = np.arange(0, len(t), step)


def enu(v):                              # NED -> east, north, up
    v = np.asarray(v)
    return np.stack([v[..., 1], v[..., 0], -v[..., 2]], -1)


curve = enu(d["curve"]); base = enu(d["base"]); com = enu(d["com"]); ref = enu(d["ref"])
att = enu(d["q"][:, -1])
R = d["R"]
AR = 0.174
SCALE = 2.0
if CAM == "fixed":
    allxy = np.concatenate([base[:, :2], com[:, :2], curve[:, :, :2].reshape(-1, 2)])
    lo, hi = allxy.min(0) - 1.0, allxy.max(0) + 1.0
    span = max(hi - lo)
    SCALE = max(2.0, round(span / 10.0))
VS = max(1.5, SCALE / 2.0) if CAM == "fixed" else 1.5   # vehicle footprint scale (height stays true)
rotors_b = np.array([[AR, AR, 0], [-AR, -AR, 0], [AR, -AR, 0], [-AR, AR, 0]]) * SCALE
vmax = max(np.percentile(tn, 99.9), 5.0)
norm = PowerNorm(0.5, 0, vmax)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("tens", ["#1d2b3a", "#1f6fd1", "#f0a020", "#d7191c", "#7a0010"])
HALF = 6.5                                # half width of the 3D box [m]


# ---- small military ground vehicle carrying the guide way (vehicle frame: x forward, y left, z up,
#      origin on the ground under the guide way; the guide way is at the roof mount, z = H_GUIDE)
def _prism(profile, y0, y1):
    """side profile (x, z) extruded between y0 and y1 -> list of faces"""
    P = np.asarray(profile, float)
    a = np.c_[P[:, 0], np.full(len(P), y0), P[:, 1]]
    b = np.c_[P[:, 0], np.full(len(P), y1), P[:, 1]]
    faces = [a, b[::-1]]
    for i in range(len(P)):
        j = (i + 1) % len(P)
        faces.append(np.array([a[i], a[j], b[j], b[i]]))
    return faces


def _box(x0, x1, y0, y1, z0, z1):
    return _prism([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], y0, y1)


OLIVE, DARK, TYRE, METAL = np.array([0.36, 0.40, 0.18]), np.array([0.25, 0.28, 0.12]), np.array([0.13, 0.13, 0.12]), np.array([0.30, 0.30, 0.28])
VEH = []                                  # (faces, colour)
hull = [(-0.70, 0.17), (0.60, 0.17), (0.74, 0.30), (0.56, 0.47), (-0.66, 0.47), (-0.72, 0.40)]
VEH += [(f, OLIVE) for f in _prism(hull, -0.36, 0.36)]
VEH += [(f, DARK) for f in _box(-0.62, 0.50, -0.43, -0.36, 0.34, 0.40)]      # side stowage boxes / fenders
VEH += [(f, DARK) for f in _box(-0.62, 0.50, 0.36, 0.43, 0.34, 0.40)]
turret = [(-0.24, 0.47), (0.16, 0.47), (0.12, 0.56), (-0.20, 0.56)]
VEH += [(f, OLIVE) for f in _prism(turret, -0.21, 0.21)]
VEH += [(f, METAL) for f in _box(-0.05, 0.05, -0.05, 0.05, 0.56, H_GUIDE)]   # guide-way mount
VEH += [(f, DARK) for f in _box(0.10, 0.42, -0.025, 0.025, 0.505, 0.535)]     # short barrel
VEH += [(f, DARK) for f in _box(0.44, 0.58, -0.30, 0.30, 0.43, 0.46)]          # vision block
th = np.linspace(0, 2 * np.pi, 11)[:-1]
for xw in (-0.48, 0.0, 0.48):
    for yw, sgn in ((0.42, 1), (-0.42, -1)):
        r = 0.17
        disc = np.c_[xw + r * np.cos(th), np.full(10, yw + 0.04 * sgn), 0.17 + r * np.sin(th)]
        VEH.append((disc, TYRE))
        VEH.append((np.c_[xw + 0.08 * np.cos(th), np.full(10, yw + 0.045 * sgn), 0.17 + 0.08 * np.sin(th)], METAL))
ANT = np.array([[-0.55, 0.28, 0.47], [-0.60, 0.28, 1.05]])                     # whip antenna
LIGHT = np.array([-0.4, -0.5, 0.77]); LIGHT /= np.linalg.norm(LIGHT)

# heading along the base velocity (held before the vehicle starts), tilt from the terrain normal
vb = enu(d["vbase"])[:, :2]
sp = np.linalg.norm(vb, axis=1)
first = int(np.argmax(sp > 0.05))
hd = np.where(sp[:, None] > 0.05, vb / np.maximum(sp, 1e-9)[:, None], np.nan)
hd[:first] = vb[first] / sp[first]
for i in range(1, len(hd)):
    if np.isnan(hd[i, 0]):
        hd[i] = hd[i - 1]


def vehicle_frame(k):
    g = base[k] - np.array([0, 0, H_GUIDE])
    e = 0.3
    hx = (np.asarray(terrain(g[1], g[0] + e)) - np.asarray(terrain(g[1], g[0] - e))) / (2 * e)   # d/d east
    hy = (np.asarray(terrain(g[1] + e, g[0])) - np.asarray(terrain(g[1] - e, g[0]))) / (2 * e)   # d/d north
    n = np.array([-hx, -hy, 1.0]); n /= np.linalg.norm(n)
    f = np.array([hd[k, 0], hd[k, 1], 0.0]); f -= n * (f @ n); f /= np.linalg.norm(f)
    l = np.cross(n, f)
    return g, f, l, n


def vehicle_polys(k):
    g, f, l, n = vehicle_frame(k)
    M = np.stack([f * VS, l * VS, n], 1)        # footprint scaled, height true
    polys, cols = [], []
    for face, c in VEH:
        w = face @ M.T + g
        nn = np.cross(w[1] - w[0], w[2] - w[0])
        nl = np.linalg.norm(nn)
        sh = 0.55 + 0.45 * abs(nn @ LIGHT) / nl if nl > 1e-12 else 0.8
        polys.append(w); cols.append(np.clip(c * sh * 1.25, 0, 1))
    return polys, cols, ANT @ M.T + g

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
WIDE = CAM == "fixed" and span >= 30
if WIDE:   # long path: 3D view across the top, histories in a row below
    ax = fig.add_axes([0.0, 0.33, 1.0, 0.6], projection="3d")
    axb = fig.add_axes([0.05, 0.09, 0.27, 0.19])
    axd = fig.add_axes([0.38, 0.09, 0.27, 0.19], sharex=axb)
    axe = fig.add_axes([0.71, 0.09, 0.27, 0.19], sharex=axb)
elif CAM == "fixed":
    ax = fig.add_axes([0.0, 0.1, 0.58, 0.8], projection="3d")
    axb = fig.add_axes([0.64, 0.68, 0.33, 0.22])
    axd = fig.add_axes([0.64, 0.38, 0.33, 0.22], sharex=axb)
    axe = fig.add_axes([0.64, 0.08, 0.33, 0.22], sharex=axb)
else:
    ax = fig.add_axes([0.0, 0.02, 0.58, 0.9], projection="3d")
    axb = fig.add_axes([0.64, 0.68, 0.33, 0.22])
    axd = fig.add_axes([0.64, 0.38, 0.33, 0.22], sharex=axb)
    axe = fig.add_axes([0.64, 0.08, 0.33, 0.22], sharex=axb)
run_lab = "damping + drag" if mode == "damped" else "no damping"
fig.text(0.02, 0.955, f"{LABELS[name].capitalize()}, {run_lab}", fontsize=16, weight="bold")
ttext = fig.text(0.02, 0.915, "", fontsize=11, family="DejaVu Sans Mono")

col = "#e8661f" if mode == "damped" else "#1f6fd1"
for a, k, ttl in [(axb, "peak_base", "force on the base [N]"), (axd, "peak_drone", "tension at the drone [N]")]:
    a.semilogy(t, np.maximum(d[k], 1e-2), color=col, lw=0.7)
    a.axhline(150, color="k", ls="--", lw=0.7)
    a.text(0.2, 170, "copper yield 150 N", fontsize=8)
    a.set_ylim(0.1, max(2000, d[k].max() * 1.5)); a.set_title(ttl, fontsize=10, loc="left"); a.grid(alpha=0.3)
err = np.linalg.norm(d["com"] - d["ref"], axis=1)
axe.plot(t, err, color=col, lw=0.9, label="tethered")
nf = len(d["ff_x"])
axe.plot(d["ff_t"], np.linalg.norm(d["ff_x"] - d["ref"][:nf], axis=1), color="0.4", ls="--", lw=0.9, label="no tether")
axe.set_title("tracking error [m]", fontsize=10, loc="left"); axe.set_xlabel("t [s]"); axe.grid(alpha=0.3)
axe.legend(fontsize=8, loc="upper left", frameon=False)
if not WIDE:
    plt.setp(axb.get_xticklabels(), visible=False); plt.setp(axd.get_xticklabels(), visible=False)
else:
    axb.set_xlabel("t [s]"); axd.set_xlabel("t [s]")
cursors = [a.axvline(0, color="k", lw=1.0) for a in (axb, axd, axe)]
cax = fig.add_axes([0.62, 0.93, 0.2, 0.015] if WIDE else [0.06, 0.06, 0.2, 0.015])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
cb.set_label("cable tension EA max(eps, 0) [N]", fontsize=9)
fig.text(0.62 if WIDE else 0.30, 0.835 if WIDE else 0.035, f"drone {SCALE:.0f}x size, vehicle footprint {VS:g}x\nblue ring, dashed: reference; grey: drone path", fontsize=8.5, color="0.3")

# 3D artists
cable = Line3DCollection([np.zeros((2, 3))], linewidths=2.6, zorder=6.5); ax.add_collection3d(cable, autolim=False)
arms = [ax.plot([0], [0], [0], color="k", lw=2.2, zorder=7)[0] for _ in range(2)]
rotor_pts, = ax.plot([0], [0], [0], "o", ms=6, mfc="#9ecbff", mec="k", zorder=7)
veh = [None]
ant, = ax.plot([0], [0], [0], color="0.15", lw=0.8, zorder=6)
refm, = ax.plot([0], [0], [0], "o", ms=5, mfc="none", mec="#1f6fd1", mew=1.5, zorder=4)
refl, = ax.plot([0], [0], [0], "--", color="#1f6fd1", lw=1.0, zorder=4)
trail, = ax.plot([0], [0], [0], color="0.45", lw=1.0, zorder=4)
basetr, = ax.plot([0], [0], [0], color="k", lw=1.0, alpha=0.6, zorder=4)
surf = [None]
ax.computed_zorder = False
if CAM == "fixed":
    ZT = 10.5
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(-0.5, ZT)
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], ZT + 0.5), zoom=0.85 if span < 30 else (1.95 if span > 45 else 1.6))
    ax.set_xlabel("east [m]"); ax.set_ylabel("north [m]"); ax.set_zlabel("up [m]")
    AZ = {"straight": -8.0, "serpentine": -20.0}.get(name, -60.0)
    ax.view_init(elev=24, azim=AZ)
    if WIDE:
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(3)); ax.zaxis.set_major_locator(MaxNLocator(3))
        ax.set_xlabel(""); ax.zaxis.labelpad = 2
        if hi[0] - lo[0] < 10:
            ax.set_xticks([])
    xs = np.linspace(lo[0], hi[0], max(20, int((hi[0] - lo[0]) / 0.5)))
    ys = np.linspace(lo[1], hi[1], max(20, int((hi[1] - lo[1]) / 0.5)))
    X, Y = np.meshgrid(xs, ys)
    ax.plot_surface(X, Y, np.asarray(terrain(Y, X)), cmap="gist_earth", vmin=-0.4, vmax=0.4, alpha=0.3,
                    linewidth=0, antialiased=False, zorder=0, rcount=len(ys), ccount=len(xs))
    ax.plot(base[:, 0], base[:, 1], base[:, 2] - H_GUIDE, color="k", lw=0.8, alpha=0.35, zorder=1)
    ax.plot(ref[:, 0], ref[:, 1], ref[:, 2], ":", color="#1f6fd1", lw=0.8, alpha=0.6, zorder=2)
else:
    ax.set_box_aspect((1, 1, 0.85))
    ax.view_init(elev=18, azim=-60)

if CAM == "fixed":   # zoomed 3D boxes clip artists to the unzoomed box; draw everything unclipped
    for art in ax.get_children():
        if hasattr(art, "set_clip_on") and art is not ax.patch:
            art.set_clip_on(False)


def draw(fi):
    k = frames[fi]
    c = 0.5 * (base[k, :2] + com[k, :2])
    if CAM == "fixed":
        common(k)
        return
    xs = np.linspace(c[0] - HALF, c[0] + HALF, 26); ys = np.linspace(c[1] - HALF, c[1] + HALF, 26)
    X, Y = np.meshgrid(xs, ys)
    Z = np.asarray(terrain(Y, X))        # terrain(north, east)
    if surf[0] is not None:
        surf[0].remove()
    surf[0] = ax.plot_surface(X, Y, Z, cmap="gist_earth", vmin=-0.4, vmax=0.4, alpha=0.35, linewidth=0,
                              antialiased=False, zorder=0)
    common(k)
    ax.view_init(elev=18, azim=-60 + 9.0 * t[k])
    ax.set_xlim(c[0] - HALF, c[0] + HALF); ax.set_ylim(c[1] - HALF, c[1] + HALF); ax.set_zlim(-0.5, 10.5)
    ax.set_xlabel("east [m]"); ax.set_ylabel("north [m]"); ax.set_zlabel("up [m]")


def common(k):
    pts = curve[k]
    seg = np.stack([pts[:-1], pts[1:]], 1)
    cable.set_segments(seg)
    cable.set_color(cmap(norm(0.5 * (tn[k, :-1] + tn[k, 1:]))))
    Rk = R[k]
    rw = enu((Rk @ rotors_b.T).T) + com[k]
    arms[0].set_data_3d(rw[[0, 1], 0], rw[[0, 1], 1], rw[[0, 1], 2])
    arms[1].set_data_3d(rw[[2, 3], 0], rw[[2, 3], 1], rw[[2, 3], 2])
    rotor_pts.set_data_3d(rw[:, 0], rw[:, 1], rw[:, 2])
    pl, cl, an = vehicle_polys(k)
    if veh[0] is not None:
        veh[0].remove()
    veh[0] = Poly3DCollection(pl, facecolors=cl, edgecolors=(0.1, 0.1, 0.08, 0.6), linewidths=0.3, zorder=5.5)
    if CAM == "fixed":
        veh[0].set_clip_on(False)
    ax.add_collection3d(veh[0], autolim=False)
    ant.set_data_3d(an[:, 0], an[:, 1], an[:, 2])
    refm.set_data_3d([ref[k, 0]], [ref[k, 1]], [ref[k, 2]])
    j0 = max(0, k - 300)
    trail.set_data_3d(com[j0:k + 1, 0], com[j0:k + 1, 1], com[j0:k + 1, 2])
    basetr.set_data_3d(base[j0:k + 1, 0], base[j0:k + 1, 1], base[j0:k + 1, 2])
    refl.set_data_3d(ref[j0:k + 1, 0], ref[j0:k + 1, 1], ref[j0:k + 1, 2])
    for cc in cursors:
        cc.set_xdata([t[k], t[k]])
    ttext.set_text(f"t = {t[k]:5.2f} s   base {d['peak_base'][k]:7.1f} N   drone {d['peak_drone'][k]:7.1f} N"
                   f"   error {err[k]:4.2f} m")


fn = os.path.join(OUT, f"{name}_{mode}" + ("_fixed" if CAM == "fixed" else "") + ".mp4")
writer = FFMpegWriter(fps=FPS, codec="libx264", bitrate=-1,
                      extra_args=["-pix_fmt", "yuv420p", "-crf", "23", "-preset", "medium", "-movflags", "+faststart"])
with writer.saving(fig, fn, dpi=150):
    for fi in range(len(frames)):
        draw(fi)
        writer.grab_frame()
print(fn, len(frames), "frames")
