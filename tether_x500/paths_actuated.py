"""Prescribed base trajectories (ground vehicle on rough terrain) and drone position references for the
actuated runs.  World NED, z down; the ground is at z = 0 and the guide way 0.6 m above it.
All paths start from rest: the base and drone hold for T_HOLD seconds, then a quintic speed ramp of
T_RAMP seconds brings the path parameter to full speed (sigma is time at full speed)."""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
T_HOLD, T_RAMP = 1.0, 3.0
H_GUIDE = 0.6
# rough terrain: height above the datum (m) = sum A sin(k . (x, y) + phase)
TERRAIN = [(0.07, 3.1, 20.0, 0.3), (0.04, 1.9, 75.0, 1.1), (0.025, 1.3, -40.0, 2.0)]
#           amplitude, wavelength [m], direction [deg], phase


def sigma(t):
    u = jnp.clip((t - T_HOLD) / T_RAMP, 0.0, 1.0)
    ramp = T_RAMP * (2.5 * u**4 - 3 * u**5 + u**6)
    return jnp.where(t - T_HOLD < T_RAMP, ramp, T_RAMP * 0.5 + (t - T_HOLD - T_RAMP))


def terrain(x, y):
    z = 0.0
    for A, lam, ang, ph in TERRAIN:
        k = 2 * np.pi / lam
        z = z + A * jnp.sin(k * (np.cos(np.radians(ang)) * x + np.sin(np.radians(ang)) * y) + ph)
    return z


def on_ground(xy):
    return jnp.array([xy[0], xy[1], -(H_GUIDE + terrain(xy[0], xy[1]))])


# ---- base paths (horizontal, as functions of sigma) and drone references
def straight_base(s):
    return jnp.array([3.0 * s, 0.0])


def straight_ref(s):
    return jnp.array([3.0 * s - 5.0 - 1.3 * jnp.sin(2 * jnp.pi * 0.3 * s), 0.8 * jnp.sin(2 * jnp.pi * 0.15 * s),
                      -8.4 + 0.4 * jnp.sin(2 * jnp.pi * 0.45 * s)])


def serp_base(s):
    return jnp.array([2.0 * s, 3.0 * jnp.sin(2 * jnp.pi * 0.15 * s)])


def serp_ref(s):
    return jnp.array([2.0 * s - 5.5, 0.0, -8.6])


def circ_base(s):
    w = 0.4
    return jnp.array([6.0 * jnp.sin(w * s), 6.0 * (1 - jnp.cos(w * s))])     # starts at origin heading +x


def circ_ref(s):
    w = 0.4
    return jnp.array([1.4 + 0.6 * jnp.sin(-1.5 * w * s), 6.0 - 0.6 * jnp.cos(-1.5 * w * s), -7.4])


def fig8_base(s):
    w, ph = 0.45, np.pi / 3
    return jnp.array([5.0 * jnp.sin(w * s + ph), 2.5 * jnp.sin(2 * (w * s + ph))])


def fig8_ref(s):
    w, ph = 0.45, np.pi / 3
    return jnp.array([-0.6 * jnp.sin(w * s + ph), 2.0, -8.7])


PATHS = {"straight": (straight_base, straight_ref), "serpentine": (serp_base, serp_ref),
         "circle": (circ_base, circ_ref), "figure8": (fig8_base, fig8_ref)}
LABELS = {"straight": "straight, rough terrain", "serpentine": "serpentine", "circle": "circle",
          "figure8": "figure eight"}


def make_case_fns(name):
    bxy, ref = PATHS[name]

    def base(t):
        return on_ground(bxy(sigma(t)))

    def dref(t):
        return ref(sigma(t))
    return base, dref


def initial_cable(p0, p1, N, Lc=10.0):
    """static catenary of an inextensible cable of length Lc hanging between p0 and p1 (NED, z down):
    y(x) = a cosh((x - x0)/a) + c in the vertical plane through both ends, |p1 - p0| < Lc.
    Nodes at equal arc length with unit tangents (zero strain; the catenary tension is a few newtons,
    a strain of order 1e-5, which is neglected).  Returns nodes, tangents and the catenary parameter a."""
    c = p1 - p0
    Dh = np.hypot(c[0], c[1]); v = -c[2]                     # horizontal span, rise (up positive)
    eh = np.array([c[0], c[1], 0.0]) / Dh
    up = np.array([0.0, 0.0, -1.0])
    target = np.sqrt(Lc**2 - v**2)
    lo, hi = 1e-4, 1e4                                       # 2 a sinh(Dh / 2a) decreases with a
    for _ in range(200):
        a = np.sqrt(lo * hi)
        lo, hi = (a, hi) if 2 * a * np.sinh(Dh / (2 * a)) > target else (lo, a)
    a = np.sqrt(lo * hi)
    x0 = Dh / 2 - a * np.arctanh(v / Lc)
    S0 = np.sinh(-x0 / a)
    si = np.linspace(0, Lc, N + 1)
    x = x0 + a * np.arcsinh(si / a + S0)
    y = a * np.cosh((x - x0) / a) - a * np.cosh(x0 / a)
    q = p0 + np.outer(x, eh) + np.outer(y, up)
    sl = np.sinh((x - x0) / a)
    d = (np.outer(np.ones_like(x), eh) + np.outer(sl, up)) / np.sqrt(1 + sl**2)[:, None]
    return q, d, a


if __name__ == "__main__":
    t = np.linspace(0, 20, 4001)
    for name in PATHS:
        base, ref = make_case_fns(name)
        B = np.array([np.asarray(base(tt)) for tt in t]); Rf = np.array([np.asarray(ref(tt)) for tt in t])
        att = Rf + np.array([0, 0, 0.05])
        dist = np.linalg.norm(att - B, axis=1)
        vb = np.gradient(B, t, axis=0); ab = np.gradient(vb, t, axis=0)
        vr = np.gradient(Rf, t, axis=0); ar = np.gradient(vr, t, axis=0)
        i = t > 4
        print(f"{name:11s} dist {dist[0]:.2f} min {dist[i].min():.2f} max {dist[i].max():.2f} "
              f"frac>10 {np.mean(dist[i] > 10):.2f}  base |v| max {np.linalg.norm(vb,axis=1).max():.2f} "
              f"|a_z| max {abs(ab[:,2]).max():.1f}  ref |v| max {np.linalg.norm(vr,axis=1).max():.2f} "
              f"|a| max {np.linalg.norm(ar,axis=1).max():.2f}")
