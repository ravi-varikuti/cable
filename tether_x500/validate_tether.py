"""Validation of the tether model (fixed deployed length 10 m, vertical cable, X500 hanging inverted).
  1. snap test: cable shortened 1 m (slack, straight) -> drone + cable fall 1 m, snap taut.
     Compare with (i) the massless elastic-rope drop formula  T = W + sqrt(W^2 + 2 W k h),  k = EA/L, and
     (ii) an independent 1D reference: 400 lumped masses + tension-only (Kelvin-Voigt) springs, explicit
     symplectic Euler with a time step small enough to resolve every slack/taut switch (energy checked).
  2. damping test: start at static equilibrium with a small downward velocity of the drone; measure
     frequency and logarithmic decrement of the vertical oscillation; expect omega1 ~ 68 rad/s, zeta ~ 0.02.
"""
import os, json, sys
import numpy as np
import jax, jax.numpy as jnp
from lgvi_tether import ParamsT, simulate
from run_tether import R_INV, post

jax.config.update("jax_enable_x64", True)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_tether")
os.makedirs(OUT, exist_ok=True)


def vertical_case(P, Ldep=10.0, shorten=0.0, v0=0.0, static=False):
    N = P.N; l = Ldep / N
    sb = np.arange(N + 1) * l                                 # unstretched coordinate from guide way
    if static:     # static stretch under weight of drone + cable below
        Tn = P.M * P.g + P.mu * P.g * (Ldep - sb)
        eps = Tn / P.EA
        z = np.concatenate([[0], np.cumsum(0.5 * (eps[1:] + eps[:-1]) * l + l)])
        dvec = np.outer(1 + eps, [0, 0, 1])
    else:          # straight, uniformly compressed -> slack (no axial force)
        f = (Ldep - shorten) / Ldep
        z = sb * f; dvec = np.tile([0, 0, f], (N + 1, 1))
    q = np.stack([np.zeros(N + 1), np.zeros(N + 1), z], 1)
    qd = np.zeros((N + 1, 3)); qd[-1] = [0, 0, v0]
    return dict(s0=P.L - Ldep, q0=q, d0=dvec, qd0=qd, R0=R_INV, Om0=np.zeros(3), reel_free=False)


def ref1d(Ldep=10.0, shorten=1.0, M=2.06431, mu=0.025, EA=1e5, Ca=0.0, n=400, T=0.8, g=9.81, cfl=0.025):
    l0 = Ldep / n
    z = np.arange(n + 1) * l0 * (Ldep - shorten) / Ldep; v = np.zeros(n + 1)
    m = np.full(n + 1, mu * l0); m[0] *= 0.5; m[-1] = 0.5 * mu * l0 + M
    dt = cfl * l0 / np.sqrt(EA / mu)
    if Ca > 0:
        dt = min(dt, 0.2 * mu * l0**2 / Ca)
    rec = max(1, int(round(0.002 / dt))); ts, pk, zN, E = [], [], [], []; peak = 0.0
    for k in range(int(T / dt) + 1):
        e = (z[1:] - z[:-1]) / l0 - 1; ed = (v[1:] - v[:-1]) / l0
        Tn = np.where(e > 0, np.maximum(EA * e + Ca * ed, 0.0), 0.0)
        if k % rec == 0:
            ts.append(k * dt); pk.append(peak); zN.append(z[-1]); peak = 0.0
            E.append(0.5 * (m * v * v).sum() - (m * g * z).sum() + 0.5 * EA * l0 * (np.maximum(e, 0)**2).sum())
        peak = max(peak, Tn.max())
        F = m * g; F[:-1] += Tn; F[1:] -= Tn
        v += dt * F / m; v[0] = 0.0; z += dt * v
    return dict(t=np.array(ts), peakT=np.array(pk), zN=np.array(zN), E=np.array(E))


def snap_test():
    res = {}
    for damped in [False, True]:
        P = ParamsT(N=20, h=1e-4, damping=damped)
        r = simulate(P, vertical_case(P, shorten=1.0), 0.8, save_dt=0.002, verbose=False)
        D = post(r, P)
        W = P.M * P.g; k = P.EA / 10.0
        Tf = W + np.sqrt(W**2 + 2 * W * k * 1.0)
        ref = ref1d(M=P.M, mu=P.mu, EA=P.EA, Ca=P.Ca)
        zi = np.interp(D["t"], ref["t"], ref["zN"])
        res["damped" if damped else "undamped"] = dict(peakT=float(D["peakT"].max()),
                                                        t_peak=float(D["t"][np.argmax(D["peakT"])]),
                                                        formula=float(Tf), min_eps=float(D["min_eps"].min()),
                                                        ref_peakT=float(ref["peakT"].max()),
                                                        ref_t_peak=float(ref["t"][np.argmax(ref["peakT"])]),
                                                        max_dz_vs_ref=float(np.abs(D["q"][:, -1, 2] - zi).max()),
                                                        ref_energy_drift=float(np.ptp(ref["E"])),
                                                        lgvi_energy_drift=float(np.ptp(D["E"] - D["W_kv"] - D["W_cdrag"] - D["W_bdrag"])))
        np.savez_compressed(os.path.join(OUT, f"valid_snap_ref_{'damped' if damped else 'undamped'}.npz"), **ref)
        np.savez_compressed(os.path.join(OUT, f"valid_snap_{'damped' if damped else 'undamped'}.npz"), **D)
        print("snap", "damped" if damped else "undamped", res["damped" if damped else "undamped"], flush=True)
    return res


def damping_test():
    P = ParamsT(N=20, h=1e-4, damping=True)
    r = simulate(P, vertical_case(P, static=True, v0=0.05), 0.6, save_dt=0.0005, verbose=False)
    D = post(r, P)
    z = D["q"][:, -1, 2]; t = D["t"]
    zc = z - np.mean(z[len(z) // 2:])
    pk = [i for i in range(1, len(zc) - 1) if zc[i] > zc[i - 1] and zc[i] >= zc[i + 1] and zc[i] > 0]
    amps = zc[pk]; tp = t[pk]
    n = min(6, len(amps) - 1)
    delta = np.log(amps[0] / amps[n]) / n
    Td = np.mean(np.diff(tp[:n + 1]))
    zeta = delta / np.sqrt(4 * np.pi**2 + delta**2)
    out = dict(omega_measured=float(2 * np.pi / Td), zeta_measured=float(zeta),
               omega1_design=float(P.omega1), zeta_design=P.zeta, Ca=P.Ca)
    np.savez_compressed(os.path.join(OUT, "valid_damping.npz"), **D)
    print("damping", out, flush=True)
    return out


if __name__ == "__main__":
    res = dict(snap=snap_test(), damping=damping_test())
    json.dump(res, open(os.path.join(OUT, "validation.json"), "w"), indent=1)
