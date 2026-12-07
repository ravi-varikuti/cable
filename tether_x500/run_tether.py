"""Tethered X500 on a stiff copper/Kevlar cable: three paper cases, with and without damping/drag.
usage: python3 run_tether.py <case1|case2|case3> <damped|undamped> [T] [h] [N]"""
import os, sys, json, time
import numpy as np
import jax, jax.numpy as jnp
from lgvi_tether import ParamsT, simulate

jax.config.update("jax_enable_x64", True)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_tether")
os.makedirs(OUT, exist_ok=True)
e3 = np.array([0.0, 0.0, 1.0])
R_INV = np.diag([1.0, -1.0, -1.0])      # drone upside down: hangs below its bottom attachment
c15, s15 = np.cos(np.radians(15)), np.sin(np.radians(15))
CASES = {"case1": (90.0, [1, 0, 0], None, 10.0),
         "case2": (99.0, [1, 0, 0], 0.0, 8.0),
         "case3": (90.0, [s15, 0, c15], 13.5, 10.0)}


def init(P, s0, direction, u):
    l = (P.L - s0) / P.N
    dirn = np.asarray(direction, float); dirn /= np.linalg.norm(dirn)
    q = np.outer(np.arange(P.N + 1), l * dirn)
    qd = np.zeros((P.N + 1, 3)); qd[-1] = [0, 0.5, 0]
    return dict(s0=s0, q0=q, d0=np.tile(dirn, (P.N + 1, 1)), qd0=qd, R0=R_INV, Om0=np.zeros(3),
                reel_free=u is not None, u=0.0 if u is None else u)


def post(r, P):
    lg = r["lgvi"]; m = lg["model"]
    A = [jnp.array(r[k]) for k in ["s", "q", "dv", "R", "Ps", "Pq", "Pd", "Pr"]]
    sd, qd, ddv, Om = jax.vmap(lg["velocities"])(*A)
    s, q, dv, R = A[:4]

    def one(s, q, dv, R, sd, qd, ddv, Om):
        Vr, Vg, Va, Vbd, Vb = m["V_parts"](s, q, dv, R)
        Tr, Ts, Tbt, Trot = m["T_parts"](s, q, dv, R, sd, qd, ddv, Om)
        T = Tr + Ts + Tbt + Trot
        rr, eps, kap = m["curve"](s, q, dv)
        return dict(T=T, Trot=Trot, Vg=Vr + Vg + Vb, Vax=Va, Vbend=Vbd, E=T + Vr + Vg + Vb + Va + Vbd,
                    len=m["stretched_length"](s, q, dv), curve=rr, eps=eps, kap=kap,
                    orth=jnp.linalg.norm(jnp.eye(3) - R.T @ R),
                    com=q[-1] + R @ jnp.array(P.rho_c))
    D = jax.jit(jax.vmap(one))(s, q, dv, R, sd, qd, ddv, Om)
    D = {k: np.asarray(v) for k, v in D.items()}
    Pq, Pd, Pr, Rn, qn, dn = r["Pq"], r["Pd"], r["Pr"], r["R"], r["q"], r["dv"]
    D["pi3"] = (np.einsum("tai,tai->t", Pq, np.cross(e3, qn)) + np.einsum("tai,tai->t", Pd, np.cross(e3, dn))
                + np.einsum("ti,tji,j->t", Pr, Rn, e3))
    D["tension"] = P.EA * np.maximum(D["eps"], 0)
    W = r["W"]
    D.update(t=r["t"], s=r["s"], q=qn, dv=dn, R=Rn, Om=np.asarray(Om), vel_body=np.asarray(qd[:, -1]),
             W_reel=W[:, 0], W_kv=W[:, 1], W_cdrag=W[:, 2], W_bdrag=W[:, 3],
             peakT=r["peak"][:, 0], peak_eps=r["peak"][:, 1], min_eps=r["peak"][:, 2],
             its=r["peak"][:, 3], newton_err=r["peak"][:, 4],
             unstr_len=P.L - r["s"], wall=r["wall"], status=r["status"], EA=P.EA, EI=P.EI, h=P.h, N=P.N,
             Ca=P.Ca, M=P.M, damping=P.damping)
    return D


def run(name, damped, T=None, h=1e-4, N=20, tag=None):
    s0, dirn, u, Tdef = CASES[name]
    P = ParamsT(N=N, h=h, damping=damped)
    T = Tdef if T is None else T
    print(f"== {name} {'damped' if damped else 'undamped'}: M={P.M:.3f} kg EA={P.EA:g} EI={P.EI} "
          f"Ca={P.Ca:.1f} N s (zeta1={P.zeta if damped else 0}, omega1={P.omega1:.1f}) N={N} h={h} T={T}", flush=True)
    r = simulate(P, init(P, s0, dirn, u), T)
    D = post(r, P)
    fn = os.path.join(OUT, f"{name}_{'damped' if damped else 'undamped'}{'_' + tag if tag else ''}.npz")
    np.savez_compressed(fn, **D)
    Wtot = D["W_reel"] + D["W_kv"] + D["W_cdrag"] + D["W_bdrag"]
    print(f"   {fn}: {D['status']}, wall {D['wall']:.0f}s, max its {D['its'].max():.0f}, "
          f"max newton err {D['newton_err'].max():.1e}, peak T {D['peakT'].max():.0f} N, "
          f"max|E-E0-W| {np.abs(D['E'] - D['E'][0] - Wtot).max():.2e} J, orth {D['orth'].max():.1e}", flush=True)
    return D


if __name__ == "__main__":
    a = sys.argv[1:]
    name, mode = a[0], a[1]
    T = float(a[2]) if len(a) > 2 else None
    h = float(a[3]) if len(a) > 3 else 1e-4
    N = int(a[4]) if len(a) > 4 else 20
    tag = None if (len(a) <= 2) else f"T{T:g}_h{h:g}_N{N}"
    run(name, mode == "damped", T, h, N, tag)
