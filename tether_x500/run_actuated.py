"""Actuated tethered X500 with a moving base, fixed 10 m tether.
usage: python3 run_actuated.py <straight|serpentine|circle|figure8> <damped|undamped> [T] [h]"""
import os, sys
import numpy as np
import jax, jax.numpy as jnp
from lgvi_tether import ParamsT
from lgvi_actuated import simulate_act
from paths_actuated import make_case_fns, initial_cable
from freeflight import simulate_free

jax.config.update("jax_enable_x64", True)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_actuated")
os.makedirs(OUT, exist_ok=True)


def build_case(name, P):
    base, ref = make_case_fns(name)
    pb = np.asarray(base(0.0)); rc = np.asarray(ref(0.0))
    R0 = np.eye(3)
    p_att = rc - R0 @ P.rho_c
    q, d, A = initial_cable(pb, p_att, P.N)
    return dict(base=base, ref=ref, q0=q, d0=d, R0=R0, sag=A)


def post(r, P):
    lg = r["lgvi"]; m = lg["model"]
    s = jnp.full(len(r["t"]), P.L - 10.0)
    t = jnp.array(r["t"])
    A = [jnp.array(r[k]) for k in ["q", "dv", "R", "Pq", "Pd", "Pr"]]
    qd, ddv, Om = jax.vmap(lg["velocities"])(t, s, *A)
    q, dv, R = A[:3]

    def one(s, q, dv, R, qd, ddv, Om):
        Vr, Vg, Va, Vbd, Vb = m["V_parts"](s, q, dv, R)
        Tr, Ts, Tbt, Trot = m["T_parts"](s, q, dv, R, 0.0, qd, ddv, Om)
        T = Tr + Ts + Tbt + Trot
        rr, eps, kap = m["curve"](s, q, dv)
        return dict(T=T, E=T + Vr + Vg + Vb + Va + Vbd, Vg=Vr + Vg + Vb, Vax=Va,
                    len=m["stretched_length"](s, q, dv), curve=rr, eps=eps,
                    orth=jnp.linalg.norm(jnp.eye(3) - R.T @ R), com=q[-1] + R @ jnp.array(P.rho_c))
    D = jax.jit(jax.vmap(one))(s, q, dv, R, qd, ddv, Om)
    D = {k: np.asarray(v) for k, v in D.items()}
    W = r["W"]; pk = r["peak"]; aux = r["aux"]
    tt = r["t"]
    D.update(t=tt, q=r["q"], dv=r["dv"], R=r["R"], Om=np.asarray(Om), vcom=np.asarray(qd[:, -1]),
             base=np.array([np.asarray(lg["base_p"](x)) for x in tt]),
             vbase=np.array([np.asarray(lg["base_v"](x)) for x in tt]),
             ref=np.array([np.asarray(lg["ref_p"](x)) for x in tt]),
             tension=P.EA * np.maximum(D["eps"], 0),
             W_kv=W[:, 0], W_cdrag=W[:, 1], W_bdrag=W[:, 2], W_act=W[:, 3], W_base=W[:, 4],
             peakT=pk[:, 0], peak_eps=pk[:, 1], min_eps=pk[:, 2], its=pk[:, 3], newton_err=pk[:, 4],
             peak_drone=pk[:, 5], peak_base_axial=pk[:, 6], peak_base=pk[:, 7], sat=pk[:, 8],
             f_base=aux[:, :3], N_drone=aux[:, 3], N_base=aux[:, 4],
             T_mot=r["T_mot"], u=r["u"], torque=r["torque"], thr=r["thr"], R_sp=r["R_sp"], rate_sp=r["rate_sp"],
             vel_int=r["vel_int"], acc_sp=r["acc_sp"],
             wall=r["wall"], status=r["status"], EA=P.EA, h=P.h, N=P.N, Ca=P.Ca, M=P.M, damping=P.damping)
    return D


def run(name, damped, T=20.0, h=1e-4, N=20):
    P = ParamsT(N=N, h=h, damping=damped)
    case = build_case(name, P)
    print(f"== {name} {'damped' if damped else 'undamped'}: T={T} h={h} N={N} Ca={P.Ca:.1f} "
          f"catenary a = {case['sag']:.2f} m", flush=True)
    r = simulate_act(P, case, T)
    D = post(r, P)
    # tether-free baseline: same controller and reference, no cable
    ff = simulate_free(case["ref"], T, h=h)
    D.update(ff_t=ff["t"], ff_x=ff["x"], ff_R=ff["R"], ff_T=ff["T"])
    fn = os.path.join(OUT, f"{name}_{'damped' if damped else 'undamped'}.npz")
    np.savez_compressed(fn, **D)
    Wt = D["W_kv"] + D["W_cdrag"] + D["W_bdrag"] + D["W_act"] + D["W_base"]
    err = np.linalg.norm(D["com"] - D["ref"], axis=1)
    print(f"   {fn}: {D['status']}, wall {D['wall']:.0f}s, max its {D['its'].max():.0f}, "
          f"peak T {D['peakT'].max():.0f} N, drone {D['peak_drone'].max():.0f} N, base {D['peak_base'].max():.0f} N, "
          f"max|E-E0-W| {np.abs(D['E'] - D['E'][0] - Wt).max():.2e} J (W_act {D['W_act'][-1]:.0f}, "
          f"W_base {D['W_base'][-1]:.0f}), track err max {err.max():.2f} m, orth {D['orth'].max():.1e}", flush=True)
    return D


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[1] == "damped", float(a[2]) if len(a) > 2 else 20.0, float(a[3]) if len(a) > 3 else 1e-4)
