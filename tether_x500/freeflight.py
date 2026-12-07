"""Free-flying X500 (no tether) under the PX4-style control stack: rigid body, semi-implicit
Lie-group Euler at the integrator step h.  Used to check the controller and as the tether-free
baseline for the tracking error.   usage: python3 freeflight.py [case ...]"""
import sys, os
import numpy as np
import jax, jax.numpy as jnp
from jax import lax
from lgvi import hat
from lgvi_tether import x500_inertia
from px4_control import PX4Params, make_controller

jax.config.update("jax_enable_x64", True)


def expm_so3(w):
    th = jnp.sqrt(w @ w + 1e-30); K = hat(w / th)
    return jnp.eye(3) + jnp.sin(th) * K + (1 - jnp.cos(th)) * K @ K


def simulate_free(ref_fn, T, h=1e-4, save_dt=0.01, pos0=None):
    M, Jcm, _ = x500_inertia(); Jcm = jnp.array(Jcm); Ji = jnp.linalg.inv(Jcm)
    p = PX4Params(M); C = make_controller(p, h)
    refv = jax.jacfwd(ref_fn); refa = jax.jacfwd(refv)
    x0 = ref_fn(0.0) if pos0 is None else jnp.asarray(pos0)
    cs = C["init_state"](x0, jnp.eye(3))
    e3 = jnp.array([0.0, 0.0, 1.0])

    def step(c, _):
        x, v, R, Om, cs, k = c
        t = k * h
        cs = C["update"](cs, k, x, R, Om, (ref_fn(t), refv(t), refa(t)))
        Tt, tau = C["wrench"](cs["T_mot"])
        a = 9.81 * e3 - Tt / M * R @ e3
        Om = Om + h * Ji @ (tau - jnp.cross(Om, Jcm @ Om))
        R = R @ expm_so3(h * Om)
        v = v + h * a
        x = x + h * v
        return (x, v, R, Om, cs, k + 1), None
    se = int(round(save_dt / h)); n = int(round(T / save_dt))

    @jax.jit
    def chunk(c):
        return lax.scan(step, c, None, length=se)[0]
    c = (x0, jnp.zeros(3), jnp.eye(3), jnp.zeros(3), cs, jnp.array(0))
    out = dict(t=[0.0], x=[np.asarray(x0)], R=[np.eye(3)], T=[np.asarray(cs["T_mot"])], ref=[np.asarray(ref_fn(0.0))])
    for i in range(n):
        c = chunk(c)
        t = (i + 1) * save_dt
        out["t"].append(t); out["x"].append(np.asarray(c[0])); out["R"].append(np.asarray(c[2]))
        out["T"].append(np.asarray(c[4]["T_mot"])); out["ref"].append(np.asarray(ref_fn(t)))
    return {k: np.array(v) for k, v in out.items()}


if __name__ == "__main__":
    def step_ref(t):
        s = jnp.where(t > 1.0, 1.0, 0.0)
        return jnp.array([2.0 * s, -1.0 * s, -5.0 - 1.0 * s])

    def circ(t):
        w = 0.8
        return jnp.array([3 * jnp.cos(w * t) - 3, 3 * jnp.sin(w * t), -5.0])
    for name, f in [("step", step_ref), ("circle", circ)]:
        r = simulate_free(f, 10.0)
        e = r["x"] - r["ref"]
        tilt = np.degrees(np.arccos(np.clip(r["R"][:, 2, 2], -1, 1)))
        i5 = r["t"] > 5
        print(name, "final err", np.round(e[-1], 4), "rms err t>5", np.sqrt((e[i5] ** 2).sum(1).mean()).round(4),
              "max tilt", tilt.max().round(1), "motor min/max", r["T"].min().round(2), r["T"].max().round(2))
        if name == "step":
            for tt in [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
                i = np.argmin(abs(r["t"] - tt)); print("   t", tt, np.round(r["x"][i], 3))
