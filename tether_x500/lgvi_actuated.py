"""
Actuated tethered X500: the LGVI of lgvi_tether.py (same Lagrangian, discrete gradient, damping and
drag) with two changes.

1. Moving base.  The guide-way node q_0 is no longer fixed: it follows a prescribed base trajectory,
   q_0(t_k) = p_b(t_k), so the discrete Lagrangian becomes time dependent through q_0 and
   dq_0 = p_b(t_{k+1}) - p_b(t_k).  The reel is locked (fixed 10 m tether).  The forced discrete
   Euler-Lagrange equation of q_0 is not solved; its residual is the constraint impulse that the
   base must supply, which gives the force the cable exerts on the base.
2. Actuated drone.  Four rotor thrusts (first-order motor lag) produce a collective thrust along
   -z_b at the centre of mass and a body torque.  They enter, like the drag, through the discrete
   Lagrange-d'Alembert principle with the force field held at the step midpoint.  The motor commands
   come from the PX4-style control stack in px4_control.py, which does not know about the tether.
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from lgvi import hat, cayley
from lgvi_cubic import hermite, GZ, GW
from lgvi_tether import make_model
from px4_control import PX4Params, make_controller

jax.config.update("jax_enable_x64", True)


def make_lgvi_act(P, case):
    N, h, mu, EA, L = P.N, P.h, P.mu, P.EA, P.L
    mdl = make_model(P)
    Ld, T_cont, at_mat = mdl["Ld"], mdl["T_cont"], mdl["at_material"]
    I3, z3 = jnp.eye(3), jnp.zeros(3)
    rho_c, Ab = jnp.array(P.rho_c), jnp.array(P.A_body)
    nX = 3 + 6 * N + 3
    Ca, rho_air, damping = P.Ca, P.rho_air, P.damping
    aidx_f = jnp.arange(N).astype(jnp.float64)
    base_p = case["base"]; base_v = jax.jacfwd(base_p)
    ref_p = case["ref"]; ref_v = jax.jacfwd(ref_p); ref_a = jax.jacfwd(ref_v)
    px = PX4Params(P.M); C = make_controller(px, h)

    def Ld_pert(gv, fv, eta, zeta, R, F):
        s, q, dv = gv; ds, dq, ddv = fv
        return Ld(s, q, dv, R @ (I3 + hat(eta)), ds, dq, ddv, F @ (I3 + hat(zeta)))

    def derivs(s, q, dv, R, ds, dq, ddv, F):
        return jax.grad(Ld_pert, argnums=(0, 1, 2, 3))((s, q, dv), (ds, dq, ddv), z3, z3, R, F)

    def snorm(v):
        return jnp.sqrt(jnp.sum(v * v, -1) + P.v_reg**2)

    def nc_fields(s, q, dv, R, ds, dq, ddv, c, act):
        """non-conservative force fields at the step midpoint: axial damper, cable drag, drone drag,
        rotor thrust and rotor torque.  act = (total thrust [N], body torque about the CoM [N m])"""
        Tt, tau_c = act
        sm = s + ds / 2
        lm = (L - sm) / N
        sbar = sm + (aidx_f[None, :] + GZ[:, None]) * lm
        r0, rp0 = at_mat(s, q, dv, sbar)
        r1, rp1 = at_mat(s + ds, q + dq, dv + ddv, sbar)
        eps0 = jnp.linalg.norm(rp0, axis=-1) - 1; eps1 = jnp.linalg.norm(rp1, axis=-1) - 1
        epsm = 0.5 * (eps0 + eps1)
        epsdot = (eps1 - eps0) / h
        Nel = EA * 0.5 * (epsm + jnp.sqrt(epsm * epsm + P.eps_w**2))
        if damping:
            x = EA * epsm + Ca * epsdot
            gate = 0.5 * (1.0 + jnp.tanh(epsm / P.eps_w))
            Ntot = gate * 0.5 * (x + jnp.sqrt(x * x + P.N_w**2))
        else:
            Ntot = Nel
        Nd = Ntot - Nel
        v = (r1 - r0) / h
        rpm = 0.5 * (rp0 + rp1)
        stretch = jnp.linalg.norm(rpm, axis=-1)
        et = rpm / stretch[..., None]
        vt = jnp.sum(v * et, -1)[..., None] * et
        vn = v - vt
        fdrag = -0.5 * rho_air * (P.Cn * P.D * snorm(vn)[..., None] * vn
                                  + P.Ct * jnp.pi * P.D * snorm(vt)[..., None] * vt) * stretch[..., None]
        wl = GW[:, None] * lm
        F = cayley(c)
        rc0 = q[N] + R @ rho_c; rc1 = q[N] + dq[N] + R @ F @ rho_c
        vc = (rc1 - rc0) / h
        Rm = R @ cayley(c / 2)
        vb = Rm.T @ vc
        Fb = Rm @ (-0.5 * rho_air * P.CD * snorm(vb) * Ab * vb)
        Om = 2 * c / h
        tau = -P.c_rot * (rho_air / 1.2) * snorm(Om) * Om
        fT = -Tt * Rm[:, 2]                                     # thrust along -z_b at the CoM
        powers = jnp.stack([jnp.sum(wl * (-Nd * epsdot)), jnp.sum(wl * jnp.sum(fdrag * v, -1)),
                            Fb @ vc + tau @ Om, fT @ vc + tau_c @ Om])
        fields = (sbar, wl, Nd, fdrag, Fb + fT, tau + tau_c)
        # axial force at the outermost Gauss points (2.3 cm from each end): base side, drone side
        ends = jnp.array([Ntot[0, 0], Ntot[-1, -1]])
        return fields, jnp.max(Ntot), jnp.max(epsm), jnp.min(epsm), powers, ends

    def gen_force(fields, s, q, dv, R):
        sbar, wl, Nd, fdrag, Fb, tau = fields

        def vw(s, q, dv, eta):
            Rp = R @ (I3 + hat(eta))
            r, rp = at_mat(s, q, dv, sbar)
            eps = jnp.linalg.norm(rp, axis=-1) - 1
            W = jnp.sum(wl * (-Nd * eps)) + jnp.sum(wl[..., None] * fdrag * r)
            return W + Fb @ (q[N] + Rp @ rho_c) + tau @ eta
        return jax.grad(vw, argnums=(0, 1, 2, 3))(s, q, dv, z3)

    def forces(s, q, dv, R, ds, dq, ddv, c, act):
        fields, Nmax, emax, emin, pw, ends = nc_fields(s, q, dv, R, ds, dq, ddv, c, act)
        Qm = gen_force(fields, s, q, dv, R)
        Qp = gen_force(fields, s + ds, q + dq, dv + ddv, R @ cayley(c))
        Fm = tuple(0.5 * h * x for x in Qm); Fp = tuple(0.5 * h * x for x in Qp)
        return Fm, Fp, (Nmax, emax, emin, pw, ends)

    def axf(s, q, dv, ds, dq, ddv):
        gs, gq, gd = mdl["ax_dgrad"](s, q, dv, s + ds, q + dq, dv + ddv)
        return -0.5 * h * gs, -0.5 * h * gq, -0.5 * h * gd

    def unpack(X, dq0):
        dd0 = X[0:3]; i = 3
        dq = jnp.concatenate([dq0[None], X[i:i + 3 * N].reshape(N, 3)]); i += 3 * N
        ddv = jnp.concatenate([dd0[None], X[i:i + 3 * N].reshape(N, 3)]); i += 3 * N
        return jnp.array(0.0), dq, ddv, X[i:i + 3]

    def full_residual(X, dq0, act, s, q, dv, R, Ps, Pq, Pd, Pr):
        ds, dq, ddv, c = unpack(X, dq0)
        F = cayley(c)
        (Gs, Gq, Gd), (Fs, Fq, Fd), nu, mu_ = derivs(s, q, dv, R, ds, dq, ddv, F)
        (Ms, Mq, Md, Mr), _, _ = forces(s, q, dv, R, ds, dq, ddv, c, act)
        As, Aq, Ad = axf(s, q, dv, ds, dq, ddv)
        rq = Pq + Gq - Fq + Mq + Aq
        rd_ = Pd + Gd - Fd + Md + Ad
        rr = Pr - F @ mu_ + nu + Mr
        return rq, rd_, rr

    def residual(X, dq0, act, *a):
        rq, rd_, rr = full_residual(X, dq0, act, *a)
        return jnp.concatenate([rd_[0], rq[1:].reshape(-1), rd_[1:].reshape(-1), rr])

    jac = jax.jacfwd(residual)
    from jax.scipy.linalg import lu_factor, lu_solve

    def newton(X0, LU, *a):
        def nrm(r):
            return jnp.sqrt(jnp.sum(r * r))

        def cond(cc):
            return (cc[2] > 1e-12) & (cc[3] < 60)

        def body(cc):
            X, r, _, it, lu, piv, nj = cc
            need = (it > 0) & ((it % 4 == 0) | (it >= P.full_after))
            lu, piv, nj = lax.cond(need, lambda: (*lu_factor(jac(X, *a)), nj + 1), lambda: (lu, piv, nj))
            dX = lu_solve((lu, piv), -r)
            n0 = nrm(r)

            def ls_cond(st):
                al, Xn, rn = st
                return (nrm(rn) > (1 - 1e-4 * al) * n0) & (al > 1.0 / 128) | ~jnp.all(jnp.isfinite(rn))

            def ls_body(st):
                al = st[0] * 0.5
                Xn = X + al * dX
                return al, Xn, residual(Xn, *a)
            X1 = X + dX
            al, Xn, rn = lax.while_loop(ls_cond, ls_body, (1.0, X1, residual(X1, *a)))
            return Xn, rn, jnp.max(jnp.abs(al * dX)), it + 1, lu, piv, nj
        r0 = residual(X0, *a)
        X, r, err, it, lu, piv, nj = lax.while_loop(cond, body, (X0, r0, 1.0, 0, LU[0], LU[1], 0))
        return X, it, err, (lu, piv), nj

    def step(carry, _):
        s, q, dv, R, Ps, Pq, Pd, Pr, X, W, pk, LU, k, cs, aux = carry
        t = k * h
        # flight stack: measure (CoM position, last-step body rate), update loops and motors
        rc = q[N] + R @ rho_c
        Om_meas = 2 * X[-3:] / h
        cs = C["update"](cs, k, rc, R, Om_meas, (ref_p(t), ref_v(t), ref_a(t)))
        act = C["wrench"](cs["T_mot"])
        # prescribed base
        pb1 = base_p(t + h)
        dq0 = pb1 - q[0]
        args = (dq0, act, s, q, dv, R, Ps, Pq, Pd, Pr)
        LU = lax.cond(k % 20 == 0, lambda: lu_factor(jac(X, *args)), lambda: LU)
        X, it, err, LU, nj = newton(X, LU, *args)
        rq, _, _ = full_residual(X, *args)
        f_base = rq[0] / h                                      # force of the cable on the base
        ds, dq, ddv, c = unpack(X, dq0)
        F = cayley(c)
        _, (Fs, Fq, Fd), nu, mu_ = derivs(s, q, dv, R, ds, dq, ddv, F)
        _, (Ps_, Pq_, Pd_, Pr_), (Nmax, emax, emin, pw, ends) = forces(s, q, dv, R, ds, dq, ddv, c, act)
        As, Aq, Ad = axf(s, q, dv, ds, dq, ddv)
        Ps_, Pq_, Pd_ = Ps_ + As, Pq_ + Aq, Pd_ + Ad
        if not damping:
            sm = s; lm = (L - sm) / N
            sbar = sm + (aidx_f[None, :] + GZ[:, None]) * lm
            _, rp0 = at_mat(s, q, dv, sbar); _, rp1 = at_mat(s, q + dq, dv + ddv, sbar)
            epsm = 0.5 * (jnp.linalg.norm(rp0, axis=-1) + jnp.linalg.norm(rp1, axis=-1)) - 1
            Nmax, emax, emin = EA * jnp.max(jnp.maximum(epsm, 0)), jnp.max(epsm), jnp.min(epsm)
        N_base, N_drone = ends[0], ends[1]
        w_base = -rq[0] @ base_v(t)                             # power of the base on the cable x h
        W = W + jnp.concatenate([pw * h, jnp.atleast_1d(w_base)])
        Fb_mag = jnp.linalg.norm(f_base)
        pk = jnp.array([jnp.maximum(pk[0], Nmax), jnp.maximum(pk[1], emax), jnp.minimum(pk[2], emin),
                        jnp.maximum(pk[3], it), jnp.maximum(pk[4], err), jnp.maximum(pk[5], N_drone),
                        jnp.maximum(pk[6], N_base), jnp.maximum(pk[7], Fb_mag), jnp.maximum(pk[8], cs["sat"])])
        aux = jnp.concatenate([f_base, jnp.array([N_drone, N_base])])
        q_new = (q + dq).at[0].set(pb1)
        return (s, q_new, dv + ddv, R @ F, Fs + Ps_, Fq + Pq_, Fd + Pd_, mu_ + Pr_, X, W, pk, LU,
                k + 1, cs, aux), None

    def momentum(s, q, dv, R, sd, qd, ddv, Om):
        return jax.grad(T_cont, argnums=(4, 5, 6, 7))(s, q, dv, R, sd, qd, ddv, Om)

    def velocities(t, s, q, dv, R, Pq, Pd, Pr):
        """continuous velocities from the discrete momenta; base velocity is prescribed"""
        vb = base_v(t)

        def unpackv(v):
            qd = jnp.concatenate([vb[None], v[3:3 + 3 * N].reshape(N, 3)])
            ddv = jnp.concatenate([v[0:3][None], v[3 + 3 * N:3 + 6 * N].reshape(N, 3)])
            return qd, ddv, v[3 + 6 * N:]

        def pvec(v):
            _, pq, pd, pr = momentum(s, q, dv, R, jnp.array(0.0), *unpackv(v))
            return jnp.concatenate([pd[0], pq[1:].reshape(-1), pd[1:].reshape(-1), pr])
        nv = 3 + 6 * N + 3
        A = jax.jacfwd(pvec)(jnp.zeros(nv))
        p = jnp.concatenate([Pd[0], Pq[1:].reshape(-1), Pd[1:].reshape(-1), Pr])
        v = jnp.linalg.solve(A, p - pvec(jnp.zeros(nv)))
        return unpackv(v)

    return dict(step=step, momentum=momentum, velocities=jax.jit(velocities), nX=nX, model=mdl, C=C, px=px,
                base_p=base_p, base_v=base_v, ref_p=ref_p, ref_v=ref_v)


def simulate_act(P, case, T, save_dt=0.01, verbose=True):
    lg = make_lgvi_act(P, case)
    s0 = jnp.array(P.L - 10.0)
    q0, d0, R0 = jnp.array(case["q0"]), jnp.array(case["d0"]), jnp.array(case["R0"])
    qd0 = jnp.zeros_like(q0).at[0].set(lg["base_v"](0.0))
    _, Pq, Pd, Pr = lg["momentum"](s0, q0, d0, R0, jnp.array(0.0), qd0, jnp.zeros_like(d0), jnp.zeros(3))
    Ps = jnp.array(0.0)
    pk0 = jnp.array([0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    nX = lg["nX"]
    LU0 = (jnp.eye(nX), jnp.arange(nX, dtype=jnp.int32))
    cs = lg["C"]["init_state"](q0[-1] + R0 @ jnp.array(P.rho_c), R0)
    carry = (s0, q0, d0, R0, Ps, Pq, Pd, Pr, jnp.zeros(nX), jnp.zeros(5), pk0, LU0, jnp.array(0), cs, jnp.zeros(5))
    se = max(1, int(round(save_dt / P.h)))
    nchunks = int(round(T / P.h)) // se

    @jax.jit
    def chunk(c):
        c = c[:10] + (pk0,) + c[11:]
        c, _ = lax.scan(lg["step"], c, None, length=se)
        return c

    keys = ["t", "q", "dv", "R", "Pq", "Pd", "Pr", "W", "peak", "aux", "T_mot", "u", "torque", "thr", "R_sp",
            "rate_sp", "vel_int", "acc_sp"]
    out = {k: [] for k in keys}

    def rec(t, c):
        cs = c[13]
        vals = [t, c[1], c[2], c[3], c[5], c[6], c[7], c[9], c[10], c[14], cs["T_mot"], cs["u"], cs["torque"],
                cs["thr"], cs["R_sp"], cs["rate_sp"], cs["vel_int"], cs["acc_sp"]]
        for k, v in zip(keys, vals):
            out[k].append(np.asarray(v))
    rec(0.0, carry)
    t0 = time.time(); status = "completed"
    for i in range(nchunks):
        carry = chunk(carry)
        rec((i + 1) * se * P.h, carry)
        if not np.all(np.isfinite(np.asarray(carry[1]))):
            status = "non-finite state"; print("  non-finite state, stopping"); break
        if verbose and (i + 1) % max(1, nchunks // 40) == 0:
            pk = np.asarray(carry[10])
            print(f"  t={(i+1)*se*P.h:6.2f} Tpk={pk[0]:8.1f}N drone={pk[5]:7.1f} base={pk[7]:7.1f} its={int(pk[3])} "
                  f"err={pk[4]:.1e} ({time.time()-t0:.0f}s)", flush=True)
    res = {k: np.array(v) for k, v in out.items()}
    res["wall"] = time.time() - t0; res["status"] = status
    res["lgvi"] = lg
    return res
