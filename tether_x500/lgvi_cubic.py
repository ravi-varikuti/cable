"""
Extension of the Lee-Leok-McClamroch string pendulum LGVI to
  * cubic Hermite (C1) finite elements on the deployed string
  * bending stiffness EI (Euler-Bernoulli / Kirchhoff, exact curvature)
  * stiff axial elasticity (default EA = 1e5 N)

Node a carries a position q_a and a tangent d_a = dr/ds_bar (unstretched arc length),
so the string is C1 and its curvature is well defined inside every element.
Element a (0-based), local coordinate zeta in [0,1], unstretched length l = (L - s_p)/N:

    r(zeta) = H00 q_a + l H10 d_a + H01 q_{a+1} + l H11 d_{a+1}

Strain eps = |r'| - 1, curvature kappa = |r' x r''| / |r'|^3, with ()' = d/ds_bar.
All string integrals use 5-point Gauss quadrature per element.

Boundary conditions
  * guide way: q_0 = r_p = 0 (fixed); d_0 free -> pinned exit, no bending moment.
    The strain just outside the guide way is |d_0| - 1 (enters the Carnot term).
  * body: q_N is the attachment point (pin, as in the paper); d_N free.
  * reel: string wound on the drum has curvature 1/d -> extra 0.5 EI (s_p - b)/d^2.

Configuration g = (s_p; q_0..q_N; d_0..d_N; R), relative update f = (ds; dq; dd; F), g_{k+1} = g_k f_k.

Time quadrature of the discrete Lagrangian:
  quad = "trapezoid": L_d = h T - h/2 V(g_k) - h/2 V(g_k f_k)   (the paper's choice, eq. 34)
  quad = "midpoint":  elastic + bending energy evaluated at the midpoint configuration,
                      gravity still trapezoidal.  Still a variational (symplectic) Lie group
                      integrator, but unconditionally stable for the stiff linear modes, so
                      h need not resolve the 2000 m/s axial waves.
"""
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
from lgvi import hat, cayley

jax.config.update("jax_enable_x64", True)
e3 = jnp.array([0.0, 0.0, 1.0])

# 5-point Gauss-Legendre on [0, 1]
_x, _w = np.polynomial.legendre.leggauss(5)
GZ = jnp.array((_x + 1) / 2)
GW = jnp.array(_w / 2)


def hermite(z):
    H = jnp.stack([2 * z**3 - 3 * z**2 + 1, z**3 - 2 * z**2 + z, -2 * z**3 + 3 * z**2, z**3 - z**2], -1)
    dH = jnp.stack([6 * z**2 - 6 * z, 3 * z**2 - 4 * z + 1, -6 * z**2 + 6 * z, 3 * z**2 - 2 * z], -1)
    ddH = jnp.stack([12 * z - 6, 6 * z - 4, -12 * z + 6, 6 * z - 2], -1)
    return H, dH, ddH


GH, GdH, GddH = hermite(GZ)   # (G,4)


class ParamsC:
    def __init__(self, N=10, h=5e-4, EA=1e5, EI=None, quad="midpoint"):
        self.N, self.h, self.g = N, h, 9.81
        self.b, self.d, self.kd = 0.5, 0.5, 1.0
        self.mu, self.EA, self.L = 0.025, EA, 100.0
        # EI: solid circular section with the same mu and EA.  Density 1150 kg/m^3
        # (polymer cable): A = mu/rho, r^2 = A/pi, EI = E pi r^4/4 = EA r^2 / 4.
        rho_mat = 1150.0
        A = self.mu / rho_mat
        self.radius = np.sqrt(A / np.pi)
        self.EI = EA * self.radius**2 / 4 if EI is None else EI
        self.quad = quad
        self.M = 0.1
        self.rho_c = np.array([0.3, 0.2, 0.4])
        a_, b_, H_ = 0.5, 0.4, 0.8
        Jcm = self.M * np.diag([b_**2 / 4 + H_**2 / 12, a_**2 / 4 + H_**2 / 12, (a_**2 + b_**2) / 4])
        rc = self.rho_c
        self.J = Jcm + self.M * (rc @ rc * np.eye(3) - np.outer(rc, rc))
        self.Jd = 0.5 * np.trace(self.J) * np.eye(3) - self.J
        self.rd = np.array([-self.d, 0.0, -self.b])


def make_model(P):
    N, g, mu, EA, EI, L, M, kd, b, d = P.N, P.g, P.mu, P.EA, P.EI, P.L, P.M, P.kd, P.b, P.d
    rho_c, J, rd = jnp.array(P.rho_c), jnp.array(P.J), jnp.array(P.rd)
    aidx = jnp.arange(N)

    def interp(Hm, q, dv, l):
        """Hm: (G,4) -> (G,N,3)"""
        return (Hm[:, 0, None, None] * q[None, :-1] + l * Hm[:, 1, None, None] * dv[None, :-1]
                + Hm[:, 2, None, None] * q[None, 1:] + l * Hm[:, 3, None, None] * dv[None, 1:])

    def geom(s, q, dv):
        l = (L - s) / N
        r = interp(GH, q, dv, l)
        rp = interp(GdH, q, dv, l) / l
        rpp = interp(GddH, q, dv, l) / l**2
        return l, r, rp, rpp

    def strain_curv(rp, rpp):
        n = jnp.linalg.norm(rp, axis=-1)
        kap = jnp.linalg.norm(jnp.cross(rp, rpp), axis=-1) / n**3
        return n - 1.0, kap

    def T_string(s, q, dv, sd, qd, ddv):
        l = (L - s) / N
        ldot = -sd / N
        rt = interp(GH, qd, ddv, l) + ldot * (GH[:, 1, None, None] * dv[None, :-1] + GH[:, 3, None, None] * dv[None, 1:])
        rz = interp(GdH, q, dv, l)
        zdot = -(1.0 - (aidx[None, :] + GZ[:, None]) / N) * sd / l       # (G,N)
        v = rt + rz * zdot[..., None]
        return jnp.sum(GW[:, None] * l * 0.5 * mu * jnp.sum(v * v, -1))

    def V_parts(s, q, dv, R):
        l, r, rp, rpp = geom(s, q, dv)
        n2 = jnp.sum(rp * rp, -1)
        eps = jnp.sqrt(n2) - 1.0
        c = jnp.cross(rp, rpp)
        kap2 = jnp.sum(c * c, -1) / n2**3          # smooth at kappa = 0 (no sqrt)
        Vreel = -mu * g * ((s - b) * rd[2] + d**2 * (jnp.cos((s - b) / d) - 1.0)) + 0.5 * EI * (s - b) / d**2
        Vg_s = jnp.sum(GW[:, None] * l * (-mu * g * r[..., 2]))
        Vax = jnp.sum(GW[:, None] * l * 0.5 * EA * eps**2)
        Vbend = jnp.sum(GW[:, None] * l * 0.5 * EI * kap2)
        Vb = -M * g * (q[N, 2] + (R @ rho_c)[2])
        return Vreel, Vg_s, Vax, Vbend, Vb

    def V_grav(s, q, dv, R):
        Vr, Vg, Va, Vbd, Vb = V_parts(s, q, dv, R)
        return Vr + Vg + Vb

    def V_el(s, q, dv):
        _, _, Va, Vbd, _ = V_parts(s, q, dv, jnp.eye(3))
        return Va + Vbd

    def T_body(qdN, R, Om):
        return 0.5 * M * qdN @ qdN + 0.5 * Om @ J @ Om + M * qdN @ (R @ jnp.cross(Om, rho_c))

    def T_cont(s, q, dv, R, sd, qd, ddv, Om):
        return 0.5 * (mu * s + kd) * sd**2 + T_string(s, q, dv, sd, qd, ddv) + T_body(qd[N], R, Om)

    def T_parts(s, q, dv, R, sd, qd, ddv, Om):
        return (0.5 * (mu * s + kd) * sd**2, T_string(s, q, dv, sd, qd, ddv),
                T_body(qd[N], R, Om) - 0.5 * Om @ J @ Om, 0.5 * Om @ J @ Om)

    Jd = jnp.array(P.Jd); I3 = jnp.eye(3); h = P.h

    def Ld(s, q, dv, R, ds, dq, ddv, F):
        Tr = (mu * s + kd) * ds**2 / (2 * h**2)
        Ts = T_string(s, q, dv, ds / h, dq / h, ddv / h)
        Tb = (M / (2 * h**2) * dq[N] @ dq[N] + jnp.trace((I3 - F) @ Jd) / h**2
              + M / h**2 * dq[N] @ (R @ (F - I3) @ rho_c))
        T = Tr + Ts + Tb
        Vg = 0.5 * (V_grav(s, q, dv, R) + V_grav(s + ds, q + dq, dv + ddv, R @ F))
        if P.quad == "midpoint":
            Ve = V_el(s + ds / 2, q + dq / 2, dv + ddv / 2)
        else:
            Ve = 0.5 * (V_el(s, q, dv) + V_el(s + ds, q + dq, dv + ddv))
        return h * (T - Vg - Ve)

    def curve(s, q, dv, m=6):
        """sample the deployed curve: positions, strain, curvature at m points per element"""
        l = (L - s) / N
        z = jnp.linspace(0, 1, m + 1)[:-1]
        H, dH, ddH = hermite(z)
        r = interp(H, q, dv, l); rp = interp(dH, q, dv, l) / l; rpp = interp(ddH, q, dv, l) / l**2
        eps, kap = strain_curv(rp, rpp)
        r = jnp.concatenate([jnp.transpose(r, (1, 0, 2)).reshape(-1, 3), q[-1:]], 0)
        eps = jnp.concatenate([eps.T.reshape(-1), (jnp.linalg.norm(dv[-1:], axis=-1) - 1)])
        rpN = dv[-1]; rppN = interp(hermite(jnp.array([1.0]))[2], q, dv, l)[0, -1] / l**2
        kN = jnp.linalg.norm(jnp.cross(rpN, rppN)) / jnp.linalg.norm(rpN)**3
        kap = jnp.concatenate([kap.T.reshape(-1), kN[None]])
        return r, eps, kap

    def stretched_length(s, q, dv):
        l, r, rp, rpp = geom(s, q, dv)
        return jnp.sum(GW[:, None] * l * jnp.linalg.norm(rp, axis=-1))

    return dict(Ld=Ld, V_parts=V_parts, T_cont=T_cont, T_parts=T_parts, curve=curve,
                stretched_length=stretched_length)


def make_lgvi(P, reel_free, u_ctrl=0.0):
    N, h, mu, EA, d = P.N, P.h, P.mu, P.EA, P.d
    mdl = make_model(P)
    Ld, T_cont = mdl["Ld"], mdl["T_cont"]
    I3 = jnp.eye(3); z3 = jnp.zeros(3)
    u_d = h * u_ctrl / d
    nX = (1 if reel_free else 0) + 3 + 6 * N + 3

    def Ld_pert(gv, fv, eta, zeta, R, F):
        s, q, dv = gv; ds, dq, ddv = fv
        return Ld(s, q, dv, R @ (I3 + hat(eta)), ds, dq, ddv, F @ (I3 + hat(zeta)))

    def derivs(s, q, dv, R, ds, dq, ddv, F):
        return jax.grad(Ld_pert, argnums=(0, 1, 2, 3))((s, q, dv), (ds, dq, ddv), z3, z3, R, F)

    def carnot(dv, ds):
        epsp = jnp.linalg.norm(dv[0]) - 1.0
        return -h * 0.5 * (mu * ds**2 / h**2 + EA) * epsp**2

    def pack(xs, x0d, xq, xd, xr):
        parts = ([jnp.atleast_1d(xs)] if reel_free else []) + [x0d, xq[1:].reshape(-1), xd[1:].reshape(-1), xr]
        return jnp.concatenate(parts)

    def unpack(X):
        i = 0
        if reel_free:
            ds = X[0]; i = 1
        else:
            ds = jnp.array(0.0)
        dd0 = X[i:i + 3]; i += 3
        dq = jnp.concatenate([jnp.zeros((1, 3)), X[i:i + 3 * N].reshape(N, 3)]); i += 3 * N
        ddv = jnp.concatenate([dd0[None], X[i:i + 3 * N].reshape(N, 3)]); i += 3 * N
        return ds, dq, ddv, X[i:i + 3]

    def residual(X, s, q, dv, R, Ps, Pq, Pd, Pr):
        ds, dq, ddv, c = unpack(X)
        F = cayley(c)
        (Gs, Gq, Gd), (Fs, Fq, Fd), nu, mu_ = derivs(s, q, dv, R, ds, dq, ddv, F)
        rs = Ps + Gs - Fs + carnot(dv, ds) + u_d
        rq = Pq + Gq - Fq
        rd_ = Pd + Gd - Fd
        rr = Pr - F @ mu_ + nu
        return pack(rs, rd_[0], rq, rd_, rr)

    jac = jax.jacfwd(residual)

    def newton(X0, *a):
        def cond(c):
            return (c[1] > 1e-13) & (c[2] < 40)

        def body(c):
            X, _, it = c
            dX = jnp.linalg.solve(jac(X, *a), -residual(X, *a))
            return X + dX, jnp.max(jnp.abs(dX)), it + 1
        X, err, it = lax.while_loop(cond, body, (X0, 1.0, 0))
        return X, it

    def step(carry, _):
        s, q, dv, R, Ps, Pq, Pd, Pr, X, W = carry
        X, it = newton(X, s, q, dv, R, Ps, Pq, Pd, Pr)
        ds, dq, ddv, c = unpack(X)
        F = cayley(c)
        _, (Fs, Fq, Fd), nu, mu_ = derivs(s, q, dv, R, ds, dq, ddv, F)
        if reel_free:
            W = W + (carnot(dv, ds) + u_d) * ds / h
        return (s + ds, q + dq, dv + ddv, R @ F, Fs, Fq, Fd, mu_, X, W), it

    def momentum(s, q, dv, R, sd, qd, ddv, Om):
        return jax.grad(T_cont, argnums=(4, 5, 6, 7))(s, q, dv, R, sd, qd, ddv, Om)

    def velocities(s, q, dv, R, Ps, Pq, Pd, Pr):
        nv = 1 + 3 + 6 * N + 3

        def unpackv(v):
            sd = v[0]
            dd0 = v[1:4]
            qd = jnp.concatenate([jnp.zeros((1, 3)), v[4:4 + 3 * N].reshape(N, 3)])
            ddv = jnp.concatenate([dd0[None], v[4 + 3 * N:4 + 6 * N].reshape(N, 3)])
            return sd, qd, ddv, v[4 + 6 * N:]

        def pvec(v):
            ps, pq, pd, pr = momentum(s, q, dv, R, *unpackv(v))
            return jnp.concatenate([jnp.atleast_1d(ps), pd[0], pq[1:].reshape(-1), pd[1:].reshape(-1), pr])
        A = jax.jacfwd(pvec)(jnp.zeros(nv))
        p = jnp.concatenate([jnp.atleast_1d(Ps), Pd[0], Pq[1:].reshape(-1), Pd[1:].reshape(-1), Pr])
        if reel_free:
            v = jnp.linalg.solve(A, p)
        else:
            v = jnp.concatenate([jnp.zeros(1), jnp.linalg.solve(A[1:, 1:], p[1:])])
        return unpackv(v)

    return dict(step=step, momentum=momentum, velocities=jax.jit(velocities), nX=nX, model=mdl)


def omega_max(P, s, q, dv, R, fixed_s=True):
    """highest linearised natural frequency of the string + body at a configuration (rad/s)"""
    mdl = make_model(P)
    N = P.N

    def unpackx(x):
        dq = jnp.concatenate([jnp.zeros((1, 3)), x[3:3 + 3 * N].reshape(N, 3)])
        ddv = jnp.concatenate([x[:3][None], x[3 + 3 * N:].reshape(N, 3)])
        return dq, ddv
    nx = 3 + 6 * N

    def V(x):
        dq, ddv = unpackx(x)
        return sum(mdl["V_parts"](s, q + dq, dv + ddv, R))

    def T(v):
        dq, ddv = unpackx(v)
        return mdl["T_cont"](s, q, dv, R, 0.0, dq, ddv, jnp.zeros(3))
    K = jax.hessian(V)(jnp.zeros(nx))
    Mm = jax.hessian(T)(jnp.zeros(nx))
    import scipy.linalg
    w2 = scipy.linalg.eigh(np.asarray(K), np.asarray(Mm), eigvals_only=True)
    return float(np.sqrt(np.max(w2)))


def simulate(P, case, T, save_every, verbose=True):
    lg = make_lgvi(P, case["reel_free"], case.get("u", 0.0))
    s0 = jnp.array(case["s0"], dtype=jnp.float64)
    q0, d0, R0 = jnp.array(case["q0"]), jnp.array(case["d0"]), jnp.array(case["R0"])
    Ps, Pq, Pd, Pr = lg["momentum"](s0, q0, d0, R0, jnp.array(0.0), jnp.array(case["qd0"]),
                                    jnp.zeros_like(d0), jnp.array(case["Om0"]))
    carry = (s0, q0, d0, R0, Ps, Pq, Pd, Pr, jnp.zeros(lg["nX"]), jnp.array(0.0))
    nchunks = int(round(T / P.h)) // save_every

    @jax.jit
    def chunk(c):
        c, its = lax.scan(lg["step"], c, None, length=save_every)
        return c, jnp.max(its)

    keys = ["t", "s", "q", "dv", "R", "Ps", "Pq", "Pd", "Pr", "W", "its"]
    out = {k: [] for k in keys}

    def rec(t, c, it):
        for k, v in zip(keys, [t, *c[:8], c[9], it]):
            out[k].append(np.asarray(v))
    rec(0.0, carry, 0)
    import time
    t0 = time.time()
    for i in range(nchunks):
        carry, it = chunk(carry)
        rec((i + 1) * save_every * P.h, carry, it)
        if not np.all(np.isfinite(np.asarray(carry[1]))):
            print("  non-finite state, stopping"); break
        if verbose and (i + 1) % max(1, nchunks // 10) == 0:
            print(f"  t={(i+1)*save_every*P.h:6.2f} s_p={float(carry[0]):8.4f} its={int(it)} ({time.time()-t0:.0f}s)", flush=True)
    res = {k: np.array(v) for k, v in out.items()}
    res["wall"] = time.time() - t0
    res["lgvi"] = lg
    return res
