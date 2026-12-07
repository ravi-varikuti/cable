"""
Lie group variational integrator (LGVI) for a 3D elastic string pendulum
attached to a rigid body and an inertially fixed reel mechanism.

Implementation of:
  T. Lee, M. Leok, N.H. McClamroch, "Computational dynamics of a 3D elastic
  string pendulum attached to a rigid body and an inertially fixed reel
  mechanism", Nonlinear Dynamics 64:97-115 (2011).

Configuration  g_k = (s_pk ; q_k,1..q_k,N+1 ; R_k)  in  G = R x (R^3)^(N+1) x SO(3)
Relative update f_k = (ds_k ; dq_k,1..dq_k,N+1 ; F_k),  g_{k+1} = g_k f_k   (eq. 28)

The discrete Lagrangian (eq. 34) is built from the finite-element kinetic
energy (29)-(31) and potential (33).  Rather than transcribing the long
hand-derived appendix expressions (46)-(50), the discrete Euler-Lagrange
equations (35)-(36) are formed by automatic differentiation of L_d, using
left-trivialized derivatives on SO(3).  F_k is parameterised by the Cayley
transform (52) and the implicit equations are solved by Newton iteration,
exactly as in Sect. 3.3.  The Carnot energy-loss term (37) and the control
moment (38) enter as discrete forcing on s_p.

Indices are 0-based in code: q[0] is the guide-way node (paper's q_1 == 0),
q[N] is the rigid-body attachment node (paper's q_{N+1}).
"""
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

jax.config.update("jax_enable_x64", True)

e1 = jnp.array([1.0, 0.0, 0.0])
e2 = jnp.array([0.0, 1.0, 0.0])
e3 = jnp.array([0.0, 0.0, 1.0])   # gravity direction (points down)


def hat(x):
    return jnp.array([[0.0, -x[2], x[1]],
                      [x[2], 0.0, -x[0]],
                      [-x[1], x[0], 0.0]])


def vee(X):
    return jnp.array([X[2, 1], X[0, 2], X[1, 0]])


def cayley(c):
    I = jnp.eye(3)
    C = hat(c)
    return (I + C) @ jnp.linalg.inv(I - C)


# ----------------------------------------------------------------------------
# Physical parameters (Sect. 4)
# ----------------------------------------------------------------------------
class Params:
    def __init__(self, N=20, h=0.0005):
        self.N = N
        self.h = h
        self.g = 9.81
        # reel
        self.b = 0.5
        self.d = 0.5
        self.kd = 1.0
        # rubber string
        self.mu = 0.025
        self.EA = 40.0
        self.L = 100.0
        # rigid body: elliptic cylinder, semi-axes 0.5 x 0.4, height 0.8
        self.M = 0.1
        self.rho_c = np.array([0.3, 0.2, 0.4])
        self.cyl = (0.5, 0.4, 0.8)
        A, B, H = self.cyl
        Jcm = self.M * np.diag([B**2 / 4 + H**2 / 12,
                                A**2 / 4 + H**2 / 12,
                                (A**2 + B**2) / 4])
        rc = self.rho_c
        # inertia about the attachment point (body-frame origin): J = -int rho^2 dm
        self.J = Jcm + self.M * (rc @ rc * np.eye(3) - np.outer(rc, rc))
        self.Jd = 0.5 * np.trace(self.J) * np.eye(3) - self.J   # nonstandard inertia
        # geometry: guide-way entrance at origin, drum axis r_d
        self.rp = np.zeros(3)
        self.rd = np.array([-self.d, 0.0, -self.b])


def make_model(P: Params):
    N, h, g = P.N, P.h, P.g
    mu, EA, L, M, kd, b, d = P.mu, P.EA, P.L, P.M, P.kd, P.b, P.d
    rho_c = jnp.array(P.rho_c)
    J = jnp.array(P.J)
    Jd = jnp.array(P.Jd)
    rp = jnp.array(P.rp)
    rd = jnp.array(P.rd)
    I3 = jnp.eye(3)
    a_idx = jnp.arange(N)

    # ---------------- energies ----------------
    def element_vel(s, q, sd, qd):
        """End-point velocities of each element (linear in zeta), incl. the
        convective term due to the change of the unstretched length."""
        l = (L - s) / N
        w = (q[:-1] - q[1:]) / l * sd                         # (N,3)
        v0 = qd[:-1] + (1.0 - a_idx / N)[:, None] * w
        v1 = qd[1:] + (1.0 - (a_idx + 1) / N)[:, None] * w
        return l, v0, v1

    def T_string(s, q, sd, qd):
        l, v0, v1 = element_vel(s, q, sd, qd)
        return jnp.sum(mu * l / 6.0 * (jnp.sum(v0 * v0, 1) + jnp.sum(v0 * v1, 1) + jnp.sum(v1 * v1, 1)))

    def V_parts(s, q, R):
        l = (L - s) / N
        Vr = -mu * g * ((s - b) * rd[2] + d**2 * (jnp.cos((s - b) / d) - 1.0))
        Vg_s = jnp.sum(-0.5 * mu * g * l * (2 * rp[2] + q[:-1, 2] + q[1:, 2]))
        ln = jnp.linalg.norm(q[1:] - q[:-1], axis=1)
        Ve = jnp.sum(0.5 * EA / l * (ln - l) ** 2)
        Vb = -M * g * (q[N, 2] + rp[2] + (R @ rho_c)[2])
        return Vr, Vg_s, Ve, Vb

    def V(s, q, R):
        return sum(V_parts(s, q, R))

    # discrete kinetic energy (29)-(31) -- velocities replaced by increments/h
    def T_disc(s, q, R, ds, dq, F):
        Tr = (mu * s + kd) * ds**2 / (2 * h**2)
        Ts = T_string(s, q, ds, dq) / h**2
        Tb = (M / (2 * h**2) * dq[N] @ dq[N]
              + jnp.trace((I3 - F) @ Jd) / h**2
              + M / h**2 * dq[N] @ (R @ (F - I3) @ rho_c))
        return Tr + Ts + Tb

    # discrete Lagrangian (34)
    def Ld(s, q, R, ds, dq, F):
        return h * T_disc(s, q, R, ds, dq, F) - 0.5 * h * V(s, q, R) \
            - 0.5 * h * V(s + ds, q + dq, R @ F)

    # continuous kinetic energy (2)-(4) for Legendre transform / diagnostics
    def T_cont(s, q, R, sd, qd, Om):
        Tr = 0.5 * (mu * s + kd) * sd**2
        Ts = T_string(s, q, sd, qd)
        Tb = 0.5 * M * qd[N] @ qd[N] + 0.5 * Om @ J @ Om + M * qd[N] @ (R @ jnp.cross(Om, rho_c))
        return Tr + Ts + Tb

    def T_parts(s, q, R, sd, qd, Om):
        Tr = 0.5 * (mu * s + kd) * sd**2
        Ts = T_string(s, q, sd, qd)
        Tb_tr = 0.5 * M * qd[N] @ qd[N] + M * qd[N] @ (R @ jnp.cross(Om, rho_c))
        Trot = 0.5 * Om @ J @ Om
        return Tr, Ts, Tb_tr, Trot

    return dict(Ld=Ld, V=V, V_parts=V_parts, T_cont=T_cont, T_parts=T_parts,
                T_disc=T_disc, element_vel=element_vel)


# ----------------------------------------------------------------------------
# LGVI stepper
# ----------------------------------------------------------------------------
def make_lgvi(P: Params, reel_free: bool, u_ctrl: float = 0.0, carnot: bool = True):
    N, h, mu, EA, L, d = P.N, P.h, P.mu, P.EA, P.L, P.d
    mdl = make_model(P)
    Ld, T_cont = mdl["Ld"], mdl["T_cont"]
    I3 = jnp.eye(3)

    # --- derivatives of L_d (left-trivialized on SO(3)) ---
    def Ld_pert(gv, fv, eta, zeta, R, F):
        s, q = gv
        ds, dq = fv
        return Ld(s, q, R @ (I3 + hat(eta)), ds, dq, F @ (I3 + hat(zeta)))

    z3 = jnp.zeros(3)

    def DgDf(s, q, R, ds, dq, F):
        gDg, gDf, nu, mu_ = jax.grad(Ld_pert, argnums=(0, 1, 2, 3))(
            (s, q), (ds, dq), z3, z3, R, F)
        return gDg, gDf, nu, mu_

    def carnot_force(s, q, ds):
        l = (L - s) / N
        Qd = -h / (2 * l**2) * (mu * ds**2 / h**2 + EA) * (jnp.linalg.norm(q[1]) - l) ** 2
        return Qd if carnot else 0.0 * Qd

    u_d = h * u_ctrl / d

    def unpack(X):
        if reel_free:
            ds = X[0]
            rest = X[1:]
        else:
            ds = jnp.array(0.0)
            rest = X
        dq = jnp.concatenate([jnp.zeros((1, 3)), rest[:3 * N].reshape(N, 3)], 0)
        c = rest[3 * N:3 * N + 3]
        return ds, dq, c

    def residual(X, s, q, R, Ps, Pq, Pr):
        ds, dq, c = unpack(X)
        F = cayley(c)
        (Dgs, Dgq), (Dfs, Dfq), nu, mu_ = DgDf(s, q, R, ds, dq, F)
        # discrete forced Euler-Lagrange equations (35)
        rq = (Pq + Dgq - Dfq)[1:].reshape(-1)          # eq. (48),(49)  (q_1 fixed: 47)
        rr = Pr - F @ mu_ + nu                         # eq. (50)
        if reel_free:
            Fs = carnot_force(s, q, ds) + u_d
            rs = Ps + Dgs - Dfs + Fs                   # eq. (46)
            return jnp.concatenate([jnp.atleast_1d(rs), rq, rr])
        return jnp.concatenate([rq, rr])

    jac = jax.jacfwd(residual)

    def newton(X0, s, q, R, Ps, Pq, Pr):
        def cond(c):
            X, dX, it = c
            return (jnp.max(jnp.abs(dX)) > 1e-14) & (it < 30)

        def body(c):
            X, _, it = c
            r = residual(X, s, q, R, Ps, Pq, Pr)
            A = jac(X, s, q, R, Ps, Pq, Pr)
            dX = jnp.linalg.solve(A, -r)
            return X + dX, dX, it + 1

        X, dX, it = lax.while_loop(cond, body, (X0, jnp.ones_like(X0), 0))
        return X, it

    def step(carry, _):
        s, q, R, Ps, Pq, Pr, X, W = carry
        X, it = newton(X, s, q, R, Ps, Pq, Pr)
        ds, dq, c = unpack(X)
        F = cayley(c)
        (Dgs, Dgq), (Dfs, Dfq), nu, mu_ = DgDf(s, q, R, ds, dq, F)
        # non-conservative work done in this step (Carnot loss + control)
        if reel_free:
            W = W + (carnot_force(s, q, ds) + u_d) * ds / h
        # update (36),(51); discrete momenta P_{k+1} = D_f L_d(g_k,f_k)
        s1, q1, R1 = s + ds, q + dq, R @ F
        return (s1, q1, R1, Dfs, Dfq, mu_, X, W), it

    # Legendre transform: continuous momentum from velocities
    def momentum(s, q, R, sd, qd, Om):
        ps, pq, pr = jax.grad(T_cont, argnums=(3, 4, 5))(s, q, R, sd, qd, Om)
        return ps, pq, pr

    # inverse Legendre: velocities from momentum (T is quadratic in velocities)
    def velocities(s, q, R, Ps, Pq, Pr):
        def pvec(v):
            sd = v[0]
            qd = jnp.concatenate([jnp.zeros((1, 3)), v[1:1 + 3 * N].reshape(N, 3)], 0)
            Om = v[1 + 3 * N:]
            ps, pq, pr = momentum(s, q, R, sd, qd, Om)
            if reel_free:
                return jnp.concatenate([jnp.atleast_1d(ps), pq[1:].reshape(-1), pr])
            return jnp.concatenate([pq[1:].reshape(-1), pr])
        nv = 1 + 3 * N + 3
        A = jax.jacfwd(pvec)(jnp.zeros(nv))
        if reel_free:
            p = jnp.concatenate([jnp.atleast_1d(Ps), Pq[1:].reshape(-1), Pr])
            v = jnp.linalg.solve(A, p)
        else:
            A = A[:, 1:]
            p = jnp.concatenate([Pq[1:].reshape(-1), Pr])
            v = jnp.concatenate([jnp.zeros(1), jnp.linalg.solve(A, p)])
        sd = v[0]
        qd = jnp.concatenate([jnp.zeros((1, 3)), v[1:1 + 3 * N].reshape(N, 3)], 0)
        return sd, qd, v[1 + 3 * N:]

    def nX():
        return (1 if reel_free else 0) + 3 * N + 3

    return dict(step=step, momentum=momentum, velocities=jax.jit(velocities),
                nX=nX, model=mdl)


def simulate(P: Params, case: dict, T: float, save_every: int = 20, verbose=True):
    """Run one case.  case: s0, q0 (N+1,3), sd0, qd0 (N+1,3), R0, Om0, reel_free, u"""
    lg = make_lgvi(P, case["reel_free"], case.get("u", 0.0), case.get("carnot", True))
    s0 = jnp.array(case["s0"], dtype=jnp.float64)
    q0 = jnp.array(case["q0"])
    R0 = jnp.array(case["R0"])
    Ps, Pq, Pr = lg["momentum"](s0, q0, R0, jnp.array(case["sd0"], dtype=jnp.float64),
                                jnp.array(case["qd0"]), jnp.array(case["Om0"]))
    X0 = jnp.zeros(lg["nX"]())
    carry = (s0, q0, R0, Ps, Pq, Pr, X0, jnp.array(0.0))

    nsteps = int(round(T / P.h))
    nchunks = nsteps // save_every

    @jax.jit
    def chunk(carry):
        carry, its = lax.scan(lg["step"], carry, None, length=save_every)
        return carry, jnp.max(its)

    out = {k: [] for k in ["t", "s", "q", "R", "Ps", "Pq", "Pr", "W", "newton_its"]}

    def record(t, carry, its):
        s, q, R, Ps, Pq, Pr, X, W = carry
        out["t"].append(t); out["s"].append(float(s)); out["q"].append(np.asarray(q))
        out["R"].append(np.asarray(R)); out["Ps"].append(float(Ps)); out["Pq"].append(np.asarray(Pq))
        out["Pr"].append(np.asarray(Pr)); out["W"].append(float(W)); out["newton_its"].append(int(its))

    record(0.0, carry, 0)
    import time
    t0 = time.time()
    for i in range(nchunks):
        carry, its = chunk(carry)
        record((i + 1) * save_every * P.h, carry, its)
        if verbose and (i + 1) % max(1, nchunks // 10) == 0:
            print(f"  t = {(i+1)*save_every*P.h:6.2f}  s_p = {float(carry[0]):8.4f}  "
                  f"newton its = {int(its)}  ({time.time()-t0:.1f}s)", flush=True)
    res = {k: np.array(v) for k, v in out.items()}
    res["lgvi"] = lg
    return res
