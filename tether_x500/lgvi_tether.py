"""
Tethered-drone string pendulum: Lie group variational integrator with
  * cubic Hermite elements (positions q_a and tangents d_a = dr/ds_bar), bending EI
  * tension-only cable: axial force N = EA max(eps, 0)   (slack -> no force, snap loads emerge)
  * Kelvin-Voigt axial damping, clamped so the cable never pushes:
        N_total = max(EA eps + C_a eps_dot, 0)  if eps > 0,  else 0
  * aerodynamic drag on the cable (Morison form, normal + tangential) and on the drone
    (per-axis projected area in the body frame) plus a rotational drag torque
  * rigid body = Holybro X500 (PX4 x500_base simulation model), tether at bottom centre

Non-conservative forces enter through the discrete Lagrange-d'Alembert principle
    sum_k [ dL_d(g_k, f_k) + F_k^- . dg_k + F_k^+ . dg_{k+1} ] = 0,
with F^- = F^+ = (h/2) Q, the force fields evaluated at the step midpoint (material
velocities (r(g_{k+1}) - r(g_k))/h at fixed material points) and mapped to generalized
forces by automatic differentiation of their virtual work.  Rotational components use the
left trivialization of SO(3), so a force on the drone becomes a moment on R.

State g = (s_p; q_0..q_N; d_0..d_N; R), relative update f = (ds; dq; dd; F = cay(c)).
Body frame: FRD (z down), same as PX4.  World: e3 points down (gravity).
"""
import time
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
from lgvi import hat, cayley
from lgvi_cubic import hermite, GZ, GW, GH, GdH, GddH

jax.config.update("jax_enable_x64", True)
e3 = jnp.array([0.0, 0.0, 1.0])


def x500_inertia():
    """Holybro X500 from PX4-gazebo-models x500_base: base link 2.0 kg, diag(0.021667, 0.021667, 0.04),
    four rotors 0.016077 kg at (+-0.174, +-0.174, 0.06 up), rotors treated as rigid.  Returns mass,
    inertia about the combined centre of mass in FRD, and CoM offset of the rotors (negligible)."""
    mb, Jb = 2.0, np.diag([0.02166666666666667, 0.02166666666666667, 0.04])
    mr = 0.016076923076923075
    Jr = np.diag([3.8464910483993325e-07, 2.6115851691700804e-05, 2.649858234714004e-05])
    pos = [np.array([sx * 0.174, sy * 0.174, -0.06]) for sx in (1, -1) for sy in (1, -1)]  # FRD
    M = mb + 4 * mr
    com = sum(mr * p for p in pos) / M
    J = Jb + mb * (com @ com * np.eye(3) - np.outer(com, com))
    for p in pos:
        rr = p - com
        J = J + Jr + mr * (rr @ rr * np.eye(3) - np.outer(rr, rr))
    return M, J, com


class ParamsT:
    def __init__(self, N=20, h=1e-4, damping=True, Ca=None, zeta=0.02, EI=0.03, EA=1e5):
        self.N, self.h, self.g = N, h, 9.81
        # reel (paper)
        self.b, self.d, self.kd, self.L = 0.5, 0.5, 1.0, 100.0
        self.rd = np.array([-self.d, 0.0, -self.b])
        # cable: copper conductors + Kevlar strength member
        self.mu, self.EA, self.EI, self.D = 0.025, EA, EI, 0.005
        # drone
        self.M, self.Jcm, _ = x500_inertia()
        self.rho_c = np.array([0.0, 0.0, -0.05])      # attachment -> CoM (FRD): tether 5 cm below CoM
        rc = self.rho_c
        self.J = self.Jcm + self.M * (rc @ rc * np.eye(3) - np.outer(rc, rc))   # about attachment
        self.Jd = 0.5 * np.trace(self.J) * np.eye(3) - self.J
        # damping / drag
        self.damping = damping
        # first axial mode, 10 m deployed with the drone: x tan x = mu L / M, omega1 = x c / L
        from scipy.optimize import brentq
        x = brentq(lambda x: x * np.tan(x) - self.mu * 10.0 / self.M, 1e-6, 1.5)
        self.omega1 = x * np.sqrt(EA / self.mu) / 10.0
        self.zeta = zeta
        self.Ca = (2 * zeta * EA / self.omega1 if Ca is None else Ca) if damping else 0.0
        on = 1.0 if damping else 0.0
        self.rho_air = 1.2 * on
        self.Cn, self.Ct = 1.2, 0.02
        self.CD, self.A_body = 1.0, np.array([0.06, 0.06, 0.13])
        self.c_rot = 1e-4
        self.v_reg = 1e-6            # smoothing of |v| (m/s) so drag is differentiable at rest
        self.full_after = 6          # Newton: chord Jacobian for the first iterations, then full Newton
        self.axial = "dg"            # "dg": energy-momentum discrete gradient, "mid": midpoint rule
        self.eps_w, self.N_w = 5e-7, 0.05   # smoothing widths of the slack/taut switch (strain, N)
        # flags
        self.eps_yield_cu, self.eps_break = 0.0015, 0.025


def make_model(P):
    N, g, mu, EA, EI, L, M, kd, b, d = P.N, P.g, P.mu, P.EA, P.EI, P.L, P.M, P.kd, P.b, P.d
    rho_c, J, rd = jnp.array(P.rho_c), jnp.array(P.J), jnp.array(P.rd)
    aidx = jnp.arange(N)

    w = P.eps_w

    def psi_ax(e):
        """tension-only strain energy per unit length with a smoothed kink:
        dpsi/de = EA * 0.5 (e + sqrt(e^2 + w^2))  ->  EA max(e, 0) away from |e| ~ w"""
        rt = jnp.sqrt(e * e + w * w)
        return EA * (0.25 * e * e + 0.25 * (e * rt + w * w * jnp.arcsinh(e / w)))

    def interp(Hm, q, dv, l):
        return (Hm[..., 0, None] * q[None, :-1] + l * Hm[..., 1, None] * dv[None, :-1]
                + Hm[..., 2, None] * q[None, 1:] + l * Hm[..., 3, None] * dv[None, 1:])

    def H2(Hm):   # (G,4) -> (G,1,4) broadcastable against (G,N,..)
        return Hm[:, None, :]

    def geom(s, q, dv):
        l = (L - s) / N
        return l, interp(H2(GH), q, dv, l), interp(H2(GdH), q, dv, l) / l, interp(H2(GddH), q, dv, l) / l**2

    def at_material(s, q, dv, sbar):
        """position and r' at fixed material coordinates sbar (G,N) for configuration (s,q,dv)"""
        l = (L - s) / N
        z = (sbar - s) / l - aidx[None, :]
        H, dH, _ = hermite(z)                       # (G,N,4)
        return interp(H, q, dv, l), interp(dH, q, dv, l) / l

    def T_string(s, q, dv, sd, qd, ddv):
        l = (L - s) / N
        ldot = -sd / N
        rt = interp(H2(GH), qd, ddv, l) + ldot * (GH[:, None, 1, None] * dv[None, :-1] + GH[:, None, 3, None] * dv[None, 1:])
        rz = interp(H2(GdH), q, dv, l)
        zdot = -(1.0 - (aidx[None, :] + GZ[:, None]) / N) * sd / l
        v = rt + rz * zdot[..., None]
        return jnp.sum(GW[:, None] * l * 0.5 * mu * jnp.sum(v * v, -1))

    def V_parts(s, q, dv, R):
        l, r, rp, rpp = geom(s, q, dv)
        n2 = jnp.sum(rp * rp, -1)
        eps = jnp.sqrt(n2) - 1.0
        c = jnp.cross(rp, rpp)
        kap2 = jnp.sum(c * c, -1) / n2**3
        Vreel = -mu * g * ((s - b) * rd[2] + d**2 * (jnp.cos((s - b) / d) - 1.0)) + 0.5 * EI * (s - b) / d**2
        Vg_s = jnp.sum(GW[:, None] * l * (-mu * g * r[..., 2]))
        Vax = jnp.sum(GW[:, None] * l * psi_ax(eps))                               # tension only
        Vbend = jnp.sum(GW[:, None] * l * 0.5 * EI * kap2)
        Vb = -M * g * (q[N, 2] + (R @ rho_c)[2])
        return Vreel, Vg_s, Vax, Vbend, Vb

    def V_grav(s, q, dv, R):
        Vr, Vg, _, _, Vb = V_parts(s, q, dv, R)
        return Vr + Vg + Vb

    def V_el(s, q, dv):
        _, _, Va, Vbd, _ = V_parts(s, q, dv, jnp.eye(3))
        return Vbd if P.axial == "dg" else Va + Vbd

    # ---- axial energy-momentum discrete gradient (Simo-Tarnow) ----
    # V_ax = sum w l phi(G), G = (|r'|^2 - 1)/2 (Green strain; quadratic in q, dv for fixed s),
    # phi(G) = psi(sqrt(1 + 2G) - 1).  The algorithmic force -grad Phi at the midpoint, with
    # N_alg = (phi(G1) - phi(G0))/(G1 - G0), satisfies V_ax(x1) - V_ax(x0) = grad Phi . (x1 - x0)
    # exactly for fixed s (and to second order in ds), so the slack/taut switching cannot pump
    # energy (the plain midpoint rule does), while rotation invariance of G keeps angular momentum.
    def green(s, q, dv):
        l, _, rp, _ = geom(s, q, dv)
        return l, 0.5 * (jnp.sum(rp * rp, -1) - 1.0)

    def phi(G):
        return psi_ax(jnp.sqrt(1.0 + 2.0 * G) - 1.0)

    def dphi(G):
        e = jnp.sqrt(1.0 + 2.0 * G) - 1.0
        return EA * 0.5 * (e + jnp.sqrt(e * e + w * w)) / (1.0 + e)

    def ax_dgrad(s0, q0, d0, s1, q1, d1):
        _, G0 = green(s0, q0, d0); _, G1 = green(s1, q1, d1)
        p0, p1 = phi(G0), phi(G1)
        dG = G1 - G0
        small = jnp.abs(dG) < 1e-11
        Nalg = jnp.where(small, dphi(0.5 * (G0 + G1)), (p1 - p0) / jnp.where(small, 1.0, dG))
        phib = 0.5 * (p0 + p1)
        sm, qm, dm = 0.5 * (s0 + s1), 0.5 * (q0 + q1), 0.5 * (d0 + d1)
        lm = (L - sm) / N

        def Phi(s, q, dv):
            l, G = green(s, q, dv)
            return jnp.sum(GW[:, None] * (l * phib + lm * Nalg * G))
        return jax.grad(Phi, argnums=(0, 1, 2))(sm, qm, dm)

    def T_body(qdN, R, Om):
        return 0.5 * M * qdN @ qdN + 0.5 * Om @ J @ Om + M * qdN @ (R @ jnp.cross(Om, rho_c))

    def T_cont(s, q, dv, R, sd, qd, ddv, Om):
        return 0.5 * (mu * s + kd) * sd**2 + T_string(s, q, dv, sd, qd, ddv) + T_body(qd[N], R, Om)

    def T_parts(s, q, dv, R, sd, qd, ddv, Om):
        return (0.5 * (mu * s + kd) * sd**2, T_string(s, q, dv, sd, qd, ddv),
                T_body(qd[N], R, Om) - 0.5 * Om @ J @ Om, 0.5 * Om @ J @ Om)

    Jd, I3, h = jnp.array(P.Jd), jnp.eye(3), P.h

    def Ld(s, q, dv, R, ds, dq, ddv, F):
        T = ((mu * s + kd) * ds**2 / (2 * h**2) + T_string(s, q, dv, ds / h, dq / h, ddv / h)
             + M / (2 * h**2) * dq[N] @ dq[N] + jnp.trace((I3 - F) @ Jd) / h**2
             + M / h**2 * dq[N] @ (R @ (F - I3) @ rho_c))
        Vg = 0.5 * (V_grav(s, q, dv, R) + V_grav(s + ds, q + dq, dv + ddv, R @ F))
        Ve = V_el(s + ds / 2, q + dq / 2, dv + ddv / 2)        # midpoint: stable for stiff modes
        return h * (T - Vg - Ve)

    def curve(s, q, dv, m=6):
        l = (L - s) / N
        z = jnp.linspace(0, 1, m + 1)[:-1]
        H, dH, ddH = hermite(z)
        r = interp(H2(H), q, dv, l); rp = interp(H2(dH), q, dv, l) / l; rpp = interp(H2(ddH), q, dv, l) / l**2
        n = jnp.linalg.norm(rp, axis=-1)
        eps = n - 1
        kap = jnp.sqrt(jnp.sum(jnp.cross(rp, rpp) ** 2, -1) + 1e-30) / n**3
        H1 = hermite(jnp.array([1.0]))
        rpN = dv[-1]; rppN = interp(H2(H1[2]), q, dv, l)[0, -1] / l**2
        kN = jnp.sqrt(jnp.sum(jnp.cross(rpN, rppN) ** 2) + 1e-30) / jnp.linalg.norm(rpN) ** 3
        r = jnp.concatenate([jnp.transpose(r, (1, 0, 2)).reshape(-1, 3), q[-1:]], 0)
        eps = jnp.concatenate([eps.T.reshape(-1), (jnp.linalg.norm(dv[-1:], axis=-1) - 1)])
        kap = jnp.concatenate([kap.T.reshape(-1), kN[None]])
        return r, eps, kap

    def stretched_length(s, q, dv):
        l, r, rp, rpp = geom(s, q, dv)
        return jnp.sum(GW[:, None] * l * jnp.linalg.norm(rp, axis=-1))

    return dict(Ld=Ld, V_parts=V_parts, ax_dgrad=ax_dgrad, T_cont=T_cont, T_parts=T_parts, curve=curve,
                stretched_length=stretched_length, at_material=at_material)


def make_lgvi(P, reel_free, u_ctrl=0.0):
    N, h, mu, EA, d, L = P.N, P.h, P.mu, P.EA, P.d, P.L
    mdl = make_model(P)
    Ld, T_cont, at_mat = mdl["Ld"], mdl["T_cont"], mdl["at_material"]
    I3, z3 = jnp.eye(3), jnp.zeros(3)
    rho_c, Ab = jnp.array(P.rho_c), jnp.array(P.A_body)
    u_d = h * u_ctrl / d
    nX = (1 if reel_free else 0) + 3 + 6 * N + 3
    Ca, rho_air = P.Ca, P.rho_air
    damping = P.damping

    def Ld_pert(gv, fv, eta, zeta, R, F):
        s, q, dv = gv; ds, dq, ddv = fv
        return Ld(s, q, dv, R @ (I3 + hat(eta)), ds, dq, ddv, F @ (I3 + hat(zeta)))

    def derivs(s, q, dv, R, ds, dq, ddv, F):
        return jax.grad(Ld_pert, argnums=(0, 1, 2, 3))((s, q, dv), (ds, dq, ddv), z3, z3, R, F)

    def carnot(dv, ds):
        epsp = jnp.maximum(jnp.linalg.norm(dv[0]) - 1.0, 0.0)        # no loss while slack
        return -h * 0.5 * (mu * ds**2 / h**2 + EA) * epsp**2

    def snorm(v):
        return jnp.sqrt(jnp.sum(v * v, -1) + P.v_reg**2)

    # ---------------- non-conservative forces ----------------
    def nc_fields(s, q, dv, R, ds, dq, ddv, c):
        """force fields at the step midpoint (held fixed when mapped to generalized forces).
        Returns fields, peak total tension, peak strain, and mechanical power of each mechanism."""
        sm = s + ds / 2
        lm = (L - sm) / N
        sbar = sm + (aidx_f[None, :] + GZ[:, None]) * lm                 # material coords of Gauss pts
        r0, rp0 = at_mat(s, q, dv, sbar)
        r1, rp1 = at_mat(s + ds, q + dq, dv + ddv, sbar)
        eps0 = jnp.linalg.norm(rp0, axis=-1) - 1; eps1 = jnp.linalg.norm(rp1, axis=-1) - 1
        epsm = 0.5 * (eps0 + eps1)
        epsdot = (eps1 - eps0) / h
        Nel = EA * 0.5 * (epsm + jnp.sqrt(epsm * epsm + P.eps_w**2))          # = dpsi/deps
        # N_total = max(EA eps + C_a eps_dot, 0) while taut, 0 while slack; both switches smoothed over
        # a tiny width (strain 5e-7 ~ 0.05 N, force 0.05 N) so Newton sees a differentiable law
        x = EA * epsm + Ca * epsdot
        gate = 0.5 * (1.0 + jnp.tanh(epsm / P.eps_w))
        Ntot = gate * 0.5 * (x + jnp.sqrt(x * x + P.N_w**2))
        Nd = Ntot - Nel                                                    # damping part of axial force
        v = (r1 - r0) / h                                                  # material velocity
        rpm = 0.5 * (rp0 + rp1)
        stretch = jnp.linalg.norm(rpm, axis=-1)
        et = rpm / stretch[..., None]
        vt = jnp.sum(v * et, -1)[..., None] * et
        vn = v - vt
        fdrag = -0.5 * rho_air * (P.Cn * P.D * snorm(vn)[..., None] * vn
                                  + P.Ct * jnp.pi * P.D * snorm(vt)[..., None] * vt) * stretch[..., None]
        wl = GW[:, None] * lm                                              # quadrature weights x ds_bar
        # drone
        F = cayley(c)
        rc0 = q[N] + R @ rho_c; rc1 = q[N] + dq[N] + R @ F @ rho_c
        vc = (rc1 - rc0) / h
        Rm = R @ cayley(c / 2)
        vb = Rm.T @ vc
        Fb = Rm @ (-0.5 * rho_air * P.CD * snorm(vb) * Ab * vb)
        Om = 2 * c / h
        tau = -P.c_rot * (rho_air / 1.2) * snorm(Om) * Om
        powers = jnp.stack([jnp.sum(wl * (-Nd * epsdot)), jnp.sum(wl * jnp.sum(fdrag * v, -1)),
                            Fb @ vc + tau @ Om])
        fields = (sbar, wl, Nd, fdrag, Fb, tau)
        return fields, jnp.max(Ntot), jnp.max(epsm), jnp.min(epsm), powers

    aidx_f = jnp.arange(N).astype(jnp.float64)

    def gen_force(fields, s, q, dv, R):
        """generalized force at configuration (s,q,dv,R): gradient of the virtual work."""
        # fields are closed over: the inner grad treats them as fixed, while the outer Newton
        # Jacobian (jacfwd over the unknowns) still sees how they depend on the step
        sbar, wl, Nd, fdrag, Fb, tau = fields

        def vw(s, q, dv, eta):
            Rp = R @ (I3 + hat(eta))
            r, rp = at_mat(s, q, dv, sbar)
            eps = jnp.linalg.norm(rp, axis=-1) - 1
            W = jnp.sum(wl * (-Nd * eps)) + jnp.sum(wl[..., None] * fdrag * r)
            W = W + Fb @ (q[N] + Rp @ rho_c) + tau @ eta
            return W
        return jax.grad(vw, argnums=(0, 1, 2, 3))(s, q, dv, z3)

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

    def forces(s, q, dv, R, ds, dq, ddv, c):
        """(F^-, F^+) generalized forces (h/2) Q at g_k and g_{k+1}"""
        if not damping:
            zero = (jnp.array(0.0), jnp.zeros_like(q), jnp.zeros_like(dv), z3)
            return zero, zero, (jnp.array(0.0), jnp.array(0.0), jnp.array(0.0), jnp.zeros(3)), None
        fields, Nmax, emax, emin, pw = nc_fields(s, q, dv, R, ds, dq, ddv, c)
        Qm = gen_force(fields, s, q, dv, R)
        Qp = gen_force(fields, s + ds, q + dq, dv + ddv, R @ cayley(c))
        Fm = tuple(0.5 * h * x for x in Qm); Fp = tuple(0.5 * h * x for x in Qp)
        return Fm, Fp, (Nmax, emax, emin, pw), fields

    def axf(s, q, dv, ds, dq, ddv):
        """(h/2) x algorithmic axial force, enters like F^- and F^+"""
        if P.axial != "dg":
            return jnp.array(0.0), jnp.zeros_like(q), jnp.zeros_like(dv)
        gs, gq, gd = mdl["ax_dgrad"](s, q, dv, s + ds, q + dq, dv + ddv)
        return -0.5 * h * gs, -0.5 * h * gq, -0.5 * h * gd

    def residual(X, s, q, dv, R, Ps, Pq, Pd, Pr):
        ds, dq, ddv, c = unpack(X)
        F = cayley(c)
        (Gs, Gq, Gd), (Fs, Fq, Fd), nu, mu_ = derivs(s, q, dv, R, ds, dq, ddv, F)
        (Ms, Mq, Md, Mr), _, _, _ = forces(s, q, dv, R, ds, dq, ddv, c)
        As, Aq, Ad = axf(s, q, dv, ds, dq, ddv)
        rs = Ps + Gs - Fs + Ms + As + carnot(dv, ds) + u_d
        rq = Pq + Gq - Fq + Mq + Aq
        rd_ = Pd + Gd - Fd + Md + Ad
        rr = Pr - F @ mu_ + nu + Mr
        return pack(rs, rd_[0], rq, rd_, rr)

    jac = jax.jacfwd(residual)

    from jax.scipy.linalg import lu_factor, lu_solve

    def newton(X0, LU, *a):
        """Newton with a reused (chord) Jacobian and a backtracking line search.
        The factorized Jacobian is carried between steps, rebuilt every 20 steps (in step) and
        whenever 4 iterations have not converged (e.g. at a slack/taut switch).  The step is halved
        until the residual decreases, which keeps Newton from jumping across the switch."""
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

    def tension_strain_undamped(s, q, dv, ds, dq, ddv):
        sm = s + ds / 2; lm = (L - sm) / N
        sbar = sm + (aidx_f[None, :] + GZ[:, None]) * lm
        _, rp0 = at_mat(s, q, dv, sbar); _, rp1 = at_mat(s + ds, q + dq, dv + ddv, sbar)
        epsm = 0.5 * (jnp.linalg.norm(rp0, axis=-1) + jnp.linalg.norm(rp1, axis=-1)) - 1
        return EA * jnp.max(jnp.maximum(epsm, 0)), jnp.max(epsm), jnp.min(epsm)

    def step(carry, _):
        s, q, dv, R, Ps, Pq, Pd, Pr, X, W, pk, LU, kstep = carry
        args = (s, q, dv, R, Ps, Pq, Pd, Pr)
        LU = lax.cond(kstep % 20 == 0, lambda: lu_factor(jac(X, *args)), lambda: LU)
        X, it, err, LU, nj = newton(X, LU, *args)
        ds, dq, ddv, c = unpack(X)
        F = cayley(c)
        _, (Fs, Fq, Fd), nu, mu_ = derivs(s, q, dv, R, ds, dq, ddv, F)
        _, (Ps_, Pq_, Pd_, Pr_), (Nmax, emax, emin, pw), _ = forces(s, q, dv, R, ds, dq, ddv, c)
        As, Aq, Ad = axf(s, q, dv, ds, dq, ddv)
        Ps_, Pq_, Pd_ = Ps_ + As, Pq_ + Aq, Pd_ + Ad
        if not damping:
            Nmax, emax, emin = tension_strain_undamped(s, q, dv, ds, dq, ddv)
            pw = jnp.zeros(3)
        wreel = (carnot(dv, ds) + u_d) * ds / h if reel_free else jnp.array(0.0)
        W = W + jnp.concatenate([jnp.atleast_1d(wreel), pw * h])
        # running extrema since last save: peak tension, max strain, min strain, max Newton its, max err
        pk = jnp.array([jnp.maximum(pk[0], Nmax), jnp.maximum(pk[1], emax), jnp.minimum(pk[2], emin),
                        jnp.maximum(pk[3], it), jnp.maximum(pk[4], err)])
        return (s + ds, q + dq, dv + ddv, R @ F, Fs + Ps_, Fq + Pq_, Fd + Pd_, mu_ + Pr_, X, W, pk, LU,
                kstep + 1), None

    def momentum(s, q, dv, R, sd, qd, ddv, Om):
        return jax.grad(T_cont, argnums=(4, 5, 6, 7))(s, q, dv, R, sd, qd, ddv, Om)

    def velocities(s, q, dv, R, Ps, Pq, Pd, Pr):
        nv = 1 + 3 + 6 * N + 3

        def unpackv(v):
            dd0 = v[1:4]
            qd = jnp.concatenate([jnp.zeros((1, 3)), v[4:4 + 3 * N].reshape(N, 3)])
            ddv = jnp.concatenate([dd0[None], v[4 + 3 * N:4 + 6 * N].reshape(N, 3)])
            return v[0], qd, ddv, v[4 + 6 * N:]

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

    return dict(step=step, momentum=momentum, velocities=jax.jit(velocities), nX=nX, model=mdl,
                residual=residual, jac=jac, forces=forces, unpack=unpack)


def simulate(P, case, T, save_dt=0.01, verbose=True, s_stop=2.0, dep_min=1.0):
    lg = make_lgvi(P, case["reel_free"], case.get("u", 0.0))
    s0 = jnp.array(case["s0"], dtype=jnp.float64)
    q0, d0, R0 = jnp.array(case["q0"]), jnp.array(case["d0"]), jnp.array(case["R0"])
    Ps, Pq, Pd, Pr = lg["momentum"](s0, q0, d0, R0, jnp.array(0.0), jnp.array(case["qd0"]),
                                    jnp.zeros_like(d0), jnp.array(case["Om0"]))
    pk0 = jnp.array([0.0, -1.0, 1.0, 0.0, 0.0])
    nX = lg["nX"]
    LU0 = (jnp.eye(nX), jnp.arange(nX, dtype=jnp.int32))
    carry = (s0, q0, d0, R0, Ps, Pq, Pd, Pr, jnp.zeros(nX), jnp.zeros(4), pk0, LU0, jnp.array(0))
    se = max(1, int(round(save_dt / P.h)))
    nchunks = int(round(T / P.h)) // se

    @jax.jit
    def chunk(c):
        c = c[:10] + (pk0,) + c[11:]
        c, _ = lax.scan(lg["step"], c, None, length=se)
        return c

    keys = ["t", "s", "q", "dv", "R", "Ps", "Pq", "Pd", "Pr", "W", "peak"]
    out = {k: [] for k in keys}

    def rec(t, c):
        for k, v in zip(keys, [t, *c[:8], c[9], c[10]]):
            out[k].append(np.asarray(v))
    rec(0.0, carry)
    t0 = time.time(); status = "completed"
    for i in range(nchunks):
        carry = chunk(carry)
        rec((i + 1) * se * P.h, carry)
        if not np.all(np.isfinite(np.asarray(carry[1]))):
            status = "non-finite state"; print("  non-finite state, stopping"); break
        if float(carry[0]) < s_stop:
            status = "cable ran out"; print(f"  cable ran out at t = {(i+1)*se*P.h:.2f} s"); break
        if P.L - float(carry[0]) < dep_min:
            status = "retrieved"; print(f"  retrieved to {dep_min} m at t = {(i+1)*se*P.h:.2f} s"); break
        if verbose and (i + 1) % max(1, nchunks // 20) == 0:
            pk = np.asarray(carry[10])
            print(f"  t={(i+1)*se*P.h:6.2f} s_p={float(carry[0]):8.3f} Tpk={pk[0]:8.1f}N its={int(pk[3])} "
                  f"err={pk[4]:.1e} ({time.time()-t0:.0f}s)", flush=True)
    res = {k: np.array(v) for k, v in out.items()}
    res["wall"] = time.time() - t0; res["status"] = status
    res["lgvi"] = lg
    return res
