"""
PX4-style multicopter control stack for the Holybro X500, written in JAX so it can run inside the
integrator's lax.scan.  It follows the structure and default parameters of PX4 v1.14
(mc_pos_control: PositionControl, mc_att_control: AttitudeControl, mc_rate_control: RateControl,
control_allocator: ControlAllocationSequentialDesaturation) and knows nothing about the tether:
it uses the drone's own mass for the hover thrust and has no force feed-forward.

Frames: world NED (z down, gravity +z), body FRD.  Attitude R maps body -> world.
Normalized quantities as in PX4: collective thrust in [0, 1] (1 = all motors at full thrust),
torque setpoint in [-1, 1] per axis, motor commands u_i in [0, 1].
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)
G0 = 9.81


class PX4Params:
    def __init__(self, M):
        # --- X500 rotors (PX4-gazebo-models x500): positions in FRD about the CoM, spin direction,
        # motorConstant 8.54858e-6, maxRotVelocity 1000 rad/s -> 8.549 N per rotor, momentConstant 0.016,
        # timeConstantUp 0.0125 s, timeConstantDown 0.025 s.  Thrust is taken linear in the command.
        a = 0.174
        self.rotor_xy = np.array([[a, a], [-a, -a], [a, -a], [-a, a]])   # 1 FR, 2 RL, 3 FL, 4 RR
        self.spin = np.array([1.0, 1.0, -1.0, -1.0])                     # +1: CCW seen from above
        self.T_max = 8.54858e-6 * 1000.0**2
        self.km = 0.016
        self.tau_up, self.tau_dn = 0.0125, 0.025
        # --- mc_pos_control defaults
        self.K_pos = np.array([0.95, 0.95, 1.0])            # MPC_XY_P, MPC_Z_P
        self.K_vel_p = np.array([1.8, 1.8, 4.0])            # MPC_XY_VEL_P_ACC, MPC_Z_VEL_P_ACC
        self.K_vel_i = np.array([0.4, 0.4, 2.0])            # MPC_XY_VEL_I_ACC, MPC_Z_VEL_I_ACC
        self.K_vel_d = np.array([0.2, 0.2, 0.0])            # MPC_XY_VEL_D_ACC, MPC_Z_VEL_D_ACC
        self.vel_xy_max, self.vel_up_max, self.vel_dn_max = 12.0, 3.0, 1.5
        self.tilt_max = np.radians(45.0)                    # MPC_TILTMAX_AIR
        self.thr_min, self.thr_max = 0.12, 1.0              # MPC_THR_MIN, MPC_THR_MAX
        self.thr_hover = M * G0 / (4 * self.T_max)          # MPC_THR_HOVER, set to the drone alone
        self.veld_lp = 5.0                                  # MPC_VELD_LP [Hz]
        # --- mc_att_control defaults
        self.K_att = np.array([6.5, 6.5, 2.8])              # MC_ROLL_P, MC_PITCH_P, MC_YAW_P
        self.yaw_w = 0.4                                    # MC_YAW_WEIGHT
        self.rate_max = np.radians([220.0, 220.0, 200.0])   # MC_*RATE_MAX
        # --- mc_rate_control defaults
        self.K_rate_p = np.array([0.15, 0.15, 0.2])
        self.K_rate_i = np.array([0.2, 0.2, 0.1])
        self.K_rate_d = np.array([0.003, 0.003, 0.0])
        self.rate_int_lim = np.array([0.3, 0.3, 0.3])
        self.dgyro_lp = 30.0                                # IMU_DGYRO_CUTOFF [Hz]
        # --- loop rates (Hz)
        self.f_pos, self.f_att, self.f_rate = 100.0, 250.0, 1000.0
        self.mix, self.B = allocation_matrix(self)


def allocation_matrix(p):
    """PX4 ActuatorEffectivenessRotors + normalizeControlAllocationMatrix for a quad X.
    B: normalized effectiveness (rows roll, pitch, yaw, thrust_z) of motor commands u (ct = 1).
    mix: normalized pseudo-inverse (columns roll, pitch, yaw, thrust_z)."""
    x, y = p.rotor_xy[:, 0], p.rotor_xy[:, 1]
    B = np.stack([-y, x, p.spin * p.km, -np.ones(4)])
    mix = np.linalg.pinv(B)
    n = 4
    mix[:, 0] /= np.sqrt(np.sum(mix[:, 0] ** 2) / (n / 2))
    mix[:, 1] /= np.sqrt(np.sum(mix[:, 1] ** 2) / (n / 2))
    mix[:, 2] /= np.sqrt(np.sum(mix[:, 2] ** 2) / n)
    mix[:, 3] /= -mix[0, 3]                                  # thrust_z = -1 -> all motors at 1
    return mix, B


# ---------------------------------------------------------------- quaternion helpers (w, x, y, z)
def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return jnp.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(q):
    return q * jnp.array([1.0, -1.0, -1.0, -1.0])


def qcanon(q):
    return jnp.where(q[0] < 0, -q, q)


def R2q(R):
    """rotation matrix -> unit quaternion (Shepperd's method, all four branches evaluated)"""
    tr = jnp.trace(R)
    d = jnp.array([tr, R[0, 0], R[1, 1], R[2, 2]])
    i = jnp.argmax(d)
    qw = jnp.array([1 + tr, R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    qx = jnp.array([R[2, 1] - R[1, 2], 1 + 2 * R[0, 0] - tr, R[0, 1] + R[1, 0], R[0, 2] + R[2, 0]])
    qy = jnp.array([R[0, 2] - R[2, 0], R[0, 1] + R[1, 0], 1 + 2 * R[1, 1] - tr, R[1, 2] + R[2, 1]])
    qz = jnp.array([R[1, 0] - R[0, 1], R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], 1 + 2 * R[2, 2] - tr])
    q = jnp.stack([qw, qx, qy, qz])[i]
    return qcanon(q / jnp.linalg.norm(q))


def q_between(src, dst):
    """PX4 Quaternion(src, dst): shortest rotation taking src to dst"""
    cr = jnp.cross(src, dst); dt = src @ dst
    q = jnp.concatenate([jnp.atleast_1d(dt + jnp.sqrt((src @ src) * (dst @ dst))), cr])
    # 180 deg case: rotate about an axis orthogonal to src
    ax = jnp.where(jnp.abs(src[0]) < jnp.abs(src[1]),
                   jnp.where(jnp.abs(src[0]) < jnp.abs(src[2]), jnp.array([1.0, 0, 0]), jnp.array([0, 0, 1.0])),
                   jnp.where(jnp.abs(src[1]) < jnp.abs(src[2]), jnp.array([0, 1.0, 0]), jnp.array([0, 0, 1.0])))
    q180 = jnp.concatenate([jnp.zeros(1), jnp.cross(src, ax)])
    q = jnp.where((jnp.linalg.norm(cr) < 1e-5) & (dt < 0), q180, q)
    return q / jnp.linalg.norm(q)


# ---------------------------------------------------------------- controller pieces
def make_controller(p, h):
    K_pos, Kvp, Kvi, Kvd = (jnp.array(v) for v in (p.K_pos, p.K_vel_p, p.K_vel_i, p.K_vel_d))
    K_att, rate_max = jnp.array(p.K_att), jnp.array(p.rate_max)
    Krp, Kri, Krd, rlim = (jnp.array(v) for v in (p.K_rate_p, p.K_rate_i, p.K_rate_d, p.rate_int_lim))
    mix = jnp.array(p.mix)
    dt_pos, dt_att, dt_rate = 1 / p.f_pos, 1 / p.f_att, 1 / p.f_rate
    n_pos, n_att, n_rate = (int(round(1 / (f * h))) for f in (p.f_pos, p.f_att, p.f_rate))
    a_veld = 1 - np.exp(-2 * np.pi * p.veld_lp * dt_pos)
    a_dg = 1 - np.exp(-2 * np.pi * p.dgyro_lp * dt_rate)
    hov = p.thr_hover

    def init_state(pos, R):
        return dict(vel_int=jnp.zeros(3), vel_prev=jnp.zeros(3), vel_dot=jnp.zeros(3),
                    thr=jnp.array(hov), R_sp=jnp.asarray(R), rate_sp=jnp.zeros(3),
                    rate_int=jnp.zeros(3), rate_prev=jnp.zeros(3), ang_acc=jnp.zeros(3),
                    torque=jnp.zeros(3), u=jnp.full(4, hov), T_mot=jnp.full(4, hov * p.T_max),
                    rc_prev=jnp.asarray(pos), acc_sp=jnp.zeros(3), vel_sp=jnp.zeros(3), sat=jnp.array(0.0))

    def limit_tilt(bz):
        cos_t = bz[2]
        ang = jnp.arccos(jnp.clip(cos_t, -1, 1))
        hor = jnp.array([bz[0], bz[1], 0.0])
        hn = jnp.sqrt(hor @ hor + 1e-30)
        lim = jnp.array([jnp.sin(p.tilt_max) * bz[0] / hn, jnp.sin(p.tilt_max) * bz[1] / hn, jnp.cos(p.tilt_max)])
        return jnp.where(ang > p.tilt_max, lim, bz)

    def position_loop(cs, pos, vel, ref):
        pos_sp, vel_ff, acc_ff = ref
        vel_sp = (pos_sp - pos) * K_pos + vel_ff
        vxy = vel_sp[:2]; nxy = jnp.linalg.norm(vxy)
        vxy = jnp.where(nxy > p.vel_xy_max, vxy * p.vel_xy_max / (nxy + 1e-30), vxy)
        vel_sp = jnp.concatenate([vxy, jnp.clip(vel_sp[2:], -p.vel_up_max, p.vel_dn_max)])
        vel_err = vel_sp - vel
        vel_dot = cs["vel_dot"] + a_veld * ((vel - cs["vel_prev"]) / dt_pos - cs["vel_dot"])
        acc_sp = Kvp * vel_err + cs["vel_int"] - Kvd * vel_dot + acc_ff
        # acceleration -> thrust vector (PositionControl::_accelerationControl)
        bz = jnp.array([-acc_sp[0], -acc_sp[1], G0]); bz = limit_tilt(bz / jnp.linalg.norm(bz))
        coll = acc_sp[2] * (hov / G0) - hov
        coll = coll / bz[2]
        coll = jnp.minimum(coll, -p.thr_min)
        thr = bz * coll
        # saturation, vertical priority
        tz = jnp.maximum(thr[2], -p.thr_max)
        txy_max = jnp.sqrt(jnp.maximum(p.thr_max**2 - tz**2, 0.0))
        txy = thr[:2]; ntxy = jnp.linalg.norm(txy)
        txy = jnp.where(ntxy > txy_max, txy / (ntxy + 1e-30) * txy_max, txy)
        thr = jnp.concatenate([txy, tz[None]])
        # anti-reset windup, horizontal (tracking) and vertical (stop integrating)
        acc_prod = txy * (G0 / hov)
        exy = vel_err[:2]
        exy = jnp.where(acc_sp[:2] @ acc_sp[:2] > acc_prod @ acc_prod, exy - 2.0 / Kvp[0] * (acc_sp[:2] - acc_prod), exy)
        ez = vel_err[2]
        ez = jnp.where(((tz >= -p.thr_min) & (ez >= 0)) | ((tz <= -p.thr_max) & (ez <= 0)), 0.0, ez)
        vel_int = cs["vel_int"] + jnp.concatenate([exy, ez[None]]) * Kvi * dt_pos
        vel_int = vel_int.at[2].set(jnp.clip(vel_int[2], -G0, G0))
        # thrust vector + yaw (0) -> attitude setpoint (ControlMath::thrustToAttitude)
        tn = jnp.linalg.norm(thr)
        body_z = -thr / tn
        y_c = jnp.array([0.0, 1.0, 0.0])                    # yaw setpoint 0 (north)
        body_x = jnp.cross(y_c, body_z); body_x = body_x / jnp.linalg.norm(body_x)
        body_y = jnp.cross(body_z, body_x)
        R_sp = jnp.stack([body_x, body_y, body_z], 1)
        return dict(cs, vel_int=vel_int, vel_prev=vel, vel_dot=vel_dot, thr=tn, R_sp=R_sp,
                    acc_sp=acc_sp, vel_sp=vel_sp)

    def attitude_loop(cs, R):
        q = R2q(R); qd = R2q(cs["R_sp"])
        e_z, e_zd = R[:, 2], cs["R_sp"][:, 2]
        qr = q_between(e_z, e_zd)
        degen = (jnp.abs(qr[1]) > 1 - 1e-5) | (jnp.abs(qr[2]) > 1 - 1e-5)
        qd_red = jnp.where(degen, qd, qmul(qr, q))
        qmx = qcanon(qmul(qconj(qd_red), qd))
        q0, q3 = jnp.clip(qmx[0], -1, 1), jnp.clip(qmx[3], -1, 1)
        qd = qmul(qd_red, jnp.array([jnp.cos(p.yaw_w * jnp.arccos(q0)), 0.0, 0.0, jnp.sin(p.yaw_w * jnp.arcsin(q3))]))
        qe = qcanon(qmul(qconj(q), qd))
        rate_sp = jnp.clip(2.0 * qe[1:] * K_att, -rate_max, rate_max)
        return dict(cs, rate_sp=rate_sp)

    def rate_loop(cs, Om):
        err = cs["rate_sp"] - Om
        ang_acc = cs["ang_acc"] + a_dg * ((Om - cs["rate_prev"]) / dt_rate - cs["ang_acc"])
        torque = Krp * err + cs["rate_int"] - Krd * ang_acc
        i_fac = jnp.maximum(0.0, 1.0 - (err / np.radians(400.0)) ** 2)
        rate_int = jnp.clip(cs["rate_int"] + i_fac * Kri * err * dt_rate, -rlim, rlim)
        torque = jnp.clip(torque, -1.0, 1.0)
        u, sat = allocate(torque, cs["thr"])
        return dict(cs, rate_int=rate_int, rate_prev=Om, ang_acc=ang_acc, torque=torque, u=u, sat=sat)

    def desat_gain(vec, u, umax):
        ok = jnp.abs(vec) > 1e-7
        v = jnp.where(ok, vec, 1.0)
        k_lo = jnp.where(ok & (u < 0.0), (0.0 - u) / v, 0.0)
        k_hi = jnp.where(ok & (u > umax), (umax - u) / v, 0.0)
        ks = jnp.concatenate([k_lo, k_hi])
        return jnp.minimum(jnp.min(ks), 0.0) + jnp.maximum(jnp.max(ks), 0.0)

    def desaturate(u, vec, inc_only=False, umax=1.0):
        for fac in (1.0, 0.5):
            g = desat_gain(vec, u, umax)
            if inc_only:
                g = jnp.maximum(g, 0.0)
            u = u + fac * g * vec
        return u

    def allocate(torque, thr):
        """ControlAllocationSequentialDesaturation::mixAirmodeDisabled"""
        ctrl = jnp.array([torque[0], torque[1], torque[2], -thr])
        roll, pitch, yaw, tz = mix[:, 0], mix[:, 1], mix[:, 2], mix[:, 3]
        u = roll * ctrl[0] + pitch * ctrl[1] + tz * ctrl[3]
        u = desaturate(u, tz, True)
        u = desaturate(u, roll)
        u = desaturate(u, pitch)
        u = u + yaw * ctrl[2]
        u = desaturate(u, yaw, False, 1.15)
        u = desaturate(u, tz, True)
        sat = jnp.any((u < -1e-9) | (u > 1 + 1e-9)).astype(jnp.float64)
        return jnp.clip(u, 0.0, 1.0), sat

    def motors(cs):
        Tc = cs["u"] * p.T_max
        tau = jnp.where(Tc > cs["T_mot"], p.tau_up, p.tau_dn)
        T = cs["T_mot"] + (1 - jnp.exp(-h / tau)) * (Tc - cs["T_mot"])
        return dict(cs, T_mot=T)

    rxy = jnp.array(p.rotor_xy); spin = jnp.array(p.spin)

    def wrench(T_mot):
        """total thrust [N] along -z_b and body torque about the CoM [N m] from the four rotors"""
        tau = jnp.array([jnp.sum(-rxy[:, 1] * T_mot), jnp.sum(rxy[:, 0] * T_mot), jnp.sum(spin * p.km * T_mot)])
        return jnp.sum(T_mot), tau

    def update(cs, k, rc, R, Om, ref):
        """one integrator step of the flight stack: loops at their rates, then motor lag"""
        vel = (rc - cs["rc_prev"]) / h
        cs = lax.cond(k % n_pos == 0, lambda c: position_loop(c, rc, vel, ref), lambda c: c, cs)
        cs = lax.cond(k % n_att == 0, lambda c: attitude_loop(c, R), lambda c: c, cs)
        cs = lax.cond(k % n_rate == 0, lambda c: rate_loop(c, Om), lambda c: c, cs)
        cs = motors(dict(cs, rc_prev=rc))
        return cs

    return dict(init_state=init_state, update=update, wrench=wrench, allocate=allocate,
                n=(n_pos, n_att, n_rate))
