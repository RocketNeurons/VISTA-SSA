"""The rollout planner: the scheduler with look-ahead.

Phases II and III (Rollout) plan on the catalogue view of the objects in the sensors' shortlists, their estimates,
covariances and look-ahead terms, never on the true state. The functions below reproduce the simulator's physics for
that view: motion of sensors and estimates, rate-limited slews, Earth occlusion, detection probability with the
boresight on the estimate, the predicted gain of one measurement and the filter update. Arrays are float64.
Phase I (SimRollout) plans on exact copies of the environment, since its catalogue is the whole state.
"""
import numpy as np
from scipy.special import erf

MU = 398600.4418
EARTH_ROT_RATE = 7.2921159e-5   # rad/s, the simulator's EARTH_ROT_RATE
R_EARTH = 6371.0
ARCSEC = 4.8481368e-6


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def advance(pos, vel, dt):
    """Velocity Verlet under two-body gravity, one step of dt seconds."""
    acc = -MU * pos / np.linalg.norm(pos, axis=-1, keepdims=True) ** 3
    pos = pos + vel * dt + 0.5 * acc * dt * dt
    acc2 = -MU * pos / np.linalg.norm(pos, axis=-1, keepdims=True) ** 3
    return pos, vel + 0.5 * (acc + acc2) * dt


def slew(bore, target, max_rate, dt):
    """Rotate unit boresights (n,3) towards unit targets (n,3) by at most max_rate * dt (the simulator's slew_sensor)."""
    dot = np.clip(np.einsum('nd,nd->n', bore, target), -1.0, 1.0)
    ang = np.arccos(dot)
    step = np.minimum(ang, max_rate * dt)
    axis = np.cross(bore, target)
    norm = np.linalg.norm(axis, axis=-1, keepdims=True)
    alt = np.where(np.abs(bore[:, :1]) < 0.9, np.stack([np.zeros_like(bore[:, 0]), -bore[:, 2], bore[:, 1]], -1),
                   np.stack([bore[:, 2], np.zeros_like(bore[:, 0]), -bore[:, 0]], -1))
    axis = np.where(norm < 1e-12, alt, axis)
    axis = unit(axis)
    c, s = np.cos(step)[:, None], np.sin(step)[:, None]
    kdv = np.einsum('nd,nd->n', axis, bore)[:, None]
    out = bore * c + np.cross(axis, bore) * s + axis * kdv * (1 - c)
    return np.where((ang < 1e-6)[:, None], bore, unit(out))


def occluded(obs_pos, tgt_pos):
    """Earth blocks the segment between observers and targets (broadcast over leading axes)."""
    d = tgt_pos - obs_pos
    a = np.maximum(np.sum(d * d, -1), 1e-12)
    b = 2.0 * np.sum(obs_pos * d, -1)
    t = -b / (2 * a)
    c = np.sum(obs_pos * obs_pos, -1) - R_EARTH ** 2
    return (t > 0) & (t < 1) & (c - b * b / (4 * a) < 0)


def los_basis(u):
    """The simulator's image-plane axes for unit lines of sight u (..., 3)."""
    h0 = (np.abs(u[..., 0]) < 0.9).astype(float)
    h1 = 1.0 - h0
    a = np.stack([-u[..., 2] * h1, u[..., 2] * h0, u[..., 0] * h1 - u[..., 1] * h0], -1)
    a = unit(a)
    return a, np.cross(u, a)


def detection_prob(los, rho, P, fov):
    """Probability the true object is inside the FoV with the boresight on the estimate (simulator detection_prob).
    los (..., 3) unit, rho (...) km, P (..., 6, 6), fov (...) half-angle in radians."""
    a, b = los_basis(los)
    Prr = P[..., :3, :3]
    d2 = rho * rho
    saa = np.einsum('...i,...ij,...j->...', a, Prr, a) / d2
    sbb = np.einsum('...i,...ij,...j->...', b, Prr, b) / d2
    sab = np.einsum('...i,...ij,...j->...', a, Prr, b) / d2
    tr = 0.5 * (saa + sbb)
    disc = np.sqrt(np.maximum(tr * tr - (saa * sbb - sab * sab), 0.0))
    l1, l2 = np.maximum(tr + disc, 1e-16), np.maximum(tr - disc, 1e-16)
    hw = fov * 0.88622693
    return erf(hw / np.sqrt(2 * l1)) * erf(hw / np.sqrt(2 * l2))


def horizon_terms(P, hw, tau, sigma_a):
    """P w_x (..., 3, 6) and sigma_x (..., 3) of the uncertainty predicted tau s ahead (simulator look-ahead cache)."""
    w = hw[..., 9:].reshape(hw.shape[:-1] + (3, 6))
    Pw = np.einsum('...ij,...xj->...xi', P, w)
    q = sigma_a * sigma_a * tau ** 3 / 3.0
    var = q + np.einsum('...xi,...xi->...x', w, Pw)
    return Pw, np.sqrt(np.maximum(var, 0.0))


def gain(los, rho, P, hw, tau, sigma_a, angle_sigma_arcsec):
    """Drop of sigma_R + sigma_T + sigma_N predicted tau s ahead from one angles-only measurement (eig_angles)."""
    a, b = los_basis(los)
    sm2 = (angle_sigma_arcsec * ARCSEC * rho) ** 2
    Prr = P[..., :3, :3]
    Pa, Pb = np.einsum('...ij,...j->...i', Prr, a), np.einsum('...ij,...j->...i', Prr, b)
    s11 = np.sum(a * Pa, -1) + sm2
    s12 = np.sum(a * Pb, -1)
    s22 = np.sum(b * Pb, -1) + sm2
    det = s11 * s22 - s12 * s12
    ok = det > 1e-30
    det = np.where(ok, det, 1.0)
    i11, i12, i22 = s22 / det, -s12 / det, s11 / det
    Pw, sig = horizon_terms(P, hw, tau, sigma_a)
    c0 = np.einsum('...xi,...i->...x', Pw[..., :3], a)
    c1 = np.einsum('...xi,...i->...x', Pw[..., :3], b)
    red = c0 * c0 * i11[..., None] + 2 * c0 * c1 * i12[..., None] + c1 * c1 * i22[..., None]
    post = np.sqrt(np.maximum(sig * sig - red, 0.0))
    return np.where(ok, np.sum(sig - post, -1), 0.0)


def radar_rows(los, rho, range_sigma, angle_sigma_rad):
    """Measurement rows (along, across, across) and noise variances of a radar fix (range + both angles)."""
    a, b = los_basis(los)
    H = np.stack([los, a, b], -2)
    sc2 = (angle_sigma_rad * rho) ** 2
    return H, np.stack([np.full_like(sc2, range_sigma ** 2), sc2, sc2], -1)


def gain_radar(los, rho, P, hw, tau, sigma_a, range_sigma, angle_sigma_rad):
    """gain() for a radar fix (eig_radar): range and both angles."""
    H, Rd = radar_rows(los, rho, range_sigma, angle_sigma_rad)
    S = np.einsum('...ki,...ij,...lj->...kl', H, P[..., :3, :3], H) + Rd[..., :, None] * np.eye(3)
    Si = np.linalg.inv(S)
    Pw, sig = horizon_terms(P, hw, tau, sigma_a)
    c = np.einsum('...xi,...ki->...xk', Pw[..., :3], H)
    red = np.einsum('...xk,...kl,...xl->...x', c, Si, c)
    return np.sum(sig - np.sqrt(np.maximum(sig * sig - red, 0.0)), -1)


def update_radar(los, rho, P, range_sigma, angle_sigma_rad):
    """Joseph-form radar update of P (..., 6, 6) (ekf_update_radar)."""
    H3, Rd = radar_rows(los, rho, range_sigma, angle_sigma_rad)
    H = np.zeros(P.shape[:-2] + (3, 6))
    H[..., :3] = H3
    R = Rd[..., :, None] * np.eye(3)
    S = H @ P @ np.swapaxes(H, -1, -2) + R
    K = P @ np.swapaxes(H, -1, -2) @ np.linalg.inv(S)
    M = np.eye(6) - K @ H
    return M @ P @ np.swapaxes(M, -1, -2) + K @ R @ np.swapaxes(K, -1, -2)


def below(obs_pos, tgt_pos, sin_min):
    """Target under a ground sensor's minimum elevation (broadcast over leading axes)."""
    d = tgt_pos - obs_pos
    return np.sum(d * unit(obs_pos), -1) < sin_min * np.maximum(np.linalg.norm(d, axis=-1), 1e-12)


def update(los, rho, P, angle_sigma_arcsec):
    """Joseph-form angles-only update of P (..., 6, 6) along lines of sight los (..., 3)."""
    a, b = los_basis(los)
    sm = angle_sigma_arcsec * ARCSEC * rho
    H = np.zeros(P.shape[:-2] + (2, 6))
    H[..., 0, :3], H[..., 1, :3] = a, b
    S = H @ P @ np.swapaxes(H, -1, -2)
    S[..., 0, 0] += sm * sm
    S[..., 1, 1] += sm * sm
    K = P @ np.swapaxes(H, -1, -2) @ np.linalg.inv(S)
    M = np.eye(6) - K @ H
    return M @ P @ np.swapaxes(M, -1, -2) + (sm * sm)[..., None, None] * (K @ np.swapaxes(K, -1, -2))


class Rollout:
    """The scheduler with look-ahead (rollout with the scheduler as base policy).

    At every decision the candidate joint assignments are the scheduler's own and, for each sensor, its next `branch`
    best picks with the other sensors re-assigned around them. Each candidate is simulated `horizon` steps ahead, with
    the scheduler deciding the later steps: estimates and sensors move, sensors slew at the maximum rate, an attempt
    happens when the estimate is inside the field of view after the slew and the Earth does not block it, and it is
    credited with detection probability x predicted gain, the scheduler's own value. An attempted object's covariance
    becomes the detection-weighted mix of the updated and the prior one. The candidate with the largest summed credit
    is executed. The scheduler's assignment wins ties, so with branch = 0 this is the scheduler. At a rotating ground
    site the site turns with the Earth during the look-ahead, and a telescope's detection probability carries the
    brightness factor of its token, held at its decision-time value.
    """

    def __init__(self, cfg, binding, horizon=12, branch=2, pd_power=1.0):
        from .classical import Scheduler
        self.cfg, self.binding = cfg, binding
        self.base = Scheduler(cfg, 'phase2', pd_power=pd_power)
        self.pd_power = float(pd_power)
        if int(cfg.get('catalogue_sync_steps', 0)) > 0:
            raise ValueError('the rollout planner simulates the shared catalogue; it is not defined with '
                             'catalogue_sync_steps > 0')
        self.n, self.k = int(cfg['num_agents']), int(cfg['rso_top_k'])
        self.dt, self.tau = float(cfg['dt']), float(cfg['eig_horizon'])
        self.sa, self.asig = float(cfg['ekf_sigma_a']), float(cfg['angle_sigma_arcsec'])
        self.horizon, self.branch = int(horizon), int(branch)
        self.earth_mask = bool(cfg.get('enable_earth_mask', 1))
        # ground sites: radar sensors (modality 1) and a minimum elevation
        self.ground = bool(int(cfg.get('ground_sensor', 0)))
        el = float(cfg.get('min_elevation_deg', 0.0) or 0.0)
        self.sin_min = np.sin(np.radians(el)) if self.ground and el > 0 else None
        self.rsig = float(cfg.get('radar_range_sigma_km', 0.02))
        # ground sites turn with the Earth during the look-ahead, and a telescope's detection probability carries the
        # brightness factor of its token (held at its decision-time value over the horizon)
        self.rotate = self.ground
        self.lit = self.ground
        self.rang = np.radians(float(cfg.get('radar_angle_sigma_deg', 0.02)))

    def reset(self):
        self.base.reset()

    def _assign(self, score, inv, m):
        """Joint assignment maximising the summed score, one sensor per object (as the scheduler's _assign);
        inv maps each (sensor, slot) to a pool column, unique within a sensor's shortlist."""
        from scipy.optimize import linear_sum_assignment
        n, k = score.shape
        value = np.full((n, m), -1e18)
        slot = np.full((n, m), -1, np.int64)
        ok = np.isfinite(score)
        aa, ss = np.nonzero(ok)
        value[aa, inv[aa, ss]] = score[aa, ss]
        slot[aa, inv[aa, ss]] = ss
        act = np.full(n, -1, np.int64)
        if not ok.any():
            return act
        rows, cols = linear_sum_assignment(-value)
        good = value[rows, cols] > -1e17
        act[rows[good]] = slot[rows[good], cols[good]]
        return act

    def act(self, obs, ids, num_actions, env):
        n, k, dt = self.n, self.k, self.dt
        idle = k if num_actions == k + 1 else k - 1
        a0 = self.base.act(obs, ids, num_actions).astype(np.int64)
        a0 = np.where(a0 == idle, -1, a0)
        score0 = self.base.last_score.copy()
        mult = self.base.last_mult
        if self.branch <= 0:
            return np.where(a0 >= 0, a0, idle).astype(np.int32)
        uniq, inv = np.unique(ids, return_inverse=True)
        inv = inv.reshape(n, k)
        # root candidates: the scheduler's assignment, then each sensor's next best picks with the rest re-assigned
        roots = [a0]
        order = np.argsort(-np.where(np.isfinite(score0), score0, -np.inf), axis=1)
        for a in range(n):
            alts = [s for s in order[a] if np.isfinite(score0[a, s]) and s != a0[a]][:self.branch]
            for s in alts:
                sc = score0.copy()
                g = ids[a, s]
                sc[ids == g] = -np.inf
                sc[a] = -np.inf
                rest = self._assign(sc, inv, uniq.size)
                rest[a] = s
                roots.append(rest)
        roots = np.unique(np.stack(roots), axis=0, return_index=True)
        roots = roots[0][np.argsort(roots[1])]          # keep the scheduler's assignment first
        if len(roots) == 1:
            return np.where(a0 >= 0, a0, idle).astype(np.int32)
        pd_tok = None
        if self.lit:
            off = 12 + 7 * (n - 1)
            pd_tok = obs[:, off:off + k * 19].reshape(-1, k, 19)[:, :, 13].astype(np.float64)
        value = self._simulate(roots, uniq, inv, score0, mult, env, pd_tok)
        best = int(np.argmax(value - 1e-9 * np.arange(len(value))))   # ties -> earlier (scheduler first)
        act = roots[best]
        self.last = dict(options=len(roots), chosen=best, gain=float(value[best] - value[0]))
        return np.where(act >= 0, act, idle).astype(np.int32)

    def _simulate(self, roots, uniq, inv, score0, mult, env, pd_tok=None):
        n, k, dt, H, O = self.n, self.k, self.dt, self.horizon, len(roots)
        flat = np.ascontiguousarray(uniq.astype(np.int32))
        cat = np.empty((flat.size, 69), np.float32)
        sat = np.empty((n, 12), np.float32)
        self.binding.vec_catalogue(env.c_envs, flat, cat, sat)
        cat, sat = cat.astype(np.float64), sat.astype(np.float64)
        opos, ovel = cat[:, :3], cat[:, 3:6]
        P = np.broadcast_to(cat[:, 6:42].reshape(-1, 6, 6), (O,) + (flat.size, 6, 6)).copy()
        hw = cat[:, 42:]
        spos, svel, bore = sat[:, :3], sat[:, 3:6], np.broadcast_to(unit(sat[:, 6:9]), (O, n, 3)).copy()
        fov, rate = sat[:, 9], sat[:, 10]
        radar = sat[:, 11] > 0.5
        allowed = np.isfinite(score0)                   # tabu and infeasible stay out for the whole rollout
        mobj = np.ones(flat.size)
        mobj[inv] = mult                                # the scheduler's miss memory, per object
        value = np.zeros(O)
        act = roots.copy()
        light = np.ones((n, k))                         # brightness factor per (sensor, slot); 1 for radars
        if pd_tok is not None:
            d0 = opos[inv] - spos[:, None]
            rho0 = np.linalg.norm(d0, axis=-1)
            pd0 = detection_prob(d0 / rho0[..., None], rho0, P[0][inv], fov[:, None])
            ratio = np.where(pd0 > 1e-6, pd_tok / np.maximum(pd0, 1e-12), 1.0)
            light = np.where(radar[:, None], 1.0, np.clip(ratio, 0.0, 1.0))
        for h in range(H):
            if h > 0:
                # the scheduler's choice on the simulated state at time t_h
                d = opos[inv] - spos[:, None]                                  # (n, k, 3)
                rho = np.linalg.norm(d, axis=-1)
                los = d / rho[..., None]
                ang = np.arccos(np.clip(np.einsum('ond,nkd->onk', bore, los), -1, 1))
                tacq = np.maximum(ang - fov[None, :, None], 0) / rate[None, :, None]
                Pk = P[:, inv]                                                 # (O, n, k, 6, 6)
                pd = detection_prob(los[None], rho[None], Pk, fov[None, :, None])
                gk = gain(los[None], rho[None], Pk, hw[inv][None], self.tau, self.sa, self.asig)
                if radar.any():
                    gr = gain_radar(los[None], rho[None], Pk, hw[inv][None], self.tau, self.sa, self.rsig, self.rang)
                    gk = np.where(radar[None, :, None], gr, gk)
                feas = allowed & (~occluded(spos[:, None], opos[inv]) if self.earth_mask else allowed)
                if self.sin_min is not None:
                    feas = feas & ~below(spos[:, None], opos[inv], self.sin_min)
                sc = np.where(feas[None], (pd * light[None]) ** self.pd_power * mult[None] * gk / (dt + tacq), -np.inf)
                act = np.stack([self._assign(sc[o], inv, uniq.size) for o in range(O)])
            # the step: everything moves, sensors slew to their target's estimate, attempts are credited
            opos, ovel = advance(opos, ovel, dt)
            if not self.ground:
                spos, svel = advance(spos, svel, dt)
            elif self.rotate:
                c, s_ = np.cos(EARTH_ROT_RATE * dt), np.sin(EARTH_ROT_RATE * dt)
                spos = np.stack([c * spos[:, 0] - s_ * spos[:, 1], s_ * spos[:, 0] + c * spos[:, 1], spos[:, 2]], -1)
            has = act >= 0
            tgt = inv[np.arange(n)[None], np.maximum(act, 0)]                  # (O, n) pool index
            d = opos[tgt] - spos[None]
            rho = np.linalg.norm(d, axis=-1)
            los = d / rho[..., None]
            nb = slew(bore.reshape(-1, 3), los.reshape(-1, 3), np.repeat(rate[None], O, 0).reshape(-1), dt).reshape(O, n, 3)
            bore = np.where(has[..., None], nb, bore)
            inside = np.einsum('ond,ond->on', bore, los) >= np.cos(fov)[None]
            if self.earth_mask:
                inside &= ~occluded(spos[None], opos[tgt])
            if self.sin_min is not None:
                inside &= ~below(spos[None], opos[tgt], self.sin_min)
            hit = has & inside
            if not hit.any():
                continue
            oo, aa = np.nonzero(hit)
            jj = tgt[oo, aa]
            Pj = P[oo, jj]
            pd = detection_prob(los[oo, aa], rho[oo, aa], Pj, fov[aa]) * mobj[jj] * light[aa, act[oo, aa]]
            gj = gain(los[oo, aa], rho[oo, aa], Pj, hw[jj], self.tau, self.sa, self.asig)
            post = update(los[oo, aa], rho[oo, aa], Pj, self.asig)
            rad = radar[aa]
            if rad.any():
                gj = np.where(rad, gain_radar(los[oo, aa], rho[oo, aa], Pj, hw[jj], self.tau, self.sa, self.rsig, self.rang), gj)
                post = np.where(rad[:, None, None], update_radar(los[oo, aa], rho[oo, aa], Pj, self.rsig, self.rang), post)
            np.add.at(value, oo, pd * gj)
            P[oo, jj] = pd[:, None, None] * post + (1 - pd[:, None, None]) * Pj
        return value


class SimRollout:
    """Rollout of the classical scheduler on an exact copy of the environment, for phases whose catalogue is the whole
    state (Phase I: the sensor points at the true object and a step draws no random numbers).

    The candidates are the scheduler's assignment and, for each sensor, its next `branch` best picks (a teammate on
    the same object is idled). Each candidate is applied to a copy of the env restored from a state snapshot and
    simulated `horizon` steps with the scheduler deciding the later steps; it is scored by the catalogue mean
    uncertainty summed over those steps (the evaluation metric). The scheduler's assignment wins ties, so with
    branch = 0 this is the scheduler.
    """

    def __init__(self, cfg, binding, phase, opt, horizon=12, branch=2):
        from .classical import scheduler_from
        self.cfg, self.binding, self.phase = cfg, binding, phase
        self.base = scheduler_from(cfg, phase, opt)
        self.sim = scheduler_from(cfg, phase, opt)
        self.n, self.k = int(cfg['num_agents']), int(cfg['rso_top_k'])
        self.horizon, self.branch = int(horizon), int(branch)
        self.copies, self.count = None, 0

    def reset(self):
        self.base.reset()

    def _copies(self, env, count):
        if self.count < count:
            if self.copies is not None:
                self.copies.close()
            kw = {a: b for a, b in self.cfg.items() if not a.startswith('classical_')}
            kw.update(num_envs=count, max_steps=10 ** 9, report_interval=10 ** 9)
            self.copies, self.count = type(env)(**kw), count
            self.copies.reset(seed=0)
            self.snap = np.empty(self.binding.vec_snapshot_size(env.c_envs), np.uint8)
            self.u = np.empty((count, int(self.cfg['num_rso'])), np.float32)
            self.age = np.empty_like(self.u)
        return self.copies

    def act(self, obs, ids, num_actions, env):
        n, k = self.n, self.k
        idle = k if num_actions == k + 1 else k - 1
        a0 = self.base.act(obs, ids, num_actions).astype(np.int64)
        score = self.base.last_score
        roots = [a0]
        for a in range(n):
            order = np.argsort(-np.where(np.isfinite(score[a]), score[a], -np.inf))
            for s in [s for s in order if np.isfinite(score[a, s]) and s != a0[a]][:self.branch]:
                r = a0.copy()
                r[[b for b in range(n) if b != a and r[b] != idle and ids[b, r[b]] == ids[a, s]]] = idle
                r[a] = s
                roots.append(r)
        self.last = dict(options=len(roots), chosen=0)
        if len(roots) == 1:
            return a0.astype(np.int32)
        O = len(roots)
        cp = self._copies(env, O)
        self.binding.vec_snapshot_save(env.c_envs, 0, self.snap)
        for o in range(O):
            self.binding.vec_snapshot_load(cp.c_envs, o, self.snap)
        self.sim.reset()
        u = self.u[:O]
        value = np.zeros(O)
        acts = np.stack(roots)
        for h in range(self.horizon):
            if h > 0:
                view = cp.observations.reshape(self.count, n, -1)
                acts = np.stack([self.sim.act(view[o], ids, num_actions) for o in range(O)])
            step = np.full((self.count, n), idle, np.int32)
            step[:O] = acts
            cp.step(step.reshape(-1))
            self.binding.vec_rso_state(cp.c_envs, self.u, self.age)
            value += u.mean(1)
        best = int(np.argmin(value + 1e-9 * np.arange(O)))   # ties -> earlier (scheduler first)
        self.last = dict(options=O, chosen=best, gain=float(value[0] - value[best]))
        return roots[best].astype(np.int32)


def rollout_from(cfg_kw, binding, opt, phase='phase2'):
    """The rollout planner with every [classical] option of the config (evaluation and imitation)."""
    if phase == 'phase1':
        return SimRollout(cfg_kw, binding, phase, opt, horizon=opt.get('rollout_horizon', 12),
                          branch=opt.get('rollout_branch', 2))
    return Rollout(cfg_kw, binding, horizon=opt.get('rollout_horizon', 12), branch=opt.get('rollout_branch', 2),
                   pd_power=opt.get('pd_power', 1.0))
