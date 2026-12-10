"""The classical scheduler: expected uncertainty reduction per unit time, sensors assigned jointly.

The scheduler sees exactly what the policies see, the candidate tokens of each sensor, and never the true state.
Each sensor scores its candidates by the uncertainty one measurement would remove divided by the time it takes
(one decision step plus the slew that brings the object into the field of view). The sensors are then assigned
jointly, at most one sensor per object, by solving a linear assignment. The plan is redone at every step.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

TOKEN = 19   # values per candidate token


def candidate_tokens(obs, n, k):
    """The K candidate tokens of each sensor, (sensors, K, 19). They follow the ego and teammate tokens."""
    start = 12 + 7 * (n - 1)
    return obs[:, start:start + k * TOKEN].reshape(-1, k, TOKEN)


def decode(obs, cfg, phase):
    """Uncertainty, catalogue age, feasibility, measurement quality and relative position of each candidate."""
    n, k = int(cfg['num_agents']), int(cfg['rso_top_k'])
    tokens = candidate_tokens(obs, n, k)
    valid = ~np.all(tokens == -1, axis=-1)
    # Phase I squashes every feature with tanh, the other phases do not
    raw = tokens if phase == 'phase2' else np.arctanh(np.clip(tokens, -.999999, .999999))
    sigma = np.expm1(raw[:, :, 6:9]) * cfg['obs_u_norm']
    age = np.expm1(raw[:, :, 10]) * cfg['obs_age_norm']
    rel = raw[:, :, :3] * cfg['obs_dist_norm']
    distance = np.linalg.norm(rel, axis=-1)
    if phase == 'phase2':
        # line of sight blocked by the Earth, out of range, below the elevation mask or not lit
        pos = obs[:, None, :3] * cfg['obs_dist_norm']
        t = -np.sum(pos * rel, axis=-1) / np.maximum(np.sum(rel * rel, axis=-1), 1e-12)
        closest = pos + np.clip(t, 0, 1)[:, :, None] * rel
        occulted = (t > 0) & (t < 1) & (np.sum(closest * closest, axis=-1) < 6371.0 ** 2)
        feasible = valid.copy()
        if cfg.get('enable_earth_mask', 1):
            feasible &= ~occulted
        if cfg.get('enable_range_mask', 0):
            feasible &= distance <= cfg['max_obs_range']
        if int(cfg.get('ground_sensor', 0)) and float(cfg.get('min_elevation_deg', 0)) > 0:
            up = pos / np.maximum(np.linalg.norm(pos, axis=-1, keepdims=True), 1e-9)
            sin_el = np.sum(rel * up, axis=-1) / np.maximum(distance, 1e-9)
            feasible &= sin_el >= np.sin(np.radians(float(cfg['min_elevation_deg'])))
        if int(cfg.get('ground_sensor', 0)):
            feasible &= tokens[:, :, 12] > .5   # the environment's observable flag (dark site, sunlit object)
    else:
        feasible = valid & (tokens[:, :, 12] > .5)
    # Phase I tokens carry the geometric quality, the other phases measure at full quality
    quality = tokens[:, :, 13] if phase == 'phase1' else np.ones_like(age)
    return sigma, age, feasible, quality, rel


def one_step_gain(sigma, quality, meas_sigma):
    """Drop of sigma_R + sigma_T + sigma_N from one position measurement of the given noise and quality."""
    noise = meas_sigma / np.maximum(quality, .05)
    posterior = sigma * noise[:, :, None] / np.sqrt(sigma * sigma + noise[:, :, None] ** 2 + 1e-12)
    return (sigma - posterior).sum(axis=-1)


def quality_on_target(obs, cfg, distance, quality):
    """Phase I: the token carries the quality inside the field of view only, so it is recomputed from range and
    object size with the boresight on the object, as the environment does."""
    k = int(cfg['rso_top_k'])
    size = candidate_tokens(obs, int(cfg['num_agents']), k)[:, :, 11] * 10.0
    wd, wa, ws = cfg['quality_dist_weight'], cfg['quality_angle_weight'], cfg['quality_size_weight']
    q = (wd * (1 - np.clip(distance / cfg['max_obs_range'], 0, 1)) + wa
         + ws * np.clip(size, 0.1, 10.0) / 10.0) / max(wd + wa + ws, 1e-9)
    return np.clip(q, 0, 1)


def acquisition_time(bore, rel, fov_deg, slew_dps):
    """Seconds for each boresight to bring each candidate into its field of view at the maximum slew rate."""
    rel = rel.astype(np.float64)
    u = rel / np.maximum(np.linalg.norm(rel, axis=-1, keepdims=True), 1e-9)
    ang = np.degrees(np.arccos(np.clip(np.einsum('nd,nkd->nk', bore, u), -1, 1)))
    return np.minimum(np.maximum(ang - fov_deg, 0.0) / max(slew_dps, 1e-9), 1800.0)


def assign(score, feasible, ids):
    """Sensor-to-object assignment maximising the summed score, at most one sensor per object.
    Returns the chosen slot of each sensor, -1 for none. ids holds the catalogue index of every slot."""
    n, k = score.shape
    act = np.full(n, -1, np.int64)
    uniq = np.unique(ids[feasible & (ids >= 0)])
    if uniq.size == 0:
        return act
    col = {g: j for j, g in enumerate(uniq)}
    value = np.full((n, uniq.size), -1e18)
    slot = np.full((n, uniq.size), -1, np.int64)
    for a in range(n):
        for s in range(k):
            if feasible[a, s] and ids[a, s] >= 0:
                j = col[ids[a, s]]
                if score[a, s] > value[a, j]:
                    value[a, j], slot[a, j] = score[a, s], s
    rows, cols = linear_sum_assignment(-value)
    for a, j in zip(rows, cols):
        if value[a, j] > -1e17:
            act[a] = slot[a, j]
    return act


class Scheduler:
    """Information gain per unit time with joint assignment, re-planned every step.

    Phase I scores a position measurement with the quality the sensor would get on target. In Phases II and III the
    environment gives the exact gain of one measurement for each candidate (token slot 18, the uncertainty predicted
    eig_horizon seconds ahead), weighted by the detection probability with the boresight on the catalogue estimate
    raised to pd_power, and by the miss memory of the token. Three options cover the Phase III tests:

    team_memory      with a catalogue shared only every catalogue_sync_steps, apply to each sensor's view the
                     measurements its teammates broadcast since the last sharing
    alert_aware      keep each regional degradation alert and discount the candidates inside its cone while it lasts
    bistatic_follow  the receiver of a bistatic radar pair tasks what its transmitter's fan lit, and the transmitter
                     aims the fan where the receiver's best candidate is
    """

    def __init__(self, cfg, phase, team_memory=True, pd_power=1.0, alert_aware=False, bistatic_follow=False):
        self.cfg, self.phase = cfg, phase
        self.n, self.k = int(cfg['num_agents']), int(cfg['rso_top_k'])
        self.dt = cfg.get('dt', 5.0)
        # Phases II and III point at the catalogue estimate and measure angles (a radar also the range)
        self.pointing = phase == 'phase2'
        self.angles = phase == 'phase2'
        self.pd_power = float(pd_power)
        self.miss_token = self.pointing
        self.sync = int(cfg.get('catalogue_sync_steps', 0))
        self.team_memory = bool(team_memory) and self.sync > 0 and self.n > 1
        self.alert_aware = bool(alert_aware) and float(cfg.get('alert_rate_per_h', 0)) > 0
        self.bi_tx, self.bi_rx = int(cfg.get('bistatic_tx', -1)), int(cfg.get('bistatic_rx', -1))
        self.bistatic = bool(bistatic_follow) and self.bi_tx >= 0 and self.bi_rx >= 0
        self.reset()

    def reset(self):
        self.tick = 0
        self.team_seen = [dict() for _ in range(self.n)]   # per sensor: object -> teammate noise, since the sharing
        self.alerts = [None] * self.n                       # per site: (onset, end, cone axis, cos half-angle, fade)

    def act(self, obs, ids, num_actions, activity=None):
        """One action per sensor. ids: catalogue index of every candidate slot. activity: (targets, observed) of
        every sensor at the previous step, the teammate broadcasts the team memory reads."""
        cfg, n, k, dt = self.cfg, self.n, self.k, self.dt
        sigma, age, feasible, quality, rel = decode(obs, cfg, self.phase)
        meas = np.full(n, cfg['ekf_meas_sigma'])
        distance = np.linalg.norm(rel, axis=-1)
        if self.phase == 'phase1':
            quality = quality_on_target(obs, cfg, distance, quality)
        sigma_own = sigma.copy()
        if self.team_memory and activity is not None:
            self._apply_team_memory(activity, ids, sigma, meas)
        bore = obs[:, 6:9] / np.maximum(np.linalg.norm(obs[:, 6:9], axis=-1, keepdims=True), 1e-9)
        # the field of view and slew rate of the preset's optical sensor, for every sensor
        t_acq = acquisition_time(bore, rel, cfg['fov_deg'], cfg['max_slew_rate_deg'])
        score = one_step_gain(sigma, quality, meas[:, None]) / (dt + t_acq)
        if self.angles:
            tok = candidate_tokens(obs, n, k)
            score = np.expm1(tok[:, :, 18]) * cfg['obs_u_norm'] / (dt + t_acq)
            if self.team_memory and activity is not None and any(self.team_seen):
                # the token gain comes from this sensor's own, older view: scale it by what the teammates'
                # measurements since the sharing leave of it
                g1 = one_step_gain(sigma, quality, meas[:, None])
                g0 = one_step_gain(sigma_own, quality, meas[:, None])
                score = score * np.where(g0 > 1e-12, np.clip(g1 / np.maximum(g0, 1e-12), 0.0, 1.0), 1.0)
        self.last_mult = np.ones((n, k))   # per-candidate discount for misses, read by the rollout planner
        if self.pointing:
            tok = candidate_tokens(obs, n, k)
            score = score * tok[:, :, 13] ** self.pd_power
            if self.miss_token:
                recent_miss = tok[:, :, 16]
                keep = np.clip(1.0 - recent_miss, 0.0, 1.0)
                self.last_mult = self.last_mult * keep
                score = np.where(recent_miss >= 0.999, -np.inf, score * keep)
        if self.alert_aware:
            self._apply_alerts(obs, score)
        score = np.where(feasible, score, -np.inf)
        self.last_score = score   # read by the rollout planner

        act = np.full(n, -1, np.int64)
        free = np.ones(n, bool)
        if self.bistatic:
            self._follow_transmitter(obs, feasible, act, free, score)
        if free.any():
            sub = score.copy()
            taken = {int(ids[a, act[a]]) for a in range(n) if not free[a]}
            for a in range(n):
                for s in range(k):
                    if int(ids[a, s]) in taken:
                        sub[a, s] = -np.inf
            act[free] = assign(np.where(np.isfinite(sub), sub, -1e18)[free],
                               (feasible & np.isfinite(sub))[free], ids[free])
        self.tick += 1
        idle = k if num_actions == k + 1 else k - 1
        return np.where(act >= 0, act, idle).astype(np.int32)

    def _apply_team_memory(self, activity, ids, sigma, meas):
        """Forget the broadcasts at each catalogue sharing, otherwise record them and update this sensor's view of
        every object a teammate measured with that teammate's measurement noise."""
        targets, observed = activity
        n, k = self.n, self.k
        if self.tick > 0 and self.tick % self.sync == 0:
            for seen in self.team_seen:
                seen.clear()
        else:
            for b in range(n):
                if observed[b] and targets[b] >= 0:
                    for a in range(n):
                        if a != b:
                            self.team_seen[a][int(targets[b])] = meas[b]
        for a in range(n):
            if self.team_seen[a]:
                for s in range(k):
                    m = self.team_seen[a].get(int(ids[a, s]))
                    if m is not None:
                        sigma[a, s] = sigma[a, s] * m / np.sqrt(sigma[a, s] ** 2 + m * m)

    def _apply_alerts(self, obs, score):
        """Keep each alert a site receives (the 8 values after its candidate tokens) and, while the fade is on,
        multiply the score of every candidate inside the cone by the detection probability left there."""
        cfg, n, k = self.cfg, self.n, self.k
        start = 12 + 7 * (n - 1) + TOKEN * k
        lead_max = int(cfg.get('alert_lead_max_steps', 10))
        dur_max = int(cfg.get('alert_dur_max_steps', 24))
        for a in range(n):
            m = obs[a, start:start + 8]
            if m[0] > 0.5:   # onset in m[1] * lead_max steps, for m[2] * dur_max steps, cone axis, cos, fade
                onset = self.tick + int(round(m[1] * lead_max))
                self.alerts[a] = (onset, onset + int(round(m[2] * dur_max)) - 1, m[3:6].copy(), float(m[6]), float(m[7]))
        rel = candidate_tokens(obs, n, k)[:, :, 0:3]
        for a in range(n):
            alert = self.alerts[a]
            if alert is None:
                continue
            onset, end, axis, cos_half, fade = alert
            if self.tick >= end:   # the action chosen now is measured at the next tick
                self.alerts[a] = None
                continue
            if self.tick < onset - 1:
                continue
            cosang = (rel[a] @ axis) / np.maximum(np.linalg.norm(rel[a], axis=-1), 1e-9)
            inside = (cosang >= cos_half) & np.isfinite(score[a])
            score[a] = np.where(inside, score[a] * (1.0 - fade) ** self.pd_power, score[a])

    def _follow_transmitter(self, obs, feasible, act, free, score):
        """Bistatic pair: the receiver tasks its best candidate inside the fan its transmitter lit, read from the
        transmitter's teammate token, and the transmitter aims the fan where the receiver's best candidate is."""
        cfg, k = self.cfg, self.k
        tx, rx = self.bi_tx, self.bi_rx
        norm = cfg['obs_dist_norm']
        j_tx = tx if tx < rx else tx - 1   # the transmitter's place among the receiver's teammates
        t = obs[rx, 12 + 7 * j_tx:12 + 7 * j_tx + 7]
        start = 12 + 7 * (self.n - 1)
        rel = obs[rx, start:start + k * TOKEN].reshape(k, TOKEN)[:, 0:3] * norm   # km from the receiver
        cf = np.cos(np.radians(float(cfg['bistatic_fan_deg'])))
        v = rel - t[0:3] * norm   # the receiver's candidates seen from the transmitter
        vn = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
        d = t[3:6] / max(np.linalg.norm(t[3:6]), 1e-9)
        inside = (vn @ d >= cf) & feasible[rx] & np.isfinite(score[rx])
        if inside.any():
            j = int(np.argmax(np.where(inside, score[rx], -np.inf)))
            act[rx], free[rx] = j, False
        # the transmitter's candidates as fan centres, each worth the receiver's best candidate inside
        ctx = obs[tx, start:start + k * TOKEN].reshape(k, TOKEN)[:, 0:3]
        cn = ctx / np.maximum(np.linalg.norm(ctx, axis=-1, keepdims=True), 1e-9)
        cover = (cn @ vn.T) >= cf
        ok_rx = feasible[rx] & np.isfinite(score[rx])
        val = np.where(cover & ok_rx[None, :], score[rx][None, :], -np.inf).max(axis=1)
        score[tx] = np.where(feasible[tx], val, -np.inf)

def scheduler_from(cfg_kw, phase, opt):
    """The scheduler with the [classical] options of a config."""
    return Scheduler(cfg_kw, phase, team_memory=opt.get('team_memory', True), pd_power=opt.get('pd_power', 1.0),
                     alert_aware=opt.get('alert_aware', False), bistatic_follow=opt.get('bistatic_follow', False))
