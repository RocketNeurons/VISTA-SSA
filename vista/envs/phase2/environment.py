import glob
import os
import numpy as np
import gymnasium

import pufferlib
from vista.envs.phase2 import binding

# Settings read by the simulator; every one comes from the config's [env] section
PARAMS = (
    'num_agents', 'num_rso', 'max_steps', 'dt', 'rso_top_k', 'fov_deg', 'max_slew_rate_deg',
    'rso_a_min', 'rso_a_max', 'rso_e_min', 'rso_e_max', 'rso_inc_min', 'rso_inc_max', 'rso_size_min', 'rso_size_max',
    'growth_a_r', 'growth_a_t', 'growth_a_n', 'growth_b_r', 'growth_b_t', 'growth_b_n',
    'u_min_r', 'u_min_t', 'u_min_n', 'vel_u_min', 'ekf_sigma_a', 'ekf_sigma_max',
    'u_init_r', 'u_init_t', 'u_init_n', 'u_init_r_max', 'u_init_t_max', 'u_init_n_max',
    'sigma_vel_init', 'sigma_vel_init_max', 'age_init', 'age_init_max',
    'max_obs_range', 'enable_earth_mask', 'enable_range_mask', 'uncertainty_threshold',
    'priority_mode', 'miss_token_tabu', 'miss_token_tau', 'miss_token_same', 'miss_token_other',
    'angle_sigma_arcsec', 'eig_horizon',
    'obs_dist_norm', 'obs_vel_norm', 'obs_age_norm', 'obs_u_norm', 'obs_u_vel_norm',
    'render_rso_scale', 'render_fps',
)
# Settings of the ground sites and of the Phase III tests, with their values when a config leaves them out
OPTIONAL = dict(
    ground_sensor=0, radar_fov_deg=1.0, radar_max_slew_rate_deg=0.5, radar_range_sigma_km=0.02,
    radar_angle_sigma_deg=0.02, min_elevation_deg=0.0, rso_dome_mode=0, rso_dome_center_lat_deg=0.0,
    rso_dome_center_lon_deg=0.0, rso_dome_radius_deg=8.0, rso_size_log=0, sun_max_elev_deg=-12.0, rso_albedo=0.2,
    optical_mag_limit=11.0, optical_mag_width=0.5,
    catalogue_sync_steps=0, rso_top_k_min=0,
    alert_rate_per_h=0.0, alert_lead_min_steps=2, alert_lead_max_steps=10, alert_dur_min_steps=12,
    alert_dur_max_steps=24, alert_cone_min_deg=25.0, alert_cone_max_deg=45.0, alert_fade_min=0.6, alert_fade_max=1.0,
    bistatic_tx=-1, bistatic_rx=-1, bistatic_fan_deg=0.0,
)
# Read by the scheduler only (its measurement noise for the teammates' broadcasts)
SCHEDULER_ONLY = ('ekf_meas_sigma',)
ORBIT_FIELDS = ('a', 'e', 'inc', 'raan', 'omega', 'num_sats')
SITE_FIELDS = ('lat_deg', 'lon_deg', 'alt_km', 'modality')


class OrbitalEyes(pufferlib.PufferEnv):
    """Phases II and III: a network of sensors and a large catalogue. Actions: one of the K candidate slots.

    Phase II sensors fly on the orbits num_orbits, orbit_<o>_<field>; Phase III ground sites (ground_sensor 1) sit at
    sensor_<i>_<field>. start_snapshots: a folder of recorded episode states (*.npy, from `vista eval
    --snapshot-every`); at the first reset every env starts from a random one (training only).
    """

    def __init__(self, num_envs=1, report_interval=256, render_mode=None, start_snapshots='', buf=None, seed=0,
                 **params):
        settings = {**OPTIONAL, **{k: v for k, v in params.items() if k not in SCHEDULER_ONLY}}
        num_agents, k = int(settings['num_agents']), int(settings['rso_top_k'])
        if int(settings['ground_sensor']):
            if num_agents > 16:
                raise ValueError(f'at most 16 ground sites, got {num_agents}')
            layout = {f'sensor_{i}_{f}': float(settings.pop(f'sensor_{i}_{f}'))
                      for i in range(num_agents) for f in SITE_FIELDS}
            layout['num_orbits'] = 0
        else:
            n_orb = int(settings.pop('num_orbits'))
            layout = {'num_orbits': n_orb}
            for o in range(n_orb):
                for f in ORBIT_FIELDS:
                    v = settings.pop(f'orbit_{o}_{f}')
                    layout[f'orbit_{o}_{f}'] = int(v) if f == 'num_sats' else float(v)
            if sum(layout[f'orbit_{o}_num_sats'] for o in range(n_orb)) != num_agents:
                raise ValueError('the orbits must hold num_agents satellites in total')
        unknown = set(settings) - set(PARAMS) - set(OPTIONAL)
        if unknown:
            raise TypeError(f'unknown phase2 settings: {sorted(unknown)}')

        obs_size = 12 + 7 * (num_agents - 1) + 19 * k
        if float(settings['alert_rate_per_h']) > 0.0:
            obs_size += 8   # the alert message block
        self.single_observation_space = gymnasium.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32)
        self.single_action_space = gymnasium.spaces.Discrete(k)
        self.num_agents = num_envs * num_agents
        self.render_mode = render_mode
        self.report_interval = report_interval
        self.tick = 0
        self._agents_per_env = num_agents
        super().__init__(buf)
        self.actions = self.actions.astype(np.int32)

        c_envs = []
        for i in range(num_envs):
            lo, hi = i * num_agents, (i + 1) * num_agents
            c_envs.append(binding.env_init(
                self.observations[lo:hi], self.actions[lo:hi], self.rewards[lo:hi],
                self.terminals[lo:hi], self.truncations[lo:hi], i, **settings, **layout))
        self.c_envs = binding.vectorize(*c_envs)
        self.start_snapshots = start_snapshots

    def reset(self, seed=None):
        self.tick = 0
        if seed is None:
            seed = 0
        binding.vec_reset(self.c_envs, seed)
        if self.start_snapshots:
            self._start_from_snapshots(seed)
        return self.observations, []

    def _start_from_snapshots(self, seed):
        """Spread the envs over the episode: each starts from a random recorded state (file, row), drawn per seed."""
        files = sorted(glob.glob(os.path.join(self.start_snapshots, '*.npy')))
        if not files:
            raise FileNotFoundError(f'no snapshots in {self.start_snapshots}')
        snaps = [np.load(f, mmap_mode='r') for f in files]
        rows = np.cumsum([0] + [len(x) for x in snaps])
        rng = np.random.default_rng([int(seed), 0x5A17])
        for i, j in enumerate(rng.integers(0, rows[-1], self.num_agents // self._agents_per_env)):
            f = int(np.searchsorted(rows, j, side='right') - 1)
            binding.vec_snapshot_load(self.c_envs, i, np.ascontiguousarray(snaps[f][j - rows[f]]))

    def step(self, actions):
        self.actions[:] = actions
        self.tick += 1
        binding.vec_step(self.c_envs)
        info = []
        if self.tick % self.report_interval == 0:
            log_data = binding.vec_log(self.c_envs)
            if log_data:
                info.append(log_data)
        return self.observations, self.rewards, self.terminals, self.truncations, info

    def render(self):
        binding.vec_render(self.c_envs, 0)

    def close(self):
        binding.vec_close(self.c_envs)
