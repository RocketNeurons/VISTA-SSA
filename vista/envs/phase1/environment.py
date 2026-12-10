import numpy as np
import gymnasium

import pufferlib
from vista.envs.phase1 import binding

# Settings read by the simulator; every one comes from the config's [env] section
PARAMS = (
    'num_agents', 'num_rso', 'max_steps', 'dt', 'rso_top_k',
    'ground_lat_deg', 'ground_lon_deg', 'ground_alt_km', 'fov_deg', 'max_slew_rate_deg',
    'rso_a_min', 'rso_a_max', 'rso_e_min', 'rso_e_max', 'rso_inc_min', 'rso_inc_max',
    'rso_raan_min', 'rso_raan_max', 'rso_omega_min', 'rso_omega_max', 'rso_size_min', 'rso_size_max',
    'growth_a_r', 'growth_a_t', 'growth_a_n', 'growth_b_r', 'growth_b_t', 'growth_b_n',
    'alpha_r', 'alpha_t', 'alpha_n', 'u_min_r', 'u_min_t', 'u_min_n', 'vel_u_min',
    'ekf_sigma_a', 'ekf_meas_sigma', 'ekf_sigma_max',
    'u_init_r', 'u_init_t', 'u_init_n', 'u_init_r_max', 'u_init_t_max', 'u_init_n_max',
    'sigma_vel_init', 'sigma_vel_init_max', 'age_init', 'age_init_max',
    'quality_dist_weight', 'quality_angle_weight', 'quality_size_weight', 'max_obs_range',
    'enable_earth_mask', 'enable_range_mask', 'shortlist',
    'reward_u_ref', 'reward_mean_target', 'reward_tail_target', 'reward_max_target',
    'reward_fine_max_start', 'reward_fine_max_target', 'reward_fine_max_temperature', 'reward_fine_max_weight',
    'reward_fine_bonus_scale', 'reward_fine_mean_start', 'reward_fine_mean_bonus_scale',
    'reward_clip_min', 'reward_clip_max', 'reward_mean_weight', 'reward_tail_weight', 'reward_max_weight',
    'reward_threshold_weight', 'reward_tail_frac', 'reward_delta_scale', 'reward_level_scale',
    'uncertainty_threshold',
    'obs_dist_norm', 'obs_vel_norm', 'obs_age_norm', 'obs_u_norm', 'obs_u_vel_norm',
    'render_rso_scale', 'render_fps',
)


class OrbitalEyesSandbox(pufferlib.PufferEnv):
    """Phase I: one ground sensor and a small catalogue. Actions: one candidate slot or hold (K + 1)."""

    def __init__(self, num_envs=1, report_interval=256, render_mode=None, buf=None, seed=0, **params):
        unknown = set(params) - set(PARAMS)
        if unknown:
            raise TypeError(f'unknown phase1 settings: {sorted(unknown)}')
        num_agents, k = int(params['num_agents']), int(params['rso_top_k'])
        obs_size = 12 + 7 * (num_agents - 1) + 19 * k
        self.single_observation_space = gymnasium.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32)
        self.single_action_space = gymnasium.spaces.Discrete(k + 1)
        self.num_agents = num_envs * num_agents
        self.render_mode = render_mode
        self.report_interval = report_interval
        self.tick = 0
        super().__init__(buf)
        self.actions = self.actions.astype(np.int32)

        c_envs = []
        for i in range(num_envs):
            lo, hi = i * num_agents, (i + 1) * num_agents
            c_envs.append(binding.env_init(
                self.observations[lo:hi], self.actions[lo:hi], self.rewards[lo:hi],
                self.terminals[lo:hi], self.truncations[lo:hi], i, **params))
        self.c_envs = binding.vectorize(*c_envs)

    def reset(self, seed=None):
        self.tick = 0
        binding.vec_reset(self.c_envs, 0 if seed is None else seed)
        return self.observations, []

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
