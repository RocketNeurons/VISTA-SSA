#include <Python.h>
#include "orbital_eyes_sandbox.h"

#define Env OrbitalEyesSandbox

static PyObject* vec_rso_state(PyObject* self, PyObject* args);
static PyObject* vec_snapshot_size(PyObject* self, PyObject* args);
static PyObject* vec_snapshot_save(PyObject* self, PyObject* args);
static PyObject* vec_snapshot_load(PyObject* self, PyObject* args);
#define MY_METHODS \
    {"vec_snapshot_size", vec_snapshot_size, METH_VARARGS, "Bytes of one state snapshot of env 0"}, \
    {"vec_snapshot_save", vec_snapshot_save, METH_VARARGS, "Write the state of env i into a contiguous uint8 array (snapshot_size bytes)"}, \
    {"vec_snapshot_load", vec_snapshot_load, METH_VARARGS, "Restore env i from a snapshot (uint8 array) and rebuild its observations"}, \
    {"vec_rso_state", vec_rso_state, METH_VARARGS, "Write per-RSO total uncertainty and age (num_envs x num_rso) into provided float32 arrays"}

#include "../env_binding.h"

// args: (handle, out_uncertainty[num_envs, num_rso], out_age[num_envs, num_rso]), float32.
// u_r + u_t + u_n and the age of every object in every env (all envs share num_rso).
static PyObject* vec_rso_state(PyObject* self, PyObject* args) {
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    PyObject* u_obj = PyTuple_GetItem(args, 1);
    PyObject* age_obj = PyTuple_GetItem(args, 2);
    if (!PyObject_TypeCheck(u_obj, &PyArray_Type) ||
        !PyObject_TypeCheck(age_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "out arrays must be NumPy arrays");
        return NULL;
    }
    PyArrayObject* u_arr = (PyArrayObject*)u_obj;
    PyArrayObject* age_arr = (PyArrayObject*)age_obj;
    if (!PyArray_ISCONTIGUOUS(u_arr) || !PyArray_ISCONTIGUOUS(age_arr)) {
        PyErr_SetString(PyExc_ValueError, "out arrays must be contiguous");
        return NULL;
    }
    float* u_data = (float*)PyArray_DATA(u_arr);
    float* age_data = (float*)PyArray_DATA(age_arr);

    for (int i = 0; i < vec->num_envs; i++) {
        Env* e = vec->envs[i];
        int n = e->num_rso;
        float* u_row = u_data + (size_t)i * n;
        float* age_row = age_data + (size_t)i * n;
        for (int r = 0; r < n; r++) {
            u_row[r] = e->rsos[r].u_sum;
            age_row[r] = e->rsos[r].age;
        }
    }
    Py_RETURN_NONE;
}

static int my_init(Env *env, PyObject *args, PyObject *kwargs) {
    env->num_agents       = unpack(kwargs, "num_agents");
    env->num_rso          = unpack(kwargs, "num_rso");
    env->max_steps        = unpack(kwargs, "max_steps");
    env->dt               = unpack(kwargs, "dt");
    env->rso_top_k        = (int)unpack(kwargs, "rso_top_k");
    env->ground_lat_deg   = unpack(kwargs, "ground_lat_deg");
    env->ground_lon_deg   = unpack(kwargs, "ground_lon_deg");
    env->ground_alt_km    = unpack(kwargs, "ground_alt_km");

    env->fov_deg          = unpack(kwargs, "fov_deg");
    env->max_slew_rate_deg = unpack(kwargs, "max_slew_rate_deg");

    env->rso_a_min        = unpack(kwargs, "rso_a_min");
    env->rso_a_max        = unpack(kwargs, "rso_a_max");
    env->rso_e_min        = unpack(kwargs, "rso_e_min");
    env->rso_e_max        = unpack(kwargs, "rso_e_max");
    env->rso_inc_min      = unpack(kwargs, "rso_inc_min");
    env->rso_inc_max      = unpack(kwargs, "rso_inc_max");
    env->rso_raan_min     = unpack(kwargs, "rso_raan_min");
    env->rso_raan_max     = unpack(kwargs, "rso_raan_max");
    env->rso_omega_min    = unpack(kwargs, "rso_omega_min");
    env->rso_omega_max    = unpack(kwargs, "rso_omega_max");
    env->rso_size_min     = unpack(kwargs, "rso_size_min");
    env->rso_size_max     = unpack(kwargs, "rso_size_max");

    env->growth_a_r       = unpack(kwargs, "growth_a_r");
    env->growth_a_t       = unpack(kwargs, "growth_a_t");
    env->growth_a_n       = unpack(kwargs, "growth_a_n");
    env->growth_b_r       = unpack(kwargs, "growth_b_r");
    env->growth_b_t       = unpack(kwargs, "growth_b_t");
    env->growth_b_n       = unpack(kwargs, "growth_b_n");
    env->alpha_r          = unpack(kwargs, "alpha_r");
    env->alpha_t          = unpack(kwargs, "alpha_t");
    env->alpha_n          = unpack(kwargs, "alpha_n");
    env->u_min_r          = unpack(kwargs, "u_min_r");
    env->u_min_t          = unpack(kwargs, "u_min_t");
    env->u_min_n          = unpack(kwargs, "u_min_n");
    env->vel_u_min        = unpack(kwargs, "vel_u_min");
    env->ekf_sigma_a      = unpack(kwargs, "ekf_sigma_a");
    env->ekf_meas_sigma   = unpack(kwargs, "ekf_meas_sigma");
    env->ekf_sigma_max    = unpack(kwargs, "ekf_sigma_max");

    env->u_init_r         = unpack(kwargs, "u_init_r");
    env->u_init_t         = unpack(kwargs, "u_init_t");
    env->u_init_n         = unpack(kwargs, "u_init_n");
    env->u_init_r_max     = unpack(kwargs, "u_init_r_max");
    env->u_init_t_max     = unpack(kwargs, "u_init_t_max");
    env->u_init_n_max     = unpack(kwargs, "u_init_n_max");
    env->sigma_vel_init   = unpack(kwargs, "sigma_vel_init");
    env->sigma_vel_init_max = unpack(kwargs, "sigma_vel_init_max");
    env->age_init         = unpack(kwargs, "age_init");
    env->age_init_max     = unpack(kwargs, "age_init_max");

    env->quality_dist_weight  = unpack(kwargs, "quality_dist_weight");
    env->quality_angle_weight = unpack(kwargs, "quality_angle_weight");
    env->quality_size_weight  = unpack(kwargs, "quality_size_weight");
    env->max_obs_range    = unpack(kwargs, "max_obs_range");
    env->enable_earth_mask = (int)unpack(kwargs, "enable_earth_mask");
    env->enable_range_mask = (int)unpack(kwargs, "enable_range_mask");
    env->shortlist = (int)unpack(kwargs, "shortlist");

    env->reward_u_ref     = unpack(kwargs, "reward_u_ref");
    env->reward_mean_target = unpack(kwargs, "reward_mean_target");
    env->reward_tail_target = unpack(kwargs, "reward_tail_target");
    env->reward_max_target = unpack(kwargs, "reward_max_target");
    env->reward_fine_max_start = unpack(kwargs, "reward_fine_max_start");
    env->reward_fine_max_target = unpack(kwargs, "reward_fine_max_target");
    env->reward_fine_max_temperature = unpack(kwargs, "reward_fine_max_temperature");
    env->reward_fine_max_weight = unpack(kwargs, "reward_fine_max_weight");
    env->reward_fine_bonus_scale = unpack(kwargs, "reward_fine_bonus_scale");
    env->reward_fine_mean_start = unpack(kwargs, "reward_fine_mean_start");
    env->reward_fine_mean_bonus_scale = unpack(kwargs, "reward_fine_mean_bonus_scale");
    env->reward_clip_min  = unpack(kwargs, "reward_clip_min");
    env->reward_clip_max  = unpack(kwargs, "reward_clip_max");
    env->reward_mean_weight = unpack(kwargs, "reward_mean_weight");
    env->reward_tail_weight = unpack(kwargs, "reward_tail_weight");
    env->reward_max_weight = unpack(kwargs, "reward_max_weight");
    env->reward_threshold_weight = unpack(kwargs, "reward_threshold_weight");
    env->reward_tail_frac = unpack(kwargs, "reward_tail_frac");
    env->reward_delta_scale = unpack(kwargs, "reward_delta_scale");
    env->reward_level_scale = unpack(kwargs, "reward_level_scale");
    env->uncertainty_threshold = unpack(kwargs, "uncertainty_threshold");

    env->obs_dist_norm    = unpack(kwargs, "obs_dist_norm");
    env->obs_vel_norm     = unpack(kwargs, "obs_vel_norm");
    env->obs_age_norm     = unpack(kwargs, "obs_age_norm");
    env->obs_u_norm       = unpack(kwargs, "obs_u_norm");
    env->obs_u_vel_norm   = unpack(kwargs, "obs_u_vel_norm");

    env->render_rso_scale = unpack(kwargs, "render_rso_scale");
    env->render_fps       = (int)unpack(kwargs, "render_fps");

    init(env);
    return 0;
}

static int my_log(PyObject *dict, Log *log) {
    assign_to_dict(dict, "episode_return",             log->episode_return);
    assign_to_dict(dict, "episode_length",             log->episode_length);
    assign_to_dict(dict, "mean_uncertainty",            log->mean_uncertainty);
    assign_to_dict(dict, "time_avg_uncertainty", log->time_avg_uncertainty);
    assign_to_dict(dict, "max_uncertainty",             log->max_uncertainty);
    assign_to_dict(dict, "fraction_above_threshold",    log->fraction_above_threshold);
    assign_to_dict(dict, "total_observations",          log->total_observations);
    assign_to_dict(dict, "mean_age",                    log->mean_age);
    assign_to_dict(dict, "effective_tracked",            log->effective_tracked);
    assign_to_dict(dict, "mean_step_reward",            log->mean_step_reward);
    assign_to_dict(dict, "final_u_ratio",                log->final_u_ratio);
    assign_to_dict(dict, "u_ref",                        log->u_ref);
    assign_to_dict(dict, "catalogue_badness",            log->catalogue_badness);
    assign_to_dict(dict, "tail_badness",                 log->tail_badness);
    assign_to_dict(dict, "initial_mean_uncertainty",     log->initial_mean_uncertainty);
    assign_to_dict(dict, "initial_max_uncertainty",      log->initial_max_uncertainty);
    assign_to_dict(dict, "initial_fraction_above_threshold", log->initial_fraction_above_threshold);
    assign_to_dict(dict, "initial_catalogue_badness",    log->initial_catalogue_badness);
    assign_to_dict(dict, "n",                           log->n);
    return 0;
}

// State snapshots (the rollout planner runs candidate actions on exact copies of the env)
static PyArrayObject* snapshot_buffer(VecEnv* vec, PyObject* args, int* idx) {
    PyObject* i_o = PyTuple_GetItem(args, 1);
    PyObject* b_o = PyTuple_GetItem(args, 2);
    if (!i_o || !b_o) return NULL;
    *idx = (int)PyLong_AsLong(i_o);
    if (*idx < 0 || *idx >= vec->num_envs) { PyErr_SetString(PyExc_IndexError, "env index out of range"); return NULL; }
    PyArrayObject* b = (PyArrayObject*)b_o;
    if (!PyArray_Check(b_o) || !PyArray_ISCONTIGUOUS(b) || PyArray_TYPE(b) != NPY_UINT8
            || (size_t)PyArray_NBYTES(b) != snapshot_size(vec->envs[*idx])) {
        PyErr_SetString(PyExc_ValueError, "snapshot must be a contiguous uint8 array of snapshot_size bytes");
        return NULL;
    }
    return b;
}
static PyObject* vec_snapshot_size(PyObject* self, PyObject* args) {
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    return PyLong_FromSize_t(snapshot_size(vec->envs[0]));
}
static PyObject* vec_snapshot_save(PyObject* self, PyObject* args) {
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int i;
    PyArrayObject* b = snapshot_buffer(vec, args, &i);
    if (!b) return NULL;
    snapshot_save(vec->envs[i], (unsigned char*)PyArray_DATA(b));
    Py_RETURN_NONE;
}
static PyObject* vec_snapshot_load(PyObject* self, PyObject* args) {
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int i;
    PyArrayObject* b = snapshot_buffer(vec, args, &i);
    if (!b) return NULL;
    if (snapshot_load(vec->envs[i], (const unsigned char*)PyArray_DATA(b)) != 0) {
        PyErr_SetString(PyExc_ValueError, "snapshot recorded with another population, layout or episode length");
        return NULL;
    }
    Py_RETURN_NONE;
}
