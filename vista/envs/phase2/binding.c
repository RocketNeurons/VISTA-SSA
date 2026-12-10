#include <Python.h>
#include "orbital_eyes.h"

#define Env OrbitalEyes

static PyObject* vec_rso_state(PyObject* self, PyObject* args);
static PyObject* vec_pointing_stats(PyObject* self, PyObject* args);
static PyObject* vec_agent_activity(PyObject* self, PyObject* args);
static PyObject* vec_candidate_ids(PyObject* self, PyObject* args);
static PyObject* vec_catalogue(PyObject* self, PyObject* args);
static PyObject* vec_snapshot_size(PyObject* self, PyObject* args);
static PyObject* vec_snapshot_save(PyObject* self, PyObject* args);
static PyObject* vec_snapshot_load(PyObject* self, PyObject* args);
#define MY_METHODS \
    {"vec_snapshot_size", vec_snapshot_size, METH_VARARGS, "Bytes of one episode snapshot of env 0"}, \
    {"vec_snapshot_save", vec_snapshot_save, METH_VARARGS, "Write the episode state of env i into a contiguous uint8 array (snapshot_size bytes)"}, \
    {"vec_snapshot_load", vec_snapshot_load, METH_VARARGS, "Restore env i from a snapshot (uint8 array) and rebuild its observations; training starts mid-episode"}, \
    {"vec_pointing_stats", vec_pointing_stats, METH_VARARGS, "Write this episode's pointing attempts and misses (num_envs x 2 float32)"}, \
    {"vec_rso_state", vec_rso_state, METH_VARARGS, "Write per-RSO total uncertainty and age (num_envs x num_rso) into provided float32 arrays"}, \
    {"vec_agent_activity", vec_agent_activity, METH_VARARGS, "Write each agent's resolved global RSO target and last-step observation success into int32/uint8 arrays"}, \
    {"vec_catalogue", vec_catalogue, METH_VARARGS, "Planner view of env 0 (never the truth): for RSO ids (int32[m]) write the catalogue estimate pos/vel, covariance P and look-ahead cache (float32[m, 69] = 6 + 36 + 27), and every sensor's pos, vel, boresight, fov, max slew rate, modality (float32[num_agents, 12])"}, \
    {"vec_candidate_ids", vec_candidate_ids, METH_VARARGS, "Write the global RSO index behind every candidate slot (num_envs x num_agents x rso_top_k int32, -1 = padded); classical baselines only"}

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
// Pointing attempts (boresight on the estimate) and misses so far this episode, [num_envs, 2] float32.
static PyObject* vec_pointing_stats(PyObject* self, PyObject* args) {
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    PyObject* o = PyTuple_GetItem(args, 1);
    if (!PyObject_TypeCheck(o, &PyArray_Type) || !PyArray_ISCONTIGUOUS((PyArrayObject*)o)
            || PyArray_TYPE((PyArrayObject*)o) != NPY_FLOAT32) {
        PyErr_SetString(PyExc_TypeError, "out must be a contiguous float32 NumPy array");
        return NULL;
    }
    float* d = (float*)PyArray_DATA((PyArrayObject*)o);
    for (int i = 0; i < vec->num_envs; i++) {
        d[2 * i] = vec->envs[i]->ep_point_attempts;
        d[2 * i + 1] = vec->envs[i]->ep_point_misses;
    }
    Py_RETURN_NONE;
}
// Target and detection flag of every sensor at the last step, [num_envs, num_agents] int32 / uint8.
static PyObject* vec_agent_activity(PyObject* self, PyObject* args) {
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    PyObject* target_obj = PyTuple_GetItem(args, 1);
    PyObject* observed_obj = PyTuple_GetItem(args, 2);
    if (!PyObject_TypeCheck(target_obj, &PyArray_Type) ||
        !PyObject_TypeCheck(observed_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "target and observed outputs must be NumPy arrays");
        return NULL;
    }

    PyArrayObject* target_arr = (PyArrayObject*)target_obj;
    PyArrayObject* observed_arr = (PyArrayObject*)observed_obj;
    if (!PyArray_ISCONTIGUOUS(target_arr) || !PyArray_ISCONTIGUOUS(observed_arr) ||
        PyArray_TYPE(target_arr) != NPY_INT32 ||
        PyArray_TYPE(observed_arr) != NPY_UINT8) {
        PyErr_SetString(PyExc_ValueError,
                        "target must be contiguous int32 and observed contiguous uint8");
        return NULL;
    }

    int* targets = (int*)PyArray_DATA(target_arr);
    uint8_t* observed = (uint8_t*)PyArray_DATA(observed_arr);
    for (int i = 0; i < vec->num_envs; i++) {
        Env* e = vec->envs[i];
        for (int a = 0; a < e->num_agents; a++) {
            size_t idx = (size_t)i * e->num_agents + a;
            targets[idx] = e->satellites[a].last_action;
            observed[idx] = (uint8_t)(e->satellites[a].observed_any != 0);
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
    env->rso_top_k_min    = (int)unpack(kwargs, "rso_top_k_min");
    if (env->rso_top_k_min > env->rso_top_k) {
        PyErr_SetString(PyExc_ValueError, "rso_top_k_min must not exceed rso_top_k");
        return 1;
    }
    env->k_active         = env->rso_top_k;

    env->fov_deg          = unpack(kwargs, "fov_deg");
    env->max_slew_rate_deg = unpack(kwargs, "max_slew_rate_deg");

    // orbits of the space-based sensors (none for ground sites)
    env->num_orbits = (int)unpack(kwargs, "num_orbits");
    if (env->num_orbits > MAX_ORBITS) env->num_orbits = MAX_ORBITS;
    for (int o = 0; o < env->num_orbits; o++) {
        char key[64];
        snprintf(key, sizeof(key), "orbit_%d_a", o);
        env->orbits[o].a = unpack(kwargs, key);
        snprintf(key, sizeof(key), "orbit_%d_e", o);
        env->orbits[o].e = unpack(kwargs, key);
        snprintf(key, sizeof(key), "orbit_%d_inc", o);
        env->orbits[o].inc = unpack(kwargs, key);
        snprintf(key, sizeof(key), "orbit_%d_raan", o);
        env->orbits[o].raan = unpack(kwargs, key);
        snprintf(key, sizeof(key), "orbit_%d_omega", o);
        env->orbits[o].omega = unpack(kwargs, key);
        snprintf(key, sizeof(key), "orbit_%d_num_sats", o);
        env->orbits[o].num_sats = (int)unpack(kwargs, key);
    }

    env->rso_a_min        = unpack(kwargs, "rso_a_min");
    env->rso_a_max        = unpack(kwargs, "rso_a_max");
    env->rso_e_min        = unpack(kwargs, "rso_e_min");
    env->rso_e_max        = unpack(kwargs, "rso_e_max");
    env->rso_inc_min      = unpack(kwargs, "rso_inc_min");
    env->rso_inc_max      = unpack(kwargs, "rso_inc_max");
    env->rso_size_min     = unpack(kwargs, "rso_size_min");
    env->rso_size_max     = unpack(kwargs, "rso_size_max");

    env->growth_a_r       = unpack(kwargs, "growth_a_r");
    env->growth_a_t       = unpack(kwargs, "growth_a_t");
    env->growth_a_n       = unpack(kwargs, "growth_a_n");
    env->growth_b_r       = unpack(kwargs, "growth_b_r");
    env->growth_b_t       = unpack(kwargs, "growth_b_t");
    env->growth_b_n       = unpack(kwargs, "growth_b_n");
    env->u_min_r          = unpack(kwargs, "u_min_r");
    env->u_min_t          = unpack(kwargs, "u_min_t");
    env->u_min_n          = unpack(kwargs, "u_min_n");
    env->vel_u_min        = unpack(kwargs, "vel_u_min");
    env->ekf_sigma_a      = unpack(kwargs, "ekf_sigma_a");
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

    env->max_obs_range    = unpack(kwargs, "max_obs_range");
    env->enable_earth_mask = (int)unpack(kwargs, "enable_earth_mask");
    env->enable_range_mask = (int)unpack(kwargs, "enable_range_mask");
    env->uncertainty_threshold = unpack(kwargs, "uncertainty_threshold");

    env->priority_mode    = (int)unpack(kwargs, "priority_mode");
    env->miss_token_tabu  = unpack(kwargs, "miss_token_tabu");
    env->miss_token_tau   = unpack(kwargs, "miss_token_tau");
    env->miss_token_same  = unpack(kwargs, "miss_token_same");
    env->miss_token_other = unpack(kwargs, "miss_token_other");
    env->angle_sigma_arcsec = unpack(kwargs, "angle_sigma_arcsec");
    env->eig_horizon      = unpack(kwargs, "eig_horizon");

    env->ground_sensor    = (int)unpack(kwargs, "ground_sensor");
    if (env->ground_sensor) {
        for (int i = 0; i < env->num_agents && i < MAX_GROUND_SENSORS; i++) {   // environment.py checks the count
            char key[64];
            snprintf(key, sizeof(key), "sensor_%d_lat_deg", i);  env->sensor_lat_deg[i] = unpack(kwargs, key);
            snprintf(key, sizeof(key), "sensor_%d_lon_deg", i);  env->sensor_lon_deg[i] = unpack(kwargs, key);
            snprintf(key, sizeof(key), "sensor_%d_alt_km", i);   env->sensor_alt_km[i] = unpack(kwargs, key);
            snprintf(key, sizeof(key), "sensor_%d_modality", i); env->sensor_modality[i] = (int)unpack(kwargs, key);
        }
    }
    env->radar_fov_deg    = unpack(kwargs, "radar_fov_deg");
    env->radar_max_slew_rate_deg = unpack(kwargs, "radar_max_slew_rate_deg");
    env->radar_range_sigma_km = unpack(kwargs, "radar_range_sigma_km");
    env->radar_angle_sigma_deg = unpack(kwargs, "radar_angle_sigma_deg");
    env->min_elevation_deg = unpack(kwargs, "min_elevation_deg");
    env->rso_dome_mode    = (int)unpack(kwargs, "rso_dome_mode");
    env->rso_dome_center_lat_deg = unpack(kwargs, "rso_dome_center_lat_deg");
    env->rso_dome_center_lon_deg = unpack(kwargs, "rso_dome_center_lon_deg");
    env->rso_dome_radius_deg = unpack(kwargs, "rso_dome_radius_deg");
    env->rso_size_log     = (int)unpack(kwargs, "rso_size_log");
    env->sun_max_elev_deg = unpack(kwargs, "sun_max_elev_deg");
    env->rso_albedo       = unpack(kwargs, "rso_albedo");
    env->optical_mag_limit = unpack(kwargs, "optical_mag_limit");
    env->optical_mag_width = unpack(kwargs, "optical_mag_width");

    env->catalogue_sync_steps = (int)unpack(kwargs, "catalogue_sync_steps");
    env->alert_rate_per_h = unpack(kwargs, "alert_rate_per_h");
    env->alert_lead_min_steps = (int)unpack(kwargs, "alert_lead_min_steps");
    env->alert_lead_max_steps = (int)unpack(kwargs, "alert_lead_max_steps");
    env->alert_dur_min_steps = (int)unpack(kwargs, "alert_dur_min_steps");
    env->alert_dur_max_steps = (int)unpack(kwargs, "alert_dur_max_steps");
    env->alert_cone_min_deg = unpack(kwargs, "alert_cone_min_deg");
    env->alert_cone_max_deg = unpack(kwargs, "alert_cone_max_deg");
    env->alert_fade_min = unpack(kwargs, "alert_fade_min");
    env->alert_fade_max = unpack(kwargs, "alert_fade_max");
    env->bistatic_tx = (int)unpack(kwargs, "bistatic_tx");
    env->bistatic_rx = (int)unpack(kwargs, "bistatic_rx");
    env->bistatic_fan_deg = unpack(kwargs, "bistatic_fan_deg");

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
    assign_to_dict(dict, "pointing_attempts", log->pointing_attempts);
    assign_to_dict(dict, "pointing_misses", log->pointing_misses);
    assign_to_dict(dict, "max_uncertainty",             log->max_uncertainty);
    assign_to_dict(dict, "fraction_above_threshold",    log->fraction_above_threshold);
    assign_to_dict(dict, "total_observations",          log->total_observations);
    assign_to_dict(dict, "mean_age",                    log->mean_age);
    assign_to_dict(dict, "effective_tracked",            log->effective_tracked);
    assign_to_dict(dict, "n",                           log->n);
    return 0;
}

// args: (handle, out_ids[num_envs, num_agents, rso_top_k] int32)
// Object behind every candidate slot of the current observation (-1 = padded slot).
static PyObject* vec_candidate_ids(PyObject* self, PyObject* args) {
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    PyObject* out_obj = PyTuple_GetItem(args, 1);
    if (!PyObject_TypeCheck(out_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "out_ids must be a NumPy array");
        return NULL;
    }
    PyArrayObject* out_arr = (PyArrayObject*)out_obj;
    if (!PyArray_ISCONTIGUOUS(out_arr) || PyArray_TYPE(out_arr) != NPY_INT32) {
        PyErr_SetString(PyExc_ValueError, "out_ids must be contiguous int32");
        return NULL;
    }
    int* out = (int*)PyArray_DATA(out_arr);
    for (int i = 0; i < vec->num_envs; i++) {
        Env* e = vec->envs[i];
        size_t n = (size_t)e->num_agents * e->rso_top_k;
        for (size_t j = 0; j < n; j++) out[(size_t)i * n + j] = e->top_k_indices[j];
    }
    Py_RETURN_NONE;
}

// Catalogue view of env 0 for the rollout planner: the estimate, the filter covariance and the look-ahead cache of
// the given objects, and every sensor. Never the truth.
static PyObject* vec_catalogue(PyObject* self, PyObject* args) {
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    PyObject* ids_o = PyTuple_GetItem(args, 1);
    PyObject* rso_o = PyTuple_GetItem(args, 2);
    PyObject* sat_o = PyTuple_GetItem(args, 3);
    if (!ids_o || !rso_o || !sat_o) return NULL;
    PyArrayObject *ia = (PyArrayObject*)ids_o, *ra = (PyArrayObject*)rso_o, *sa = (PyArrayObject*)sat_o;
    if (!PyArray_Check(ids_o) || !PyArray_Check(rso_o) || !PyArray_Check(sat_o) ||
        !PyArray_ISCONTIGUOUS(ia) || !PyArray_ISCONTIGUOUS(ra) || !PyArray_ISCONTIGUOUS(sa) ||
        PyArray_TYPE(ia) != NPY_INT32 || PyArray_TYPE(ra) != NPY_FLOAT32 || PyArray_TYPE(sa) != NPY_FLOAT32) {
        PyErr_SetString(PyExc_TypeError, "ids int32, rso and sat float32, all contiguous");
        return NULL;
    }
    Env* e = vec->envs[0];
    npy_intp m = PyArray_SIZE(ia);
    if (PyArray_SIZE(ra) < m * 69 || PyArray_SIZE(sa) < e->num_agents * 12) {
        PyErr_SetString(PyExc_ValueError, "rso must hold m x 69 and sat num_agents x 12 floats");
        return NULL;
    }
    const int* ids = (const int*)PyArray_DATA(ia);
    float* ro = (float*)PyArray_DATA(ra);
    float* so = (float*)PyArray_DATA(sa);
    for (npy_intp j = 0; j < m; j++) {
        float* o = ro + j * 69;
        int g = ids[j];
        if (g < 0 || g >= e->num_rso) { memset(o, 0, 69 * sizeof(float)); continue; }
        const RSO* r = &e->rsos[g];
        const float* vp = r->est_pos;
        const float* vv = r->est_vel;
        for (int c = 0; c < 3; c++) { o[c] = vp[c]; o[3 + c] = vv[c]; }
        memcpy(o + 6, r->P, 36 * sizeof(float));
        memcpy(o + 42, e->rso_hw + (size_t)g * 27, 27 * sizeof(float));
    }
    for (int a = 0; a < e->num_agents; a++) {
        const Satellite* s = &e->satellites[a];
        float* o = so + a * 12;
        for (int c = 0; c < 3; c++) { o[c] = s->pos[c]; o[3 + c] = s->vel[c]; o[6 + c] = s->sensor_dir[c]; }
        o[9] = s->fov; o[10] = s->max_slew_rate;
        o[11] = (e->ground_sensor && e->sensor_modality[a] == 1) ? 1.0f : 0.0f;
    }
    Py_RETURN_NONE;
}

// Episode snapshots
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
