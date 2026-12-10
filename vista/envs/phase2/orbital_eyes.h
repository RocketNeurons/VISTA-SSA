/*
 * Phase II and III simulator: a network of sensors keeps a catalogue of LEO objects up to date.
 *
 * Phase II: space-based telescopes on circular orbits. Phase III (ground_sensor 1): sites on the rotating Earth,
 * each a telescope (angles only) or a radar (range and angles), with an elevation mask, and the telescopes need a
 * dark site and a sunlit object bright enough to be detected. Every object has a hidden catalogue error drawn from
 * its 6x6 covariance; a sensor slews to the catalogue estimate of the object it selects, and the attempt detects the
 * object only if the true object lies in the field of view. Each measurement is a filter update of the covariance
 * and the error. The candidates of a sensor are the K objects with the largest expected gain per unit time (or a
 * random K). Each sensor is paid the drop of the look-ahead uncertainty its own measurements give.
 *
 * Phase III tests: delayed catalogue sharing (catalogue_sync_steps), regional degradation alerts (an 8-value
 * message block after the candidates) and a bistatic radar pair.
 *
 * Observation of one sensor: [ego (12) | teammates (N-1) x 7 | candidates K x 19 | message (8)], the message block
 * only with alerts.
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include "raylib.h"
#include "raymath.h"

// Constants
#ifndef PI
#define PI 3.14159265358979323846f
#endif

#define EARTH_RADIUS_KM  6371.0f
#define EARTH_MU         398600.4418f  // km^3/s^2
#ifndef DEG2RAD
#define DEG2RAD          (PI / 180.0f)
#endif
#ifndef RAD2DEG
#define RAD2DEG          (180.0f / PI)
#endif

#define MAX_ORBITS 8
#define MAX_GROUND_SENSORS 16
#define EARTH_ROT_RATE   7.2921159e-5f  // rad/s, sidereal
#define SUN_APP_MAG      (-26.74f)      // apparent magnitude of the Sun
#define ECLIPTIC_OBLIQ   (23.4393f * DEG2RAD)

// Observation token sizes
#define SELF_OBS_SIZE     12
#define OTHER_AGENT_SIZE   7
#define RSO_TOKEN_SIZE    19
#define MESSAGE_OBS_SIZE   8  // message block after the candidate tokens (regional alerts)

// Utility
static inline float randf(float lo, float hi) {
    return lo + (hi - lo) * (float)rand() / (float)RAND_MAX;
}

// Compute sin and cos in one call when the platform provides sincosf
// (glibc under _GNU_SOURCE, which Python.h enables). Falls back to two calls.
static inline void sincos_f(float x, float* s, float* c) {
#if defined(_GNU_SOURCE)
    sincosf(x, s, c);
#else
    *s = sinf(x);
    *c = cosf(x);
#endif
}

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float vec3_len(float x, float y, float z) {
    return sqrtf(x * x + y * y + z * z);
}

static inline void vec3_normalize(float* x, float* y, float* z) {
    float len = vec3_len(*x, *y, *z);
    if (len > 1e-12f) {
        *x /= len; *y /= len; *z /= len;
    }
}

static inline void vec3_cross(float ax, float ay, float az,
                               float bx, float by, float bz,
                               float* cx, float* cy, float* cz) {
    *cx = ay * bz - az * by;
    *cy = az * bx - ax * bz;
    *cz = ax * by - ay * bx;
}

// Orbital invariants, computed once per object at reset
static inline void precompute_orbital_cache(
    float a, float e, float inc,
    float* out_n, float* out_sqrt_mu_a, float* out_sqrt_1_e2,
    float* out_cos_inc, float* out_sin_inc)
{
    float n = sqrtf(EARTH_MU / (a * a * a));
    *out_n = n;
    *out_sqrt_mu_a = sqrtf(EARTH_MU * a);
    *out_sqrt_1_e2 = sqrtf(1.0f - e * e);
    *out_cos_inc = cosf(inc);
    *out_sin_inc = sinf(inc);
}

// Kepler's equation by Newton steps: two for e < 0.01, otherwise until converged
static inline float solve_kepler_fast(float M, float e) {
    // Normalize M to [0, 2π)
    M = fmodf(M, 2.0f * PI);
    if (M < 0.0f) M += 2.0f * PI;

    float E = M;
    if (e < 0.01f) {
        // Two Newton-Raphson steps (sufficient for low-e)
        float dE = (E - e * sinf(E) - M) / (1.0f - e * cosf(E));
        E -= dE;
        dE = (E - e * sinf(E) - M) / (1.0f - e * cosf(E));
        E -= dE;
    } else {
        for (int iter = 0; iter < 20; iter++) {
            float dE = (E - e * sinf(E) - M) / (1.0f - e * cosf(E));
            E -= dE;
            if (fabsf(dE) < 1e-8f) break;
        }
    }
    return E;
}

// Keplerian position and velocity at time t from the cached invariants (initial state at reset)
static inline void propagate_cached(
    float a, float e, float raan, float omega, float M0,
    float t,
    float n, float sqrt_mu_a, float sqrt_1_e2,
    float cos_inc, float sin_inc,
    float* px, float* py, float* pz,
    float* vx, float* vy, float* vz)
{
    // Mean anomaly at time t
    float M = M0 + n * t;

    // Eccentric anomaly (fast path for low-e)
    float E = solve_kepler_fast(M, e);

    float cos_E = cosf(E);
    float sin_E = sinf(E);

    // Distance
    float r = a * (1.0f - e * cos_E);

    // Position in orbital plane (direct from E — no true anomaly needed)
    // x_orb = a*(cos_E - e),  y_orb = a*sqrt(1-e²)*sin_E
    float x_orb = a * (cos_E - e);
    float y_orb = a * sqrt_1_e2 * sin_E;

    // Velocity in orbital plane
    float v_factor = sqrt_mu_a / r;
    float vx_orb = -v_factor * sin_E;
    float vy_orb =  v_factor * sqrt_1_e2 * cos_E;

    // Rotation from orbital plane to ECI
    float cos_O = cosf(raan), sin_O = sinf(raan);
    float cos_w = cosf(omega), sin_w = sinf(omega);

    // Rotation matrix columns (perifocal → ECI)
    float Px = cos_O * cos_w - sin_O * sin_w * cos_inc;
    float Py = sin_O * cos_w + cos_O * sin_w * cos_inc;
    float Pz = sin_w * sin_inc;

    float Qx = -cos_O * sin_w - sin_O * cos_w * cos_inc;
    float Qy = -sin_O * sin_w + cos_O * cos_w * cos_inc;
    float Qz = cos_w * sin_inc;

    // ECI position
    *px = Px * x_orb + Qx * y_orb;
    *py = Py * x_orb + Qy * y_orb;
    *pz = Pz * x_orb + Qz * y_orb;

    // ECI velocity
    *vx = Px * vx_orb + Qx * vy_orb;
    *vy = Py * vx_orb + Qy * vy_orb;
    *vz = Pz * vx_orb + Qz * vy_orb;
}

// Same iteration as solve_kepler_fast with sincosf, returning cos and sin of the eccentric anomaly
static inline void solve_kepler_fast_sc(float M, float e,
                                        float* out_cosE, float* out_sinE) {
    M = fmodf(M, 2.0f * PI);
    if (M < 0.0f) M += 2.0f * PI;

    float E = M;
    float s, c;
    if (e < 0.01f) {
        sincos_f(E, &s, &c);
        E -= (E - e * s - M) / (1.0f - e * c);
        sincos_f(E, &s, &c);
        E -= (E - e * s - M) / (1.0f - e * c);
    } else {
        for (int iter = 0; iter < 20; iter++) {
            sincos_f(E, &s, &c);
            float dE = (E - e * s - M) / (1.0f - e * c);
            E -= dE;
            if (fabsf(dE) < 1e-8f) break;
        }
    }
    sincos_f(E, out_sinE, out_cosE);
}

// Perifocal-to-ECI basis of a fixed orbit
static inline void precompute_rotation_columns(
    float raan, float omega, float cos_inc, float sin_inc,
    float* Px, float* Py, float* Pz, float* Qx, float* Qy, float* Qz)
{
    float cos_O, sin_O, cos_w, sin_w;
    sincos_f(raan, &sin_O, &cos_O);
    sincos_f(omega, &sin_w, &cos_w);
    *Px = cos_O * cos_w - sin_O * sin_w * cos_inc;
    *Py = sin_O * cos_w + cos_O * sin_w * cos_inc;
    *Pz = sin_w * sin_inc;
    *Qx = -cos_O * sin_w - sin_O * cos_w * cos_inc;
    *Qy = -sin_O * sin_w + cos_O * cos_w * cos_inc;
    *Qz = cos_w * sin_inc;
}

// Per-step propagation: RAAN and argument of perigee are constant, so the perifocal-to-ECI basis is cached
static inline void propagate_cached_rot(
    float a, float e, float M0, float t,
    float n, float sqrt_mu_a, float sqrt_1_e2,
    float Px, float Py, float Pz, float Qx, float Qy, float Qz,
    float* px, float* py, float* pz,
    float* vx, float* vy, float* vz)
{
    float M = M0 + n * t;
    float cos_E, sin_E;
    solve_kepler_fast_sc(M, e, &cos_E, &sin_E);

    float r = a * (1.0f - e * cos_E);
    float x_orb = a * (cos_E - e);
    float y_orb = a * sqrt_1_e2 * sin_E;

    float v_factor = sqrt_mu_a / r;
    float vx_orb = -v_factor * sin_E;
    float vy_orb =  v_factor * sqrt_1_e2 * cos_E;

    *px = Px * x_orb + Qx * y_orb;
    *py = Py * x_orb + Qy * y_orb;
    *pz = Pz * x_orb + Qz * y_orb;

    *vx = Px * vx_orb + Qx * vy_orb;
    *vy = Py * vx_orb + Qy * vy_orb;
    *vz = Pz * vx_orb + Qz * vy_orb;
}

// Orbit of a group of space-based sensors (Phase II)
typedef struct {
    float a;          // semi-major axis (km)
    float e;          // eccentricity
    float inc;        // inclination (degrees — converted to radians in c_reset)
    float raan;       // RAAN (degrees)
    float omega;      // argument of perigee (degrees)
    int num_sats;     // number of satellites in this orbit
} OrbitConfig;

// Sensor: a satellite (Phase II) or a ground site (Phase III)
typedef struct {
    float pos[3];           // ECI position (km)
    float vel[3];           // ECI velocity (km/s)
    float sensor_dir[3];    // unit boresight
    float fov;              // half-cone angle (radians)
    float max_slew_rate;    // rad/s
    int last_action;        // object selected at the last step
    int last_action_idx;    // slot of the last action
    int observed_any;       // 1 if this sensor detected its object at the last step
    float step_gain;        // look-ahead uncertainty removed by this sensor's measurements this step (its reward)
    int orbit_id;
    // Orbital elements and invariants (satellites only)
    float oe_a, oe_e, oe_inc, oe_raan, oe_omega, oe_M0;
    float oe_n;              // mean motion sqrt(mu/a^3)
    float oe_sqrt_mu_a;      // sqrt(mu*a)
    float oe_sqrt_1_e2;      // sqrt(1 - e^2)
    float oe_cos_inc, oe_sin_inc;
    float oe_Px, oe_Py, oe_Pz, oe_Qx, oe_Qy, oe_Qz;   // perifocal-to-ECI basis
} Satellite;

// Catalogue object. u_r, u_t, u_n and sigma_vel are the RTN sigmas of the covariance P, refreshed every step. The
// hidden error err = truth - estimate is drawn from P at reset and propagated and corrected with the same filter, so P
// stays an honest description of it; sensors point at est_pos.
typedef struct {
    float pos[3];           // true ECI position (km)
    float vel[3];           // true ECI velocity (km/s)
    float u_r, u_t, u_n;    // RTN position sigmas (km)
    float sigma_vel;        // velocity sigma (km/s)
    float u_sum;            // u_r + u_t + u_n
    float age;              // time since the last measurement (s)
    float size;             // diameter (m), enters the brightness
    int num_agents_observing; // sensors that detected it at the last step
    int last_miss_tick;     // tick of the last missed attempt by any sensor (-1 = none)
    int last_miss_agent;    // the sensor of that attempt
    float P[36];            // 6x6 ECI covariance of [r, v], row-major
    float err[6];
    float est_pos[3];
    float est_vel[3];
    // Orbital elements and invariants
    float oe_a, oe_e, oe_inc, oe_raan, oe_omega, oe_M0;
    float oe_n;              // mean motion sqrt(mu/a^3)
    float oe_sqrt_mu_a;      // sqrt(mu*a)
    float oe_sqrt_1_e2;      // sqrt(1 - e^2)
    float oe_cos_inc, oe_sin_inc;
    float oe_Px, oe_Py, oe_Pz, oe_Qx, oe_Qy, oe_Qz;   // perifocal-to-ECI basis
} RSO;

// Episode log (all floats, last field must be n)
typedef struct {
    float episode_return;
    float episode_length;
    float mean_uncertainty;
    float max_uncertainty;
    float fraction_above_threshold;
    float total_observations;
    float mean_age;
    float effective_tracked;
    float time_avg_uncertainty;  // catalogue mean U averaged over the episode
    float pointing_attempts;     // boresight on the target's estimate
    float pointing_misses;       // ... but the true object outside the FOV
    float n;
} Log;

// Rendering client
#define OE_NUM_STARS 512
#define OE_UHIST_LEN 2048
typedef struct {
    Camera3D camera;
    float cam_yaw;
    float cam_pitch;
    float cam_dist;
    // Fixed starfield backdrop (generated once at init)
    Vector3 stars[OE_NUM_STARS];
    unsigned char star_b[OE_NUM_STARS];
    // Mean-uncertainty history ring buffer for the HUD sparkline
    float u_hist[OE_UHIST_LEN];
    int u_hist_head;
    int u_hist_len;
    int last_tick;
} Client;

typedef struct {
    Log log;                    // must be first
    float* observations;
    int* actions;
    float* rewards;
    unsigned char* terminals;

    // Entities
    Satellite* satellites;
    RSO* rsos;

    int* steps_since_observed;  // [agent * num_rso + rso], -1 = never
    int* top_k_indices;         // [agent * rso_top_k + k] = object behind slot k
    int* priority_sort_indices; // identity permutation, the input of top_k_desc
    float* priority_sort_values;// retrieval score of every object for the current sensor
    int* topk_out_indices;      // top_k_desc output, rso_top_k
    float* topk_out_values;
    float* base_priority;       // random retrieval score (priority_mode 3)
    int* reachable_flags;       // per object, for the current sensor: not occluded, in range, above the mask, lit

    // Core
    int num_agents;
    int num_rso;
    int max_steps;
    float dt;
    int rso_top_k;
    int rso_top_k_min;   // > 0: each episode shows k_active candidates, drawn in [rso_top_k_min, rso_top_k]; the
    int k_active;        // other slots stay empty (all-zero tokens)

    // Telescope (a radar has its own beam and slew rate)
    float fov_deg;          // FOV half-angle (degrees)
    float max_slew_rate_deg; // deg/s

    // Orbits of the space-based sensors
    int num_orbits;
    OrbitConfig orbits[MAX_ORBITS];

    // Object population bounds
    float rso_a_min, rso_a_max;
    float rso_e_min, rso_e_max;
    float rso_inc_min, rso_inc_max;
    float rso_size_min, rso_size_max;

    // Uncertainty: growth of the initial catalogue sigmas over their initial age, floors, filter settings
    float growth_a_r, growth_a_t, growth_a_n;   // km/s
    float growth_b_r, growth_b_t, growth_b_n;   // km/s^2
    float u_min_r, u_min_t, u_min_n;            // km
    float vel_u_min;                            // km/s
    float ekf_sigma_a;      // process-noise acceleration std (km/s^2)
    float ekf_sigma_max;    // cap on each RTN position sigma (km, 1e-3 of it on velocity); 0 = none

    // Initial catalogue, each object sampled uniformly in [min, max]
    float u_init_r, u_init_t, u_init_n;
    float u_init_r_max, u_init_t_max, u_init_n_max;
    float sigma_vel_init, sigma_vel_init_max;
    float age_init, age_init_max;

    float max_obs_range;    // km
    int enable_earth_mask;
    int enable_range_mask;
    float uncertainty_threshold;   // custody threshold of the log (km)

    // Retrieval: 6 = the K largest detection probability x expected gain / (dt + time to acquire), 3 = random K
    int priority_mode;
    // Token slot 16, miss memory: 1 for miss_token_tabu s after a missed attempt, then (1 - m0) exp(-elapsed / tau),
    // m0 = miss_token_same for the sensor that missed and miss_token_other for the others
    float miss_token_tabu;
    float miss_token_tau;
    float miss_token_same;
    float miss_token_other;

    // Observation normalisation
    float obs_dist_norm;
    float obs_vel_norm;
    float obs_age_norm;
    float obs_u_norm;
    float obs_u_vel_norm;

    // Derived
    int obs_size;
    int self_obs_offset;
    int agents_obs_offset;
    int rso_obs_offset;

    // State
    int tick;
    double u_mean_accum;    // sum over steps of the catalogue mean U
    float epoch_time;       // seconds since the episode start
    float U_ref;            // mean initial U, the unit of the reward
    unsigned long long err_rng;  // hidden catalogue error draws (separate from rand())
    float ep_point_attempts, ep_point_misses;
    float* rso_geom;        // per object and step: R, T, N axes (9), P_rr times each look-ahead axis (9), sigmas (3)
    float* rso_hw;          // look-ahead cache per object: future R, T, N axes (9), w_x = Phi(tau)' [x; 0] (18)

    // Measurements
    float angle_sigma_arcsec;   // telescope noise per axis (1 sigma, arcsec)
    float eig_horizon;          // expected gain on the uncertainty predicted this many s ahead

    // Ground sites (ground_sensor 1): sensor k at lat/lon/alt, turning with the Earth, telescope (modality 0) or
    // radar (modality 1: range noise radar_range_sigma_km, angles radar_angle_sigma_deg, beam radar_fov_deg).
    // Objects below min_elevation_deg are hidden. A telescope needs the Sun below sun_max_elev_deg at its site and a
    // sunlit object, detected with the probability of a diffuse sphere of albedo rso_albedo, logistic around
    // optical_mag_limit with width optical_mag_width. rso_dome_mode 2: orbit planes through the band of latitude
    // +/- rso_dome_radius_deg around the dome centre and the inertial longitudes the sites sweep in an episode.
    // rso_size_log 1: sizes log-uniform in [rso_size_min, rso_size_max].
    int ground_sensor;
    float sensor_lat_deg[MAX_GROUND_SENSORS], sensor_lon_deg[MAX_GROUND_SENSORS], sensor_alt_km[MAX_GROUND_SENSORS];
    int sensor_modality[MAX_GROUND_SENSORS];
    float radar_fov_deg, radar_max_slew_rate_deg, radar_range_sigma_km, radar_angle_sigma_deg;
    float min_elevation_deg;
    int rso_dome_mode;
    float rso_dome_center_lat_deg, rso_dome_center_lon_deg, rso_dome_radius_deg;
    int rso_size_log;
    float sun_max_elev_deg, rso_albedo, optical_mag_limit, optical_mag_width;
    float sun_dir[3];
    unsigned long long det_rng;  // detection draws, separate from rand() and err_rng

    // Delayed catalogue sharing (catalogue_sync_steps > 0): the sensors share the catalogue every
    // catalogue_sync_steps steps. Each knows its own measurements at once. An object a teammate measured since the
    // last sharing shows a sensor the estimate, covariance and age it had before that measurement, propagated to
    // now, and a teammate's missed attempt since then is unknown to it. The reward uses the full catalogue. At most
    // 32 sensors.
    int catalogue_sync_steps;
    int last_sync_tick;
    unsigned int* cat_seen;     // [num_rso] bit a: sensor a measured the object since the last sharing
    float* cat_P;               // [num_rso * 36] covariance without the measurements since the last sharing
    float* cat_d;               // [num_rso * 6] estimate error of that view minus the full catalogue's
    float* cat_age;             // [num_rso] age of that view (s)
    int* cat_miss;              // [num_rso * 2] last missed attempt (tick, sensor) at the last sharing
    int* cat_own_miss;          // [num_agents * num_rso] tick of the sensor's own last miss (-1 = none)
    RSO* cat_save;              // [num_rso] scratch: full entries while a sensor's view is swapped in
    float* cat_geom_save;       // [num_rso * 21] scratch: their geometry rows
    int* cat_swapped;           // [num_rso] scratch: swapped object indices

    // Regional degradation alerts (alert_rate_per_h > 0, ground sites). At random times a forecast warns one site
    // that a cone of its sky (centre at a random azimuth and elevation 15-60 deg, half-angle alert_cone_*_deg) will
    // fade from alert_lead_* steps ahead for alert_dur_* steps: an attempt on an object inside fails with probability
    // alert_fade_*. The site's observation carries the alert for one step in the message block (flag, steps to onset
    // / lead max, duration / duration max, cone centre as an ECI unit vector, cos half-angle, fade probability).
    // Nothing else shows it. One alert per site at a time.
    float alert_rate_per_h, alert_cone_min_deg, alert_cone_max_deg, alert_fade_min, alert_fade_max;
    int alert_lead_min_steps, alert_lead_max_steps, alert_dur_min_steps, alert_dur_max_steps;
    int message_obs_offset;     // start of the message block in each sensor's observation
    int* alert_onset;           // [num_agents] first tick of the fade (-1 = no alert)
    int* alert_end;             // [num_agents] last tick of the fade
    float* alert_cone;          // [num_agents * 5] cone centre (3), cos half-angle, fade probability
    int* alert_msg_tick;        // [num_agents] tick of the alert message
    float* alert_msg;           // [num_agents * MESSAGE_OBS_SIZE] message content
    unsigned long long alert_rng, fade_rng;   // alerts (never the actions) and fade draws

    // Bistatic radar pair (bistatic_tx >= 0, ground sites): the transmitter lights a fan of bistatic_fan_deg around
    // its boresight and measures nothing; the receiver hears any object inside the fan lit in the previous step
    // (seen from the transmitter site: above its mask, in range, not occluded). An attempt of the transmitter, or of
    // the receiver outside the lit fan, leaves no miss evidence. The transmitter is paid the receiver's gain.
    int bistatic_tx, bistatic_rx;
    float bistatic_fan_deg;
    float tx_dir[3], tx_dir_prev[3];   // the transmitter's boresight this step / in the previous step
    int tx_fan, tx_fan_prev;    // 1 when the transmitter lit a fan this step / in the previous step

    // Rendering
    Client* client;
    float render_rso_scale; // object marker size multiplier
    int render_fps;         // adjustable at runtime with +/-
} OrbitalEyes;

// Covariance filter. State [r, v] in ECI, two-body dynamics, white-noise acceleration process noise
// Q = sigma_a^2 [dt^3/3 I, dt^2/2 I; dt^2/2 I, dt I]. Every step the whole catalogue is predicted with a fixed-dt
// second-order transition; a measured object then gets one Joseph-form update per sensor that detected it, angles
// only for a telescope, range and angles for a radar. Float32 except the radar update.

static inline void mat6_zero(float A[36]) { memset(A, 0, 36 * sizeof(float)); }
static inline void mat6_identity(float A[36]) {
    memset(A, 0, 36 * sizeof(float));
    for (int i = 0; i < 6; i++) A[i * 6 + i] = 1.0f;
}
static inline void mat6_copy(const float A[36], float B[36]) {
    memcpy(B, A, 36 * sizeof(float));
}
// C = A * B  (no aliasing of C with A or B)
static inline void mat6_mul(const float A[36], const float B[36], float C[36]) {
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            float s = 0.0f;
            for (int k = 0; k < 6; k++) s += A[i * 6 + k] * B[k * 6 + j];
            C[i * 6 + j] = s;
        }
    }
}
// C = A * B^T
static inline void mat6_mul_bt(const float A[36], const float B[36], float C[36]) {
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            float s = 0.0f;
            for (int k = 0; k < 6; k++) s += A[i * 6 + k] * B[j * 6 + k];
            C[i * 6 + j] = s;
        }
    }
}
static inline void mat6_symmetrize(float A[36]) {
    for (int i = 0; i < 6; i++) {
        for (int j = i + 1; j < 6; j++) {
            float s = 0.5f * (A[i * 6 + j] + A[j * 6 + i]);
            A[i * 6 + j] = s;
            A[j * 6 + i] = s;
        }
    }
}

// Gravity gradient G = d(a)/dr of two-body gravity: G_ij = -mu/|r|^3 delta_ij + 3 mu r_i r_j / |r|^5
static inline void ekf_gravity_gradient(const float r[3], float G[9]) {
    float x = r[0], y = r[1], z = r[2];
    float rn2 = x * x + y * y + z * z;
    if (rn2 < 1e-18f) {
        memset(G, 0, 9 * sizeof(float));
        return;
    }
    float rn = sqrtf(rn2);
    float rn3 = rn2 * rn;
    float rn5 = rn3 * rn2;
    float k = EARTH_MU / rn3;
    float kk = 3.0f * EARTH_MU / rn5;
    G[0] = -k + kk * x * x;
    G[1] =       kk * x * y;
    G[2] =       kk * x * z;
    G[3] =       kk * y * x;
    G[4] = -k + kk * y * y;
    G[5] =       kk * y * z;
    G[6] =       kk * z * x;
    G[7] =       kk * z * y;
    G[8] = -k + kk * z * z;
}

// RTN position sigmas and the mean velocity sigma of an ECI covariance
static inline void ekf_rtn_sigmas(const float P[36], const float r[3], const float v[3],
                                  float* sig_r, float* sig_t, float* sig_n,
                                  float* sig_v) {
    float rn = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if (rn < 1e-12f) { *sig_r = *sig_t = *sig_n = *sig_v = 0.0f; return; }
    float rhx = r[0] / rn, rhy = r[1] / rn, rhz = r[2] / rn;
    float hx = r[1] * v[2] - r[2] * v[1];
    float hy = r[2] * v[0] - r[0] * v[2];
    float hz = r[0] * v[1] - r[1] * v[0];
    float hn = sqrtf(hx * hx + hy * hy + hz * hz);
    if (hn < 1e-12f) { *sig_r = *sig_t = *sig_n = *sig_v = 0.0f; return; }
    float nhx = hx / hn, nhy = hy / hn, nhz = hz / hn;
    float thx = nhy * rhz - nhz * rhy;
    float thy = nhz * rhx - nhx * rhz;
    float thz = nhx * rhy - nhy * rhx;
    #define QF(ux, uy, uz) ( \
          (ux) * ((ux) * P[0]         + (uy) * P[1]         + (uz) * P[2])         \
        + (uy) * ((ux) * P[1 * 6 + 0] + (uy) * P[1 * 6 + 1] + (uz) * P[1 * 6 + 2]) \
        + (uz) * ((ux) * P[2 * 6 + 0] + (uy) * P[2 * 6 + 1] + (uz) * P[2 * 6 + 2]) \
    )
    float vr2 = QF(rhx, rhy, rhz);
    float vt2 = QF(thx, thy, thz);
    float vn2 = QF(nhx, nhy, nhz);
    #undef QF
    *sig_r = sqrtf(fmaxf(0.0f, vr2));
    *sig_t = sqrtf(fmaxf(0.0f, vt2));
    *sig_n = sqrtf(fmaxf(0.0f, vn2));
    float vv = (P[3 * 6 + 3] + P[4 * 6 + 4] + P[5 * 6 + 5]) / 3.0f;
    *sig_v = sqrtf(fmaxf(0.0f, vv));
}

// P from RTN sigmas: P_rr = T^T diag(u_r^2, u_t^2, u_n^2) T, P_vv = sigma_v^2 I, no cross terms
static inline void ekf_init_P(float P[36], const float r[3], const float v[3],
                              float ur, float ut, float un, float sv) {
    mat6_zero(P);
    float rn = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if (rn < 1e-12f) return;
    float rhx = r[0] / rn, rhy = r[1] / rn, rhz = r[2] / rn;
    float hx = r[1] * v[2] - r[2] * v[1];
    float hy = r[2] * v[0] - r[0] * v[2];
    float hz = r[0] * v[1] - r[1] * v[0];
    float hn = sqrtf(hx * hx + hy * hy + hz * hz);
    if (hn < 1e-12f) return;
    float nhx = hx / hn, nhy = hy / hn, nhz = hz / hn;
    float thx = nhy * rhz - nhz * rhy;
    float thy = nhz * rhx - nhx * rhz;
    float thz = nhx * rhy - nhy * rhx;
    float ur2 = ur * ur, ut2 = ut * ut, un2 = un * un;
    float Rh[3] = {rhx, rhy, rhz};
    float Th[3] = {thx, thy, thz};
    float Nh[3] = {nhx, nhy, nhz};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            P[i * 6 + j] = ur2 * Rh[i] * Rh[j]
                         + ut2 * Th[i] * Th[j]
                         + un2 * Nh[i] * Nh[j];
        }
    }
    float sv2 = sv * sv;
    P[3 * 6 + 3] = sv2;
    P[4 * 6 + 4] = sv2;
    P[5 * 6 + 5] = sv2;
}


static inline void mat3_mul(const float A[9], const float B[9], float C[9]) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            C[i * 3 + j] = A[i * 3 + 0] * B[j]
                         + A[i * 3 + 1] * B[3 + j]
                         + A[i * 3 + 2] * B[6 + j];
        }
    }
}

static inline void mat3_mul_bt(const float A[9], const float B[9], float C[9]) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            C[i * 3 + j] = A[i * 3 + 0] * B[j * 3 + 0]
                         + A[i * 3 + 1] * B[j * 3 + 1]
                         + A[i * 3 + 2] * B[j * 3 + 2];
        }
    }
}

static inline void mat3_add_scaled(float A[9], const float B[9], float scale) {
    for (int i = 0; i < 9; i++) A[i] += scale * B[i];
}

static inline void mat3_add_scaled_transpose(float A[9], const float B[9], float scale) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) A[i * 3 + j] += scale * B[j * 3 + i];
    }
}

static inline void mat3_symmetrize(float A[9]) {
    float s01 = 0.5f * (A[1] + A[3]);
    float s02 = 0.5f * (A[2] + A[6]);
    float s12 = 0.5f * (A[5] + A[7]);
    A[1] = A[3] = s01;
    A[2] = A[6] = s02;
    A[5] = A[7] = s12;
}

// One fixed-dt prediction with the second-order transition Phi ~= [I + 0.5 G dt^2, I dt; G dt, I + 0.5 G dt^2],
// close to the matrix exponential over a 3-hour episode at dt = 5 s and much cheaper
static inline void ekf_predict_fixed_dt_order2(float P[36], const float r[3],
                                               float sigma_a, float dt) {
    float G[9];
    ekf_gravity_gradient(r, G);

    float A[9] = {0};
    float C[9];
    float dt2 = dt * dt;
    for (int i = 0; i < 9; i++) {
        A[i] = 0.5f * G[i] * dt2;
        C[i] = G[i] * dt;
    }
    A[0] += 1.0f; A[4] += 1.0f; A[8] += 1.0f;

    float Prr[9], Prv[9], Pvv[9];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            Prr[i * 3 + j] = P[i * 6 + j];
            Prv[i * 3 + j] = P[i * 6 + (j + 3)];
            Pvv[i * 3 + j] = P[(i + 3) * 6 + (j + 3)];
        }
    }

    float APrr[9], APrv[9], tmp[9], term[9];
    float Prr_new[9], Prv_new[9], Pvv_new[9];

    // Prr' = A Prr A^T + dt(A Prv + (A Prv)^T) + dt^2 Pvv + Qrr.
    mat3_mul(A, Prr, APrr);
    mat3_mul_bt(APrr, A, Prr_new);
    mat3_mul(A, Prv, APrv);
    mat3_add_scaled(Prr_new, APrv, dt);
    mat3_add_scaled_transpose(Prr_new, APrv, dt);
    mat3_add_scaled(Prr_new, Pvv, dt2);

    // Prv' = A Prr C^T + A Prv A^T + dt Prv^T C^T + dt Pvv A^T + Qrv.
    mat3_mul_bt(APrr, C, Prv_new);
    mat3_mul_bt(APrv, A, term);
    mat3_add_scaled(Prv_new, term, 1.0f);
    mat3_mul(C, Prv, tmp);
    mat3_add_scaled_transpose(Prv_new, tmp, dt);
    mat3_mul_bt(Pvv, A, term);
    mat3_add_scaled(Prv_new, term, dt);

    // Pvv' = C Prr C^T + C Prv A^T + A Prv^T C^T + A Pvv A^T + Qvv.
    mat3_mul(C, Prr, tmp);
    mat3_mul_bt(tmp, C, Pvv_new);
    mat3_mul(C, Prv, tmp);
    mat3_mul_bt(tmp, A, term);
    mat3_add_scaled(Pvv_new, term, 1.0f);
    mat3_add_scaled_transpose(Pvv_new, term, 1.0f);
    mat3_mul(A, Pvv, tmp);
    mat3_mul_bt(tmp, A, term);
    mat3_add_scaled(Pvv_new, term, 1.0f);

    float sa2 = sigma_a * sigma_a;
    float q_rr = sa2 * dt2 * dt / 3.0f;
    float q_rv = sa2 * dt2 * 0.5f;
    float q_vv = sa2 * dt;
    for (int i = 0; i < 3; i++) {
        Prr_new[i * 3 + i] += q_rr;
        Prv_new[i * 3 + i] += q_rv;
        Pvv_new[i * 3 + i] += q_vv;
    }
    mat3_symmetrize(Prr_new);
    mat3_symmetrize(Pvv_new);

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            P[i * 6 + j] = Prr_new[i * 3 + j];
            P[i * 6 + (j + 3)] = Prv_new[i * 3 + j];
            P[(j + 3) * 6 + i] = Prv_new[i * 3 + j];
            P[(i + 3) * 6 + (j + 3)] = Pvv_new[i * 3 + j];
        }
    }
}

// RTN sigmas of an object from its covariance, with floors and the optional cap; 1 when P was rebuilt
static inline int ekf_sync_rso_uncertainty(RSO* r, const OrbitalEyes* env) {
    float sig_r, sig_t, sig_n, sig_v;
    ekf_rtn_sigmas(r->P, r->pos, r->vel, &sig_r, &sig_t, &sig_n, &sig_v);

    int rebuild_P = 0;
    if (!isfinite(sig_r)) { sig_r = env->u_min_r; rebuild_P = 1; }
    if (!isfinite(sig_t)) { sig_t = env->u_min_t; rebuild_P = 1; }
    if (!isfinite(sig_n)) { sig_n = env->u_min_n; rebuild_P = 1; }
    if (!isfinite(sig_v)) { sig_v = env->vel_u_min; rebuild_P = 1; }

    if (env->ekf_sigma_max > 0.0f) {
        float smax = env->ekf_sigma_max;
        float svmax = fmaxf(env->vel_u_min, smax * 1e-3f);
        if (sig_r > smax) { sig_r = smax; rebuild_P = 1; }
        if (sig_t > smax) { sig_t = smax; rebuild_P = 1; }
        if (sig_n > smax) { sig_n = smax; rebuild_P = 1; }
        if (sig_v > svmax) { sig_v = svmax; rebuild_P = 1; }
    }

    r->u_r = fmaxf(env->u_min_r, sig_r);
    r->u_t = fmaxf(env->u_min_t, sig_t);
    r->u_n = fmaxf(env->u_min_n, sig_n);
    r->sigma_vel = fmaxf(env->vel_u_min, sig_v);
    r->u_sum = r->u_r + r->u_t + r->u_n;

    // keep the covariance consistent with the capped sigmas
    if (rebuild_P) {
        ekf_init_P(r->P, r->pos, r->vel,
                   r->u_r, r->u_t, r->u_n, r->sigma_vel);
    }
    return rebuild_P;
}

static int calc_obs_size(int num_agents, int rso_top_k) {
    return SELF_OBS_SIZE + OTHER_AGENT_SIZE * (num_agents - 1)
           + RSO_TOKEN_SIZE * rso_top_k;
}

// Allocation, after the configuration is read
void init(OrbitalEyes* env) {
    env->satellites = (Satellite*)calloc(env->num_agents, sizeof(Satellite));
    env->rsos = (RSO*)calloc(env->num_rso, sizeof(RSO));
    env->steps_since_observed = (int*)calloc(
        env->num_agents * env->num_rso, sizeof(int));
    env->top_k_indices = (int*)calloc(
        env->num_agents * env->rso_top_k, sizeof(int));
    env->priority_sort_indices = (int*)calloc(env->num_rso, sizeof(int));
    for (int r = 0; r < env->num_rso; r++) env->priority_sort_indices[r] = r;
    env->priority_sort_values = (float*)calloc(env->num_rso, sizeof(float));
    env->topk_out_indices = (int*)calloc(env->rso_top_k, sizeof(int));
    env->topk_out_values  = (float*)calloc(env->rso_top_k, sizeof(float));
    env->base_priority   = (float*)calloc(env->num_rso, sizeof(float));
    env->reachable_flags = (int*)calloc(env->num_rso, sizeof(int));
    env->rso_geom = (float*)calloc(env->num_rso * 21, sizeof(float));
    env->rso_hw = (float*)calloc(env->num_rso * 27, sizeof(float));

    if (env->catalogue_sync_steps > 0 && env->num_agents > 32) {
        fprintf(stderr, "catalogue_sync_steps needs at most 32 sensors; switched off\n");
        env->catalogue_sync_steps = 0;
    }
    if (env->catalogue_sync_steps > 0) {
        env->cat_seen = (unsigned int*)calloc(env->num_rso, sizeof(unsigned int));
        env->cat_P = (float*)calloc(env->num_rso * 36, sizeof(float));
        env->cat_d = (float*)calloc(env->num_rso * 6, sizeof(float));
        env->cat_age = (float*)calloc(env->num_rso, sizeof(float));
        env->cat_miss = (int*)calloc(env->num_rso * 2, sizeof(int));
        env->cat_own_miss = (int*)calloc(env->num_agents * env->num_rso, sizeof(int));
        env->cat_save = (RSO*)calloc(env->num_rso, sizeof(RSO));
        env->cat_geom_save = (float*)calloc(env->num_rso * 21, sizeof(float));
        env->cat_swapped = (int*)calloc(env->num_rso, sizeof(int));
    }
    env->alert_onset = (int*)malloc(env->num_agents * sizeof(int));
    for (int a = 0; a < env->num_agents; a++) env->alert_onset[a] = -1;
    env->alert_end = (int*)calloc(env->num_agents, sizeof(int));
    env->alert_cone = (float*)calloc(env->num_agents * 5, sizeof(float));
    env->alert_msg_tick = (int*)calloc(env->num_agents, sizeof(int));
    env->alert_msg = (float*)calloc(env->num_agents * MESSAGE_OBS_SIZE, sizeof(float));
    env->tx_fan = env->tx_fan_prev = 0;

    env->message_obs_offset = calc_obs_size(env->num_agents, env->rso_top_k);
    env->obs_size = env->message_obs_offset + (env->alert_rate_per_h > 0.0f ? MESSAGE_OBS_SIZE : 0);

    env->self_obs_offset = 0;
    env->agents_obs_offset = SELF_OBS_SIZE;
    env->rso_obs_offset = SELF_OBS_SIZE + OTHER_AGENT_SIZE * (env->num_agents - 1);

    float fov_rad = env->fov_deg * DEG2RAD;
    float slew_rad = env->max_slew_rate_deg * DEG2RAD;
    for (int i = 0; i < env->num_agents; i++) {
        env->satellites[i].fov = fov_rad;
        env->satellites[i].max_slew_rate = slew_rad;
        if (env->ground_sensor && env->sensor_modality[i] == 1) {
            env->satellites[i].fov = env->radar_fov_deg * DEG2RAD;
            env->satellites[i].max_slew_rate = env->radar_max_slew_rate_deg * DEG2RAD;
        }
    }

    for (int i = 0; i < env->num_agents * env->num_rso; i++) {
        env->steps_since_observed[i] = -1;
    }

    env->client = NULL;
}

// Rotate the boresight towards a target direction by at most max_rate * dt
static void slew_sensor(float* dir, const float* target, float max_rate, float dt) {
    // Compute angle between current direction and target
    float dot = dir[0]*target[0] + dir[1]*target[1] + dir[2]*target[2];
    dot = clampf(dot, -1.0f, 1.0f);
    float angle = acosf(dot);

    if (angle < 1e-6f) return;  // Already pointing at target

    float max_angle = max_rate * dt;
    float t_interp = (angle <= max_angle) ? 1.0f : max_angle / angle;

    // Rotation axis
    float ax, ay, az;
    vec3_cross(dir[0], dir[1], dir[2], target[0], target[1], target[2],
               &ax, &ay, &az);
    float axis_len = vec3_len(ax, ay, az);

    if (axis_len < 1e-12f) {
        // Directions are (anti-)parallel — pick arbitrary perpendicular axis
        if (fabsf(dir[0]) < 0.9f) {
            ax = 0; ay = -dir[2]; az = dir[1];
        } else {
            ax = dir[2]; ay = 0; az = -dir[0];
        }
        axis_len = vec3_len(ax, ay, az);
    }
    ax /= axis_len; ay /= axis_len; az /= axis_len;

    // Rodrigues rotation formula: v' = v*cos(θ) + (k×v)*sin(θ) + k*(k·v)*(1-cos(θ))
    float theta = angle * t_interp;
    float cos_t = cosf(theta), sin_t = sinf(theta);
    float kdotv = ax * dir[0] + ay * dir[1] + az * dir[2];

    float kxv_x, kxv_y, kxv_z;
    vec3_cross(ax, ay, az, dir[0], dir[1], dir[2], &kxv_x, &kxv_y, &kxv_z);

    dir[0] = dir[0] * cos_t + kxv_x * sin_t + ax * kdotv * (1.0f - cos_t);
    dir[1] = dir[1] * cos_t + kxv_y * sin_t + ay * kdotv * (1.0f - cos_t);
    dir[2] = dir[2] * cos_t + kxv_z * sin_t + az * kdotv * (1.0f - cos_t);

    // Re-normalise
    vec3_normalize(&dir[0], &dir[1], &dir[2]);
}

// 1 if the Earth blocks the line of sight. Both endpoints are above the surface, so the segment is blocked when
// its closest approach to the Earth's centre lies inside the segment and below the surface.
static int earth_occluded(const float* obs_pos, const float* tgt_pos) {
    float dx = tgt_pos[0] - obs_pos[0];
    float dy = tgt_pos[1] - obs_pos[1];
    float dz = tgt_pos[2] - obs_pos[2];

    float a = dx*dx + dy*dy + dz*dz;
    if (a < 1e-12f) return 0;  // coincident points

    float b = 2.0f * (obs_pos[0]*dx + obs_pos[1]*dy + obs_pos[2]*dz);

    // Closest-approach parameter along the segment. If it lies outside [0,1]
    // the nearest point is an endpoint, which is above the surface → no block.
    float inv_2a = 0.5f / a;
    float tstar = -b * inv_2a;
    if (tstar <= 0.0f || tstar >= 1.0f) return 0;

    float c = obs_pos[0]*obs_pos[0] + obs_pos[1]*obs_pos[1] + obs_pos[2]*obs_pos[2]
              - EARTH_RADIUS_KM * EARTH_RADIUS_KM;

    // Minimum of the quadratic at t*: f(t*) = c - b^2/(4a). Blocked iff < 0.
    float min_f = c - b * b * inv_2a * 0.5f;
    return min_f < 0.0f;
}

// Ground site i at its position at t = 0, boresight at the zenith
static void set_ground_station(OrbitalEyes* env, Satellite* s, int i) {
    float lat = env->sensor_lat_deg[i] * DEG2RAD, lon = env->sensor_lon_deg[i] * DEG2RAD;
    float rad = EARTH_RADIUS_KM + env->sensor_alt_km[i];
    float up[3] = {cosf(lat) * cosf(lon), cosf(lat) * sinf(lon), sinf(lat)};
    for (int k = 0; k < 3; k++) {
        s->pos[k] = rad * up[k];
        s->vel[k] = 0.0f;
        s->sensor_dir[k] = up[k];
    }
    s->orbit_id = 0;
    s->last_action = 0;
    s->last_action_idx = 0;
    s->observed_any = 0;
}
// 1 when the target is below a ground sensor's minimum elevation (min_elevation_deg > 0).
static inline int below_mask(const OrbitalEyes* env, const float* sp, const float* tp) {
    if (!env->ground_sensor || env->min_elevation_deg <= 0.0f) return 0;
    float d[3] = {tp[0] - sp[0], tp[1] - sp[1], tp[2] - sp[2]};
    float dn = sqrtf(fmaxf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2], 1e-12f));
    float sn = sqrtf(fmaxf(sp[0] * sp[0] + sp[1] * sp[1] + sp[2] * sp[2], 1e-12f));
    return (d[0] * sp[0] + d[1] * sp[1] + d[2] * sp[2]) / (dn * sn) < sinf(env->min_elevation_deg * DEG2RAD);
}
// Ground sites: Earth rotation, Sun, shadow, brightness
// Site positions at the current time: inertial longitude lon + w t, velocity w x r.
static void update_ground_sites(OrbitalEyes* env) {
    float th = EARTH_ROT_RATE * env->epoch_time;
    float w = EARTH_ROT_RATE;
    for (int i = 0; i < env->num_agents; i++) {
        Satellite* s = &env->satellites[i];
        float lat = env->sensor_lat_deg[i] * DEG2RAD, lon = env->sensor_lon_deg[i] * DEG2RAD + th;
        float rad = EARTH_RADIUS_KM + env->sensor_alt_km[i];
        s->pos[0] = rad * cosf(lat) * cosf(lon);
        s->pos[1] = rad * cosf(lat) * sinf(lon);
        s->pos[2] = rad * sinf(lat);
        s->vel[0] = -w * s->pos[1];
        s->vel[1] = w * s->pos[0];
        s->vel[2] = 0.0f;
    }
}
// 1 when the Sun is below sun_max_elev_deg at the site (dark enough for an optical sensor).
static inline int station_dark(const OrbitalEyes* env, const Satellite* s) {
    const float* u = env->sun_dir;
    float rn = sqrtf(fmaxf(s->pos[0] * s->pos[0] + s->pos[1] * s->pos[1] + s->pos[2] * s->pos[2], 1e-12f));
    return (s->pos[0] * u[0] + s->pos[1] * u[1] + s->pos[2] * u[2]) / rn < sinf(env->sun_max_elev_deg * DEG2RAD);
}
// 1 when the point is outside the Earth's cylindrical shadow.
static inline int sunlit(const OrbitalEyes* env, const float* p) {
    const float* u = env->sun_dir;
    float d = p[0] * u[0] + p[1] * u[1] + p[2] * u[2];
    if (d >= 0.0f) return 1;
    return p[0] * p[0] + p[1] * p[1] + p[2] * p[2] - d * d >= EARTH_RADIUS_KM * EARTH_RADIUS_KM;
}
// Detection probability of a sunlit diffuse sphere (diameter size_m metres, albedo rso_albedo) at point p seen from
// the site: magnitude from range and phase angle, logistic around optical_mag_limit.
static inline float photometric_prob(const OrbitalEyes* env, const Satellite* s, const float* p, float size_m) {
    float o[3] = {s->pos[0] - p[0], s->pos[1] - p[1], s->pos[2] - p[2]};
    float R = sqrtf(fmaxf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2], 1e-6f));
    float cphi = clampf((o[0] * env->sun_dir[0] + o[1] * env->sun_dir[1] + o[2] * env->sun_dir[2]) / R, -1.0f, 1.0f);
    float phi = acosf(cphi);
    float F = fmaxf(((PI - phi) * cphi + sinf(phi)) / PI, 1e-9f);
    float a = 0.5e-3f * fmaxf(size_m, 1e-3f);   // radius, km
    float flux = (2.0f / 3.0f) * env->rso_albedo * (a / R) * (a / R) * F;
    float m = SUN_APP_MAG - 2.5f * log10f(fmaxf(flux, 1e-30f));
    float z = clampf((m - env->optical_mag_limit) / fmaxf(env->optical_mag_width, 1e-3f), -30.0f, 30.0f);
    return 1.0f / (1.0f + expf(z));
}
// 1 for a telescope at a ground site, the sensors that need darkness and a sunlit object
static inline int optical_lit(const OrbitalEyes* env, int a) {
    return env->ground_sensor && env->sensor_modality[a] == 0;
}
// Lighting factor of the detection probability: 1 for radar or a satellite; 0 in daylight or shadow.
static inline float optical_factor(const OrbitalEyes* env, const Satellite* sat, const float* p, float size_m) {
    if (!optical_lit(env, (int)(sat - env->satellites))) return 1.0f;
    if (!station_dark(env, sat) || !sunlit(env, p)) return 0.0f;
    return photometric_prob(env, sat, p, size_m);
}
static inline float det_uniform(OrbitalEyes* env) {
    unsigned long long x = env->det_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    env->det_rng = x;
    return ((float)((x * 0x2545F4914F6CDD1DULL) >> 40) + 0.5f) / 16777216.0f;
}
// rso_dome_mode 2: orbit plane through a random point of the band the turning station sweeps (latitude within
// +/- rso_dome_radius_deg of the dome centre, inertial longitude from centre - radius to centre + w T + radius),
// random heading.
static void sample_band_orbit_plane(OrbitalEyes* env, float* inclination, float* raan) {
    float lat0 = env->rso_dome_center_lat_deg * DEG2RAD, lon0 = env->rso_dome_center_lon_deg * DEG2RAD;
    float radius = fmaxf(env->rso_dome_radius_deg, 0.0f) * DEG2RAD;
    float lo = fmaxf(lat0 - radius, -0.5f * PI), hi = fminf(lat0 + radius, 0.5f * PI);
    float lat = asinf(clampf(randf(sinf(lo), sinf(hi)), -1.0f, 1.0f));
    float sweep = EARTH_ROT_RATE * (float)env->max_steps * env->dt;
    float lon = lon0 + randf(-radius, sweep + radius);
    float p[3] = {cosf(lat) * cosf(lon), cosf(lat) * sinf(lon), sinf(lat)};
    float e[3] = {-sinf(lon), cosf(lon), 0.0f};
    float n[3] = {-sinf(lat) * cosf(lon), -sinf(lat) * sinf(lon), cosf(lat)};
    float heading = randf(0.0f, 2.0f * PI);
    float q[3];
    for (int k = 0; k < 3; k++) q[k] = cosf(heading) * n[k] + sinf(heading) * e[k];
    float h[3] = {p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]};
    float hn = sqrtf(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
    *inclination = acosf(clampf(h[2] / hn, -1.0f, 1.0f));
    *raan = atan2f(h[0] / hn, -h[1] / hn);
    if (*raan < 0.0f) *raan += 2.0f * PI;
}

static inline float err_uniform(OrbitalEyes* env) {
    unsigned long long x = env->err_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    env->err_rng = x;
    return ((float)((x * 0x2545F4914F6CDD1DULL) >> 40) + 0.5f) / 16777216.0f;
}
static inline float err_gauss(OrbitalEyes* env) {
    float u1 = err_uniform(env), u2 = err_uniform(env);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318531f * u2);
}
static inline void rso_update_estimate(RSO* r) {
    for (int i = 0; i < 3; i++) {
        r->est_pos[i] = r->pos[i] - r->err[i];
        r->est_vel[i] = r->vel[i] - r->err[i + 3];
    }
}
// err ~ N(0, P) (Cholesky of P).
static void err_sample(OrbitalEyes* env, RSO* r) {
    float L[36] = {0};
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j <= i; j++) {
            float s = r->P[i * 6 + j];
            for (int k = 0; k < j; k++) s -= L[i * 6 + k] * L[j * 6 + k];
            if (i == j) L[i * 6 + i] = sqrtf(fmaxf(s, 1e-14f));
            else L[i * 6 + j] = s / L[j * 6 + j];
        }
    }
    float z[6];
    for (int i = 0; i < 6; i++) z[i] = err_gauss(env);
    for (int i = 0; i < 6; i++) {
        float s = 0.0f;
        for (int k = 0; k <= i; k++) s += L[i * 6 + k] * z[k];
        r->err[i] = s;
    }
    rso_update_estimate(r);
}
// One step of the transition used for P (order 2, gravity gradient at the true position), plus process noise with
// the same Q.
static void err_propagate(OrbitalEyes* env, RSO* r) {
    float G[9];
    ekf_gravity_gradient(r->pos, G);
    float dt = env->dt, dt2 = dt * dt, sa = env->ekf_sigma_a;
    float l11 = sqrtf(dt2 * dt / 3.0f), l21 = 0.5f * dt2 / l11, l22 = sqrtf(fmaxf(dt - l21 * l21, 0.0f));
    float er[3] = {r->err[0], r->err[1], r->err[2]}, ev[3] = {r->err[3], r->err[4], r->err[5]};
    for (int i = 0; i < 3; i++) {
        float Ger = G[i * 3 + 0] * er[0] + G[i * 3 + 1] * er[1] + G[i * 3 + 2] * er[2];
        float Gev = G[i * 3 + 0] * ev[0] + G[i * 3 + 1] * ev[1] + G[i * 3 + 2] * ev[2];
        float z1 = sa > 0.0f ? err_gauss(env) : 0.0f, z2 = sa > 0.0f ? err_gauss(env) : 0.0f;
        r->err[i]     = er[i] + 0.5f * dt2 * Ger + dt * ev[i] + sa * l11 * z1;
        r->err[i + 3] = ev[i] + dt * Ger + 0.5f * dt2 * Gev + sa * (l21 * z1 + l22 * z2);
    }
    rso_update_estimate(r);
}
// Probability that the true object is inside the FoV with the boresight on the estimate: position covariance
// projected on the image plane (radians), circular FoV replaced by the equal-area square on the principal axes
// (exact for a circular error, close otherwise).
static inline float detection_prob(const OrbitalEyes* env, const Satellite* sat, const RSO* r) {
    float u[3] = {r->est_pos[0] - sat->pos[0], r->est_pos[1] - sat->pos[1], r->est_pos[2] - sat->pos[2]};
    float d2 = fmaxf(u[0] * u[0] + u[1] * u[1] + u[2] * u[2], 1e-6f), d = sqrtf(d2);
    u[0] /= d; u[1] /= d; u[2] /= d;
    float h[3] = {fabsf(u[0]) < 0.9f ? 1.0f : 0.0f, fabsf(u[0]) < 0.9f ? 0.0f : 1.0f, 0.0f};
    float a[3] = {u[1] * h[2] - u[2] * h[1], u[2] * h[0] - u[0] * h[2], u[0] * h[1] - u[1] * h[0]};
    float an = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    a[0] /= an; a[1] /= an; a[2] /= an;
    float b[3] = {u[1] * a[2] - u[2] * a[1], u[2] * a[0] - u[0] * a[2], u[0] * a[1] - u[1] * a[0]};
    float Pa[3], Pb[3];
    for (int i = 0; i < 3; i++) {
        Pa[i] = r->P[i * 6 + 0] * a[0] + r->P[i * 6 + 1] * a[1] + r->P[i * 6 + 2] * a[2];
        Pb[i] = r->P[i * 6 + 0] * b[0] + r->P[i * 6 + 1] * b[1] + r->P[i * 6 + 2] * b[2];
    }
    float saa = (a[0] * Pa[0] + a[1] * Pa[1] + a[2] * Pa[2]) / d2;
    float sbb = (b[0] * Pb[0] + b[1] * Pb[1] + b[2] * Pb[2]) / d2;
    float sab = (a[0] * Pb[0] + a[1] * Pb[1] + a[2] * Pb[2]) / d2;
    float tr = 0.5f * (saa + sbb), disc = sqrtf(fmaxf(tr * tr - (saa * sbb - sab * sab), 0.0f));
    float l1 = fmaxf(tr + disc, 1e-16f), l2 = fmaxf(tr - disc, 1e-16f);
    float hw = sat->fov * 0.88622693f;
    return erff(hw / sqrtf(2.0f * l1)) * erff(hw / sqrtf(2.0f * l2));
}
// With the lighting factor of a ground telescope, on the catalogue estimate.
static inline float detection_prob_total(const OrbitalEyes* env, const Satellite* sat, const RSO* r) {
    float pd = detection_prob(env, sat, r);
    return env->ground_sensor ? pd * optical_factor(env, sat, r->est_pos, r->size) : pd;
}

// Telescope measurements, angles only.
// An optical sensor measures the direction to the object, not its range: the position components across the line
// of sight are measured with noise angle_sigma * range and the component along it is not measured. Line of sight from
// the sensor to the catalogue estimate (the filter's linearisation point).
static inline void los_basis(const float u[3], float a[3], float b[3]) {
    float h0 = fabsf(u[0]) < 0.9f ? 1.0f : 0.0f, h1 = 1.0f - h0;
    a[0] = u[1] * 0.0f - u[2] * h1; a[1] = u[2] * h0 - u[0] * 0.0f; a[2] = u[0] * h1 - u[1] * h0;
    float an = sqrtf(fmaxf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2], 1e-20f));
    a[0] /= an; a[1] /= an; a[2] /= an;
    b[0] = u[1] * a[2] - u[2] * a[1]; b[1] = u[2] * a[0] - u[0] * a[2]; b[2] = u[0] * a[1] - u[1] * a[0];
}
static inline float los_frame(const OrbitalEyes* env, const Satellite* sat, const RSO* r, float a[3], float b[3]) {
    const float* vp = r->est_pos;
    float u[3] = {vp[0] - sat->pos[0], vp[1] - sat->pos[1], vp[2] - sat->pos[2]};
    float rho = sqrtf(fmaxf(u[0] * u[0] + u[1] * u[1] + u[2] * u[2], 1e-6f));
    u[0] /= rho; u[1] /= rho; u[2] /= rho;
    los_basis(u, a, b);
    return rho;
}
// Filter update (Joseph form) for one angles-only observation by `sat`; the hidden error gets the same correction
// (gain from the prior P).
static void ekf_update_angles(OrbitalEyes* env, RSO* r, const Satellite* sat) {
    float a[3], b[3];
    float rho = los_frame(env, sat, r, a, b);
    float sm = env->angle_sigma_arcsec * 4.8481368e-6f * rho, sm2 = sm * sm;
    float* P = r->P;
    float Pa[6], Pb[6];
    for (int i = 0; i < 6; i++) {
        Pa[i] = P[i * 6 + 0] * a[0] + P[i * 6 + 1] * a[1] + P[i * 6 + 2] * a[2];
        Pb[i] = P[i * 6 + 0] * b[0] + P[i * 6 + 1] * b[1] + P[i * 6 + 2] * b[2];
    }
    float s11 = a[0] * Pa[0] + a[1] * Pa[1] + a[2] * Pa[2] + sm2;
    float s12 = a[0] * Pb[0] + a[1] * Pb[1] + a[2] * Pb[2];
    float s22 = b[0] * Pb[0] + b[1] * Pb[1] + b[2] * Pb[2] + sm2;
    float det = s11 * s22 - s12 * s12;
    if (!(det > 1e-30f)) return;
    float i11 = s22 / det, i12 = -s12 / det, i22 = s11 / det;
    float K[12];
    for (int i = 0; i < 6; i++) {
        K[i * 2 + 0] = Pa[i] * i11 + Pb[i] * i12;
        K[i * 2 + 1] = Pa[i] * i12 + Pb[i] * i22;
    }
    float y0 = a[0] * r->err[0] + a[1] * r->err[1] + a[2] * r->err[2] + sm * err_gauss(env);
    float y1 = b[0] * r->err[0] + b[1] * r->err[1] + b[2] * r->err[2] + sm * err_gauss(env);
    for (int i = 0; i < 6; i++) r->err[i] -= K[i * 2 + 0] * y0 + K[i * 2 + 1] * y1;
    rso_update_estimate(r);
    float M[36];
    mat6_identity(M);
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 3; j++) M[i * 6 + j] -= K[i * 2 + 0] * a[j] + K[i * 2 + 1] * b[j];
    float MP[36], newP[36];
    mat6_mul(M, P, MP);
    mat6_mul_bt(MP, M, newP);
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++)
            newP[i * 6 + j] += sm2 * (K[i * 2 + 0] * K[j * 2 + 0] + K[i * 2 + 1] * K[j * 2 + 1]);
    mat6_copy(newP, P);
}
// Radar measurements (ground sites of modality 1).
// A radar measures the range (noise radar_range_sigma_km) and the direction (radar_angle_sigma_deg per axis, i.e.
// radar_angle_sigma * range across the line of sight): rows u (along), a, b (across) of the position, line of sight
// to the catalogue estimate. Computed in double: S mixes km-sized covariances with a 20 m range noise.
static inline int inv3d(const double S[9], double Si[9]) {
    double det = S[0] * (S[4] * S[8] - S[5] * S[7]) - S[1] * (S[3] * S[8] - S[5] * S[6]) + S[2] * (S[3] * S[7] - S[4] * S[6]);
    if (!(fabs(det) > 1e-300)) return 0;
    double id = 1.0 / det;
    Si[0] = (S[4] * S[8] - S[5] * S[7]) * id; Si[1] = (S[2] * S[7] - S[1] * S[8]) * id; Si[2] = (S[1] * S[5] - S[2] * S[4]) * id;
    Si[3] = (S[5] * S[6] - S[3] * S[8]) * id; Si[4] = (S[0] * S[8] - S[2] * S[6]) * id; Si[5] = (S[2] * S[3] - S[0] * S[5]) * id;
    Si[6] = (S[3] * S[7] - S[4] * S[6]) * id; Si[7] = (S[1] * S[6] - S[0] * S[7]) * id; Si[8] = (S[0] * S[4] - S[1] * S[3]) * id;
    return 1;
}
static inline float radar_frame(const OrbitalEyes* env, const Satellite* sat, const RSO* r, float u[3], float a[3], float b[3],
                                double sg[3]) {
    const float* vp = r->est_pos;
    u[0] = vp[0] - sat->pos[0]; u[1] = vp[1] - sat->pos[1]; u[2] = vp[2] - sat->pos[2];
    float rho = sqrtf(fmaxf(u[0] * u[0] + u[1] * u[1] + u[2] * u[2], 1e-6f));
    u[0] /= rho; u[1] /= rho; u[2] /= rho;
    los_basis(u, a, b);
    sg[0] = env->radar_range_sigma_km;
    sg[1] = sg[2] = (double)env->radar_angle_sigma_deg * DEG2RAD * rho;
    return rho;
}
// Innovation covariance S = H P_rr H' + R for the rows H (3 x 3) and P (6 x 6, position block used).
static inline void radar_S(const float* P, const float* H[3], const double sg[3], double S[9]) {
    for (int k = 0; k < 3; k++)
        for (int l = 0; l < 3; l++) {
            double v = 0.0;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) v += (double)H[k][i] * P[i * 6 + j] * H[l][j];
            S[k * 3 + l] = v + (k == l ? sg[k] * sg[k] : 0.0);
        }
}
static void ekf_update_radar(OrbitalEyes* env, RSO* r, const Satellite* sat) {
    float u[3], a[3], b[3];
    double sg[3];
    radar_frame(env, sat, r, u, a, b, sg);
    const float* H[3] = {u, a, b};
    float* P = r->P;
    double S[9], Si[9];
    radar_S(P, H, sg, S);
    if (!inv3d(S, Si)) return;
    double PH[6][3], K[6][3];
    for (int i = 0; i < 6; i++)
        for (int k = 0; k < 3; k++)
            PH[i][k] = (double)P[i * 6 + 0] * H[k][0] + (double)P[i * 6 + 1] * H[k][1] + (double)P[i * 6 + 2] * H[k][2];
    for (int i = 0; i < 6; i++)
        for (int k = 0; k < 3; k++) K[i][k] = PH[i][0] * Si[0 * 3 + k] + PH[i][1] * Si[1 * 3 + k] + PH[i][2] * Si[2 * 3 + k];
    double y[3];
    for (int k = 0; k < 3; k++)
        y[k] = H[k][0] * r->err[0] + H[k][1] * r->err[1] + H[k][2] * r->err[2] + sg[k] * err_gauss(env);
    for (int i = 0; i < 6; i++) r->err[i] -= (float)(K[i][0] * y[0] + K[i][1] * y[1] + K[i][2] * y[2]);
    rso_update_estimate(r);
    double M[36], MP[36];
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            double v = i == j ? 1.0 : 0.0;
            if (j < 3) v -= K[i][0] * H[0][j] + K[i][1] * H[1][j] + K[i][2] * H[2][j];
            M[i * 6 + j] = v;
        }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            double v = 0.0;
            for (int k = 0; k < 6; k++) v += M[i * 6 + k] * P[k * 6 + j];
            MP[i * 6 + j] = v;
        }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            double v = 0.0;
            for (int k = 0; k < 6; k++) v += MP[i * 6 + k] * M[j * 6 + k];
            for (int k = 0; k < 3; k++) v += sg[k] * sg[k] * K[i][k] * K[j][k];
            P[i * 6 + j] = (float)v;
        }
    mat6_symmetrize(P);
}

// Look-ahead geometry of an object for the expected gain: the uncertainty predicted tau = eig_horizon s ahead without
// further measurements, sigma_x(t+tau)^2 = w_x' P w_x + q, w_x = Phi(tau)' [x; 0] with x the R, T, N axes at t+tau.
// Phi is chained over <=150 s sub-steps of the order-2 transition with the gravity gradient along the orbit; q is the
// process noise over tau. eig_angles and eig_radar use (P w_x)[0:3] and sigma_x.
// The future axes and w depend only on the orbit and the time, so they are cached and refreshed every 30 s
// (refresh = 1); P changes every step and is applied fresh.
static void rso_geometry_horizon(OrbitalEyes* env, const RSO* r, float* g, float* hw, int refresh) {
  if (refresh) {
    float tau = env->eig_horizon;
    int ns = (int)ceilf(tau / 150.0f);
    if (ns < 1) ns = 1;
    float h = tau / (float)ns;
    float fp[3], fv[3];
    propagate_cached(r->oe_a, r->oe_e, r->oe_raan, r->oe_omega, r->oe_M0, env->epoch_time + tau,
                     r->oe_n, r->oe_sqrt_mu_a, r->oe_sqrt_1_e2, r->oe_cos_inc, r->oe_sin_inc,
                     &fp[0], &fp[1], &fp[2], &fv[0], &fv[1], &fv[2]);
    float pn = sqrtf(fmaxf(fp[0] * fp[0] + fp[1] * fp[1] + fp[2] * fp[2], 1e-12f));
    float R[3] = {fp[0] / pn, fp[1] / pn, fp[2] / pn};
    float N[3] = {fp[1] * fv[2] - fp[2] * fv[1], fp[2] * fv[0] - fp[0] * fv[2], fp[0] * fv[1] - fp[1] * fv[0]};
    float nn = sqrtf(fmaxf(N[0] * N[0] + N[1] * N[1] + N[2] * N[2], 1e-20f));
    N[0] /= nn; N[1] /= nn; N[2] /= nn;
    float T[3] = {N[1] * R[2] - N[2] * R[1], N[2] * R[0] - N[0] * R[2], N[0] * R[1] - N[1] * R[0]};
    float w[3][6];
    const float* ax[3] = {R, T, N};
    for (int x = 0; x < 3; x++)
        for (int j = 0; j < 6; j++) w[x][j] = j < 3 ? ax[x][j] : 0.0f;
    for (int k = ns - 1; k >= 0; k--) {
        float pm[3], vm[3], G[9];
        propagate_cached(r->oe_a, r->oe_e, r->oe_raan, r->oe_omega, r->oe_M0, env->epoch_time + ((float)k + 0.5f) * h,
                         r->oe_n, r->oe_sqrt_mu_a, r->oe_sqrt_1_e2, r->oe_cos_inc, r->oe_sin_inc,
                         &pm[0], &pm[1], &pm[2], &vm[0], &vm[1], &vm[2]);
        ekf_gravity_gradient(pm, G);
        // Phi_k' w with Phi_k = [A, hI; C, A], A = I + h^2 G / 2, C = h G (G symmetric)
        for (int x = 0; x < 3; x++) {
            float wr[3] = {w[x][0], w[x][1], w[x][2]}, wv[3] = {w[x][3], w[x][4], w[x][5]};
            for (int i = 0; i < 3; i++) {
                float Gwr = G[i * 3 + 0] * wr[0] + G[i * 3 + 1] * wr[1] + G[i * 3 + 2] * wr[2];
                float Gwv = G[i * 3 + 0] * wv[0] + G[i * 3 + 1] * wv[1] + G[i * 3 + 2] * wv[2];
                w[x][i] = wr[i] + 0.5f * h * h * Gwr + h * Gwv;
                w[x][i + 3] = h * wr[i] + wv[i] + 0.5f * h * h * Gwv;
            }
        }
    }
    for (int x = 0; x < 3; x++) {
        for (int j = 0; j < 3; j++) hw[x * 3 + j] = ax[x][j];
        for (int j = 0; j < 6; j++) hw[9 + x * 6 + j] = w[x][j];
    }
  }
    float tau_q = env->eig_horizon;
    float q = env->ekf_sigma_a * env->ekf_sigma_a * tau_q * tau_q * tau_q / 3.0f;
    for (int x = 0; x < 3; x++) {
        const float* wx = hw + 9 + x * 6;
        float Pw[6];
        for (int i = 0; i < 6; i++) {
            float s = 0.0f;
            for (int j = 0; j < 6; j++) s += r->P[i * 6 + j] * wx[j];
            Pw[i] = s;
        }
        float var = q;
        for (int i = 0; i < 6; i++) var += wx[i] * Pw[i];
        for (int j = 0; j < 3; j++) { g[x * 3 + j] = hw[x * 3 + j]; g[9 + x * 3 + j] = Pw[j]; }
        g[18 + x] = sqrtf(fmaxf(var, 0.0f));
    }
}
// The look-ahead geometry of object i, shared by all sensors' gain evaluations
static void rso_geometry_one(OrbitalEyes* env, int i, int refresh) {
    rso_geometry_horizon(env, &env->rsos[i], env->rso_geom + i * 21, env->rso_hw + i * 27, refresh);
}
static void rso_geometry(OrbitalEyes* env) {
    int every = (int)lroundf(30.0f / fmaxf(env->dt, 1e-3f));
    int refresh = every < 1 || (env->tick % every) == 0;
    for (int i = 0; i < env->num_rso; i++) rso_geometry_one(env, i, refresh);
}

// Catalogue views of the delayed sharing (catalogue_sync_steps > 0)
// Sensor a sees its own view of RSO r when a teammate measured r since the last sync and a did not.
static inline int cat_stale(const OrbitalEyes* env, int a, int r) {
    if (env->catalogue_sync_steps <= 0) return 0;
    unsigned int s = env->cat_seen[r];
    return s != 0 && !(s & (1u << a));
}
static void cat_sync(OrbitalEyes* env) {
    memset(env->cat_seen, 0, env->num_rso * sizeof(unsigned int));
    for (int r = 0; r < env->num_rso; r++) {
        env->cat_miss[2 * r] = env->rsos[r].last_miss_tick;
        env->cat_miss[2 * r + 1] = env->rsos[r].last_miss_agent;
    }
    env->last_sync_tick = env->tick;
}
static void cat_reset(OrbitalEyes* env) {
    for (int i = 0; i < env->num_agents * env->num_rso; i++) env->cat_own_miss[i] = -1;
    cat_sync(env);
}
// Last missed attempt on RSO r as known to sensor a: its own at once, the teammates' as of the last sync.
static inline void cat_miss_view(const OrbitalEyes* env, int a, int r, int* tick, int* agent) {
    const RSO* x = &env->rsos[r];
    *tick = x->last_miss_tick;
    *agent = x->last_miss_agent;
    if (env->catalogue_sync_steps <= 0 || *agent == a || *tick <= env->last_sync_tick) return;
    *tick = env->cat_miss[2 * r];
    *agent = env->cat_miss[2 * r + 1];
    int own = env->cat_own_miss[a * env->num_rso + r];
    if (own > *tick) { *tick = own; *agent = a; }
}
// Estimate position of RSO r as known to sensor a (the view's error is the full catalogue's plus cat_d).
static inline void cat_view_pos(const OrbitalEyes* env, int a, int r, float out[3]) {
    const float* p = env->rsos[r].est_pos;
    for (int i = 0; i < 3; i++) out[i] = p[i];
    if (cat_stale(env, a, r))
        for (int i = 0; i < 3; i++) out[i] -= env->cat_d[6 * r + i];
}
// The view of RSO r starts from the full entry before this step's measurements (P already predicted this step).
static void cat_view_start(OrbitalEyes* env, int r) {
    memcpy(env->cat_P + 36 * r, env->rsos[r].P, 36 * sizeof(float));
    for (int i = 0; i < 6; i++) env->cat_d[6 * r + i] = 0.0f;
    env->cat_age[r] = env->rsos[r].age + env->dt;
}
static void ekf_repair_pd(float P[36]);
// One step of an existing view: the same covariance prediction as the full catalogue, age + dt.
static void cat_view_predict(OrbitalEyes* env, int r) {
    float* P = env->cat_P + 36 * r;
    ekf_predict_fixed_dt_order2(P, env->rsos[r].pos, env->ekf_sigma_a, env->dt);
    if (env->ground_sensor) ekf_repair_pd(P);
    env->cat_age[r] += env->dt;
}
// Deterministic part of err_propagate applied to x (the process noise moves the truth for every view alike).
static void err_transition(const OrbitalEyes* env, const RSO* r, float* x) {
    float G[9];
    ekf_gravity_gradient(r->pos, G);
    float dt = env->dt, dt2 = dt * dt;
    float er[3] = {x[0], x[1], x[2]}, ev[3] = {x[3], x[4], x[5]};
    for (int i = 0; i < 3; i++) {
        float Ger = G[i * 3 + 0] * er[0] + G[i * 3 + 1] * er[1] + G[i * 3 + 2] * er[2];
        float Gev = G[i * 3 + 0] * ev[0] + G[i * 3 + 1] * ev[1] + G[i * 3 + 2] * ev[2];
        x[i]     = er[i] + 0.5f * dt2 * Ger + dt * ev[i];
        x[i + 3] = ev[i] + dt * Ger + 0.5f * dt2 * Gev;
    }
}
// Puts sensor a's view of every stale RSO into env->rsos and its geometry row; cat_swap_out restores the full entries.
static int cat_swap_in(OrbitalEyes* env, int a) {
    int n = 0;
    for (int r = 0; r < env->num_rso; r++) {
        if (!cat_stale(env, a, r)) continue;
        RSO* x = &env->rsos[r];
        env->cat_save[n] = *x;
        memcpy(env->cat_geom_save + 21 * n, env->rso_geom + 21 * r, 21 * sizeof(float));
        env->cat_swapped[n++] = r;
        memcpy(x->P, env->cat_P + 36 * r, 36 * sizeof(float));
        for (int i = 0; i < 6; i++) x->err[i] += env->cat_d[6 * r + i];
        rso_update_estimate(x);
        x->age = env->cat_age[r];
        ekf_sync_rso_uncertainty(x, env);   // sigmas of the view (a rebuilt P stays on the swapped copy)
        rso_geometry_one(env, r, 0);
    }
    return n;
}
static void cat_swap_out(OrbitalEyes* env, int n) {
    for (int k = 0; k < n; k++) {
        int r = env->cat_swapped[k];
        env->rsos[r] = env->cat_save[k];
        memcpy(env->rso_geom + 21 * r, env->cat_geom_save + 21 * k, 21 * sizeof(float));
    }
}
// Expected drop of the look-ahead U = sigma_R + sigma_T + sigma_N if telescope `sat` measures object `idx`
static inline float eig_angles(const OrbitalEyes* env, const Satellite* sat, int idx) {
    const RSO* r = &env->rsos[idx];
    const float* g = env->rso_geom + idx * 21;
    float a[3], b[3];
    float rho = los_frame(env, sat, r, a, b);
    float sm = env->angle_sigma_arcsec * 4.8481368e-6f * rho, sm2 = sm * sm;
    float Pa[3], Pb[3];
    for (int j = 0; j < 3; j++) {
        Pa[j] = r->P[j * 6 + 0] * a[0] + r->P[j * 6 + 1] * a[1] + r->P[j * 6 + 2] * a[2];
        Pb[j] = r->P[j * 6 + 0] * b[0] + r->P[j * 6 + 1] * b[1] + r->P[j * 6 + 2] * b[2];
    }
    float s11 = a[0] * Pa[0] + a[1] * Pa[1] + a[2] * Pa[2] + sm2;
    float s12 = a[0] * Pb[0] + a[1] * Pb[1] + a[2] * Pb[2];
    float s22 = b[0] * Pb[0] + b[1] * Pb[1] + b[2] * Pb[2] + sm2;
    float det = s11 * s22 - s12 * s12;
    if (!(det > 1e-30f)) return 0.0f;
    float i11 = s22 / det, i12 = -s12 / det, i22 = s11 / det;
    float e = 0.0f;
    for (int x = 0; x < 3; x++) {
        const float* Px = g + 9 + x * 3;
        float c0 = a[0] * Px[0] + a[1] * Px[1] + a[2] * Px[2];
        float c1 = b[0] * Px[0] + b[1] * Px[1] + b[2] * Px[2];
        float s = g[18 + x];
        float post = sqrtf(fmaxf(s * s - (c0 * c0 * i11 + 2.0f * c0 * c1 * i12 + c1 * c1 * i22), 0.0f));
        e += s - post;
    }
    return e;
}

// Ground sites: after a precise 3-D radar fix and a long gap, orbital shear makes P nearly singular
// (condition ~1e13, beyond float precision); rounding then turns a tiny eigenvalue negative and the prediction grows
// that direction until the covariance breaks. Check P in correlation form (unit diagonal, so km and km/s mix safely):
// if the Cholesky test fails, raise its eigenvalues to at least 1e-6 (Jacobi, 6 x 6), i.e. correlations stay a hair
// below +/-1. Applied every step to every RSO when ground_sensor is on.
static void ekf_repair_pd(float P[36]) {
    double d[6], C[36];
    for (int i = 0; i < 6; i++) d[i] = sqrt(fmax((double)P[i * 7], 1e-30));
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) C[i * 6 + j] = 0.5 * ((double)P[i * 6 + j] + P[j * 6 + i]) / (d[i] * d[j]);
    double L[36] = {0};
    int ok = 1;
    for (int i = 0; i < 6 && ok; i++)
        for (int j = 0; j <= i; j++) {
            double v = C[i * 6 + j];
            for (int k = 0; k < j; k++) v -= L[i * 6 + k] * L[j * 6 + k];
            if (i == j) { if (!(v > 1e-7)) { ok = 0; break; } L[i * 6 + i] = sqrt(v); }
            else L[i * 6 + j] = v / L[j * 6 + j];
        }
    if (ok) return;
    double V[36] = {0};
    for (int i = 0; i < 6; i++) V[i * 7] = 1.0;
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = 0.0;
        for (int p = 0; p < 6; p++) for (int q = p + 1; q < 6; q++) off += C[p * 6 + q] * C[p * 6 + q];
        if (off < 1e-24) break;
        for (int p = 0; p < 6; p++)
            for (int q = p + 1; q < 6; q++) {
                double apq = C[p * 6 + q];
                if (fabs(apq) < 1e-30) continue;
                double theta = (C[q * 6 + q] - C[p * 6 + p]) / (2.0 * apq);
                double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), sn = t * c;
                for (int k = 0; k < 6; k++) {
                    double akp = C[k * 6 + p], akq = C[k * 6 + q];
                    C[k * 6 + p] = c * akp - sn * akq; C[k * 6 + q] = sn * akp + c * akq;
                }
                for (int k = 0; k < 6; k++) {
                    double apk = C[p * 6 + k], aqk = C[q * 6 + k];
                    C[p * 6 + k] = c * apk - sn * aqk; C[q * 6 + k] = sn * apk + c * aqk;
                }
                for (int k = 0; k < 6; k++) {
                    double vkp = V[k * 6 + p], vkq = V[k * 6 + q];
                    V[k * 6 + p] = c * vkp - sn * vkq; V[k * 6 + q] = sn * vkp + c * vkq;
                }
            }
    }
    double lam[6];
    for (int i = 0; i < 6; i++) lam[i] = fmax(C[i * 7], 1e-6);
    for (int i = 0; i < 6; i++)
        for (int j = 0; j <= i; j++) {
            double v = 0.0;
            for (int k = 0; k < 6; k++) v += V[i * 6 + k] * lam[k] * V[j * 6 + k];
            P[i * 6 + j] = P[j * 6 + i] = (float)(v * d[i] * d[j]);
        }
}

// The same for radar `sat` (same cached axes as eig_angles)
static inline float eig_radar(const OrbitalEyes* env, const Satellite* sat, int idx) {
    const RSO* r = &env->rsos[idx];
    const float* g = env->rso_geom + idx * 21;
    float u[3], a[3], b[3];
    double sg[3], S[9], Si[9];
    radar_frame(env, sat, r, u, a, b, sg);
    const float* H[3] = {u, a, b};
    radar_S(r->P, H, sg, S);
    if (!inv3d(S, Si)) return 0.0f;
    float e = 0.0f;
    for (int x = 0; x < 3; x++) {
        const float* Px = g + 9 + x * 3;
        double c[3];
        for (int k = 0; k < 3; k++) c[k] = (double)H[k][0] * Px[0] + (double)H[k][1] * Px[1] + (double)H[k][2] * Px[2];
        double red = 0.0;
        for (int k = 0; k < 3; k++)
            for (int l = 0; l < 3; l++) red += c[k] * Si[k * 3 + l] * c[l];
        double sx = g[18 + x];
        if (!(red > 0.0)) red = 0.0;
        e += (float)(sx - sqrt(fmax(sx * sx - fmin(red, sx * sx), 0.0)));
    }
    return e;
}
static inline int is_radar(const OrbitalEyes* env, const Satellite* sat) {
    return env->ground_sensor && env->sensor_modality[(int)(sat - env->satellites)] == 1;
}

// The reward: sigma_R + sigma_T + sigma_N of object i predicted eig_horizon s ahead without further measurements
// (the quantity behind the expected gain, same cached w_x). A sensor's reward is how much its own measurement lowers
// it, so each sensor is credited with its own measurement only, and the reward already holds the benefit the
// measurement brings over the coming minutes.
static float horizon_u_sum(const OrbitalEyes* env, int i) {
    const RSO* r = &env->rsos[i];
    const float* hw = env->rso_hw + i * 27;
    float tq = env->eig_horizon, q = env->ekf_sigma_a * env->ekf_sigma_a * tq * tq * tq / 3.0f, u = 0.0f;
    for (int x = 0; x < 3; x++) {
        const float* wx = hw + 9 + x * 6;
        float var = q;
        for (int a = 0; a < 6; a++) {
            float s = 0.0f;
            for (int b = 0; b < 6; b++) s += r->P[a * 6 + b] * wx[b];
            var += wx[a] * s;
        }
        u += sqrtf(fmaxf(var, 0.0f));
    }
    return u;
}

// Candidate features: the expected gain of one measurement and the time to bring the estimate into the field of view
// at the maximum slew rate (object motion ignored)
static inline void candidate_physics(const OrbitalEyes* env, const Satellite* sat, const RSO* rso,
                                     float* eig, float* t_acq) {
    const float* rp = rso->est_pos;
    float dx = rp[0] - sat->pos[0], dy = rp[1] - sat->pos[1], dz = rp[2] - sat->pos[2];
    float dist = sqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1e-12f));
    float c = clampf((dx * sat->sensor_dir[0] + dy * sat->sensor_dir[1] + dz * sat->sensor_dir[2]) / dist, -1.0f, 1.0f);
    *t_acq = fmaxf(acosf(c) - sat->fov, 0.0f) / fmaxf(sat->max_slew_rate, 1e-9f);
    *eig = is_radar(env, sat) ? eig_radar(env, sat, (int)(rso - env->rsos)) : eig_angles(env, sat, (int)(rso - env->rsos));
}

// Insertion sort by priority (descending)
static void sort_by_priority_desc(int* indices, float* values, int n) {
    for (int i = 1; i < n; i++) {
        float val = values[i];
        int idx = indices[i];
        int j = i - 1;
        while (j >= 0 && values[j] < val) {
            values[j + 1] = values[j];
            indices[j + 1] = indices[j];
            j--;
        }
        values[j + 1] = val;
        indices[j + 1] = idx;
    }
}

// Min-heap helper for the top-K selection
static inline void _heap_sift_down(int* indices, float* values, int n, int i) {
    while (1) {
        int smallest = i;
        int l = 2 * i + 1;
        int r = 2 * i + 2;
        if (l < n && values[l] < values[smallest]) smallest = l;
        if (r < n && values[r] < values[smallest]) smallest = r;
        if (smallest == i) break;
        // swap
        float tv = values[i]; values[i] = values[smallest]; values[smallest] = tv;
        int   ti = indices[i]; indices[i] = indices[smallest]; indices[smallest] = ti;
        i = smallest;
    }
}

// Select the top-K elements by largest value using a min-heap of size K.
// Result is written to out_indices/out_values, sorted descending.
// all_values is READ-ONLY (not modified).
static void top_k_desc(const int* all_indices, const float* all_values, int n, int k,
                        int* out_indices, float* out_values) {
    if (k <= 0) return;
    if (k >= n) {
        // Need all elements – copy and sort in place
        memcpy(out_indices, all_indices, n * sizeof(int));
        memcpy(out_values, all_values, n * sizeof(float));
        sort_by_priority_desc(out_indices, out_values, n);
        return;
    }

    // Seed the min-heap with the first K elements
    memcpy(out_indices, all_indices, k * sizeof(int));
    memcpy(out_values, all_values, k * sizeof(float));

    // Build min-heap (smallest value at root)
    for (int i = k / 2 - 1; i >= 0; i--)
        _heap_sift_down(out_indices, out_values, k, i);

    // Scan remaining elements; replace root if larger
    for (int i = k; i < n; i++) {
        if (all_values[i] > out_values[0]) {
            out_values[0]  = all_values[i];
            out_indices[0] = all_indices[i];
            _heap_sift_down(out_indices, out_values, k, 0);
        }
    }

    // Sort the K winners descending (K is tiny – insertion sort)
    for (int i = 1; i < k; i++) {
        float val = out_values[i];
        int   idx = out_indices[i];
        int j = i - 1;
        while (j >= 0 && out_values[j] < val) {
            out_values[j + 1]  = out_values[j];
            out_indices[j + 1] = out_indices[j];
            j--;
        }
        out_values[j + 1]  = val;
        out_indices[j + 1] = idx;
    }
}

// Regional degradation alerts (alert_rate_per_h > 0)
static inline float alert_uniform(OrbitalEyes* env) {
    unsigned long long x = env->alert_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    env->alert_rng = x;
    return ((float)((x * 0x2545F4914F6CDD1DULL) >> 40) + 0.5f) / 16777216.0f;
}
static inline float fade_uniform(OrbitalEyes* env) {
    unsigned long long x = env->fade_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    env->fade_rng = x;
    return ((float)((x * 0x2545F4914F6CDD1DULL) >> 40) + 0.5f) / 16777216.0f;
}
static unsigned long long alert_seed(unsigned long long z, unsigned long long salt) {
    z ^= salt;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; z ^= z >> 31;
    return z ? z : 1;
}
// Start of an episode (or of a loaded snapshot): no alert; the RNGs from the detection seed, so the alerts are a
// fixed property of the evaluation seed.
static void alert_reset(OrbitalEyes* env) {
    unsigned long long z = env->det_rng;
    env->alert_rng = alert_seed(z, 0x8EBC6AF09C88C6E3ULL);
    env->fade_rng = alert_seed(z, 0x589965CC75374CC3ULL);
    for (int a = 0; a < env->num_agents; a++) { env->alert_onset[a] = -1; env->alert_msg_tick[a] = -1; }
}
// One step: end finished alerts and maybe issue one. Uses only its own RNG and the site positions, never the
// actions, so the alerts of an episode are the same for every method.
static void alert_step(OrbitalEyes* env) {
    for (int a = 0; a < env->num_agents; a++)
        if (env->alert_onset[a] >= 0 && env->tick > env->alert_end[a]) env->alert_onset[a] = -1;
    if (alert_uniform(env) >= env->alert_rate_per_h * env->dt / 3600.0f) return;
    int a0 = (int)(alert_uniform(env) * (float)env->num_agents), a = -1;
    for (int j = 0; j < env->num_agents; j++)
        if (env->alert_onset[(a0 + j) % env->num_agents] < 0) { a = (a0 + j) % env->num_agents; break; }
    int lmin = env->alert_lead_min_steps, lmax = env->alert_lead_max_steps > lmin ? env->alert_lead_max_steps : lmin;
    int dmin = env->alert_dur_min_steps > 0 ? env->alert_dur_min_steps : 1;
    int dmax = env->alert_dur_max_steps > dmin ? env->alert_dur_max_steps : dmin;
    int lead = lmin + (int)(alert_uniform(env) * (float)(lmax - lmin + 1)); if (lead > lmax) lead = lmax;
    int dur = dmin + (int)(alert_uniform(env) * (float)(dmax - dmin + 1)); if (dur > dmax) dur = dmax;
    float az = 2.0f * PI * alert_uniform(env), el = (15.0f + 45.0f * alert_uniform(env)) * DEG2RAD;
    float half = (env->alert_cone_min_deg + alert_uniform(env) * (env->alert_cone_max_deg - env->alert_cone_min_deg)) * DEG2RAD;
    float fade = env->alert_fade_min + alert_uniform(env) * (env->alert_fade_max - env->alert_fade_min);
    if (a < 0) return;   // every site has an alert: the draws above keep the sequence fixed anyway
    const float* p = env->satellites[a].pos;
    float pn = sqrtf(fmaxf(p[0] * p[0] + p[1] * p[1] + p[2] * p[2], 1e-12f));
    float up[3] = {p[0] / pn, p[1] / pn, p[2] / pn};
    float en = sqrtf(fmaxf(up[0] * up[0] + up[1] * up[1], 1e-12f));
    float east[3] = {-up[1] / en, up[0] / en, 0.0f};
    float north[3] = {up[1] * east[2] - up[2] * east[1], up[2] * east[0] - up[0] * east[2], up[0] * east[1] - up[1] * east[0]};
    float* c = env->alert_cone + 5 * a;
    for (int j = 0; j < 3; j++) c[j] = cosf(el) * (cosf(az) * north[j] + sinf(az) * east[j]) + sinf(el) * up[j];
    c[3] = cosf(half);
    c[4] = fade;
    env->alert_onset[a] = env->tick + lead;
    env->alert_end[a] = env->tick + lead + dur - 1;
    float* m = env->alert_msg + MESSAGE_OBS_SIZE * a;
    m[0] = 1.0f;
    m[1] = (float)lead / (float)(lmax > 0 ? lmax : 1);
    m[2] = (float)dur / (float)dmax;
    m[3] = c[0]; m[4] = c[1]; m[5] = c[2];
    m[6] = c[3];
    m[7] = fade;
    env->alert_msg_tick[a] = env->tick;
}
// 1 when sensor a's attempt on an object at rp fades: an active alert of its site and the object inside the cone.
static inline int alert_fades(OrbitalEyes* env, int a, const float* sp, const float* rp) {
    if (env->alert_rate_per_h <= 0.0f || env->alert_onset[a] < 0 || env->tick < env->alert_onset[a]
        || env->tick > env->alert_end[a]) return 0;
    const float* c = env->alert_cone + 5 * a;
    float d[3] = {rp[0] - sp[0], rp[1] - sp[1], rp[2] - sp[2]};
    float dn = sqrtf(fmaxf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2], 1e-12f));
    if ((d[0] * c[0] + d[1] * c[1] + d[2] * c[2]) / dn < c[3]) return 0;
    if (fade_uniform(env) >= c[4]) return 0;
    return 1;
}
static void compute_observations(OrbitalEyes* env);
static void set_was_my_target(OrbitalEyes* env);

void c_reset(OrbitalEyes* env) {
    env->tick = 0;
    env->u_mean_accum = 0.0;
    env->ep_point_attempts = 0.0f;
    env->ep_point_misses = 0.0f;
    env->epoch_time = 0.0f;

    // Sensors: ground sites, or satellites spaced evenly in mean anomaly on each orbit
    int sat_idx = 0;
    if (env->ground_sensor) {
        for (int i = 0; i < env->num_agents; i++) set_ground_station(env, &env->satellites[i], i);
        update_ground_sites(env);   // same sites at t = 0, velocity w x r
        sat_idx = env->num_agents;
    }
    for (int o = 0; o < env->num_orbits; o++) {
        OrbitConfig* oc = &env->orbits[o];
        float inc_rad = oc->inc * DEG2RAD;
        float raan_rad = oc->raan * DEG2RAD;
        float omega_rad = oc->omega * DEG2RAD;

        for (int j = 0; j < oc->num_sats && sat_idx < env->num_agents; j++) {
            Satellite* s = &env->satellites[sat_idx];
            s->oe_a = oc->a;
            s->oe_e = oc->e;
            s->oe_inc = inc_rad;
            s->oe_raan = raan_rad;
            s->oe_omega = omega_rad;
            s->orbit_id = o;
            s->oe_M0 = 2.0f * PI * (float)j / (float)oc->num_sats;
            precompute_orbital_cache(
                s->oe_a, s->oe_e, s->oe_inc,
                &s->oe_n, &s->oe_sqrt_mu_a, &s->oe_sqrt_1_e2,
                &s->oe_cos_inc, &s->oe_sin_inc);
            precompute_rotation_columns(
                s->oe_raan, s->oe_omega, s->oe_cos_inc, s->oe_sin_inc,
                &s->oe_Px, &s->oe_Py, &s->oe_Pz,
                &s->oe_Qx, &s->oe_Qy, &s->oe_Qz);
            propagate_cached(
                s->oe_a, s->oe_e, s->oe_raan, s->oe_omega, s->oe_M0,
                0.0f,
                s->oe_n, s->oe_sqrt_mu_a, s->oe_sqrt_1_e2,
                s->oe_cos_inc, s->oe_sin_inc,
                &s->pos[0], &s->pos[1], &s->pos[2],
                &s->vel[0], &s->vel[1], &s->vel[2]);

            // boresight at the nadir
            s->sensor_dir[0] = -s->pos[0];
            s->sensor_dir[1] = -s->pos[1];
            s->sensor_dir[2] = -s->pos[2];
            vec3_normalize(&s->sensor_dir[0], &s->sensor_dir[1], &s->sensor_dir[2]);

            s->last_action = 0;
            s->last_action_idx = 0;
            s->observed_any = 0;
            sat_idx++;
        }
    }

    // Objects with random orbital elements
    for (int i = 0; i < env->num_rso; i++) {
        RSO* r = &env->rsos[i];
        r->oe_a = randf(env->rso_a_min, env->rso_a_max);
        r->oe_e = randf(env->rso_e_min, env->rso_e_max);
        if (env->rso_dome_mode == 2) {
            sample_band_orbit_plane(env, &r->oe_inc, &r->oe_raan);
        } else {
            r->oe_inc = randf(env->rso_inc_min * DEG2RAD, env->rso_inc_max * DEG2RAD);
            r->oe_raan = randf(0.0f, 2.0f * PI);
        }
        r->oe_omega = randf(0.0f, 2.0f * PI);
        r->oe_M0 = randf(0.0f, 2.0f * PI);

        precompute_orbital_cache(
            r->oe_a, r->oe_e, r->oe_inc,
            &r->oe_n, &r->oe_sqrt_mu_a, &r->oe_sqrt_1_e2,
            &r->oe_cos_inc, &r->oe_sin_inc);
        precompute_rotation_columns(
            r->oe_raan, r->oe_omega, r->oe_cos_inc, r->oe_sin_inc,
            &r->oe_Px, &r->oe_Py, &r->oe_Pz,
            &r->oe_Qx, &r->oe_Qy, &r->oe_Qz);

        propagate_cached(
            r->oe_a, r->oe_e, r->oe_raan, r->oe_omega, r->oe_M0,
            0.0f,
            r->oe_n, r->oe_sqrt_mu_a, r->oe_sqrt_1_e2,
            r->oe_cos_inc, r->oe_sin_inc,
            &r->pos[0], &r->pos[1], &r->pos[2],
            &r->vel[0], &r->vel[1], &r->vel[2]);

        // Initial catalogue: sigmas and age sampled in [min, max], the sigmas then grown over that age
        float ur_max  = fmaxf(env->u_init_r,        env->u_init_r_max);
        float ut_max  = fmaxf(env->u_init_t,        env->u_init_t_max);
        float un_max  = fmaxf(env->u_init_n,        env->u_init_n_max);
        float sv_max  = fmaxf(env->sigma_vel_init,  env->sigma_vel_init_max);
        float age_max = fmaxf(env->age_init,        env->age_init_max);
        float init_r   = randf(env->u_init_r,       ur_max);
        float init_t   = randf(env->u_init_t,       ut_max);
        float init_n   = randf(env->u_init_n,       un_max);
        float init_sv  = randf(env->sigma_vel_init, sv_max);
        float init_age = randf(env->age_init,       age_max);
        r->sigma_vel = init_sv;
        r->age = init_age;
        float age = init_age;
        r->u_r = fmaxf(env->u_min_r,
            init_r + (env->growth_a_r + 0.5f * env->growth_b_r * age) * age);
        r->u_t = fmaxf(env->u_min_t,
            init_t + (env->growth_a_t + 0.5f * env->growth_b_t * age) * age);
        r->u_n = fmaxf(env->u_min_n,
            init_n + (env->growth_a_n + 0.5f * env->growth_b_n * age) * age);
        r->u_sum = r->u_r + r->u_t + r->u_n;
        ekf_init_P(r->P, r->pos, r->vel,
                   r->u_r, r->u_t, r->u_n, r->sigma_vel);

        r->size = env->rso_size_log
            ? expf(randf(logf(fmaxf(env->rso_size_min, 1e-3f)), logf(fmaxf(env->rso_size_max, 1e-3f))))
            : randf(env->rso_size_min, env->rso_size_max);
        r->num_agents_observing = 0;
        r->last_miss_tick = -1;
        r->last_miss_agent = -1;
    }

    // Hidden catalogue errors, seeded from this episode's catalogue (its own RNG, so rand() draws stay as they are)
    {
        unsigned int b0, b1;
        memcpy(&b0, &env->rsos[0].oe_M0, 4);
        memcpy(&b1, &env->rsos[env->num_rso - 1].oe_raan, 4);
        env->err_rng = (((unsigned long long)b0 << 32) | b1) ^ 0x9E3779B97F4A7C15ULL;
        if (!env->err_rng) env->err_rng = 1;
        for (int i = 0; i < env->num_rso; i++) err_sample(env, &env->rsos[i]);
    }

    for (int i = 0; i < env->num_agents * env->num_rso; i++) {
        env->steps_since_observed[i] = -1;
    }

    memset(env->top_k_indices, 0,
           env->num_agents * env->rso_top_k * sizeof(int));

    // Zero rewards and terminals
    memset(env->rewards, 0, env->num_agents * sizeof(float));
    memset(env->terminals, 0, env->num_agents * sizeof(unsigned char));

    // Mean initial uncertainty, the unit of the reward
    {
        float sum_U_init = 0.0f;
        for (int i = 0; i < env->num_rso; i++) {
            sum_U_init += env->rsos[i].u_sum;
        }
        env->U_ref = sum_U_init / (float)env->num_rso;
    }
    if (env->U_ref < 1e-6f) env->U_ref = 1.0f;  // safety

    // Ground sites: the Sun at a random ecliptic longitude for this episode and the detection RNG, drawn after the
    // population
    if (env->ground_sensor) {
        float lam = randf(0.0f, 2.0f * PI);
        env->sun_dir[0] = cosf(lam);
        env->sun_dir[1] = sinf(lam) * cosf(ECLIPTIC_OBLIQ);
        env->sun_dir[2] = sinf(lam) * sinf(ECLIPTIC_OBLIQ);
        unsigned int b0 = (unsigned int)rand(), b1 = (unsigned int)rand();
        env->det_rng = (((unsigned long long)b0 << 32) | b1) ^ 0xD1B54A32D192ED03ULL;
        if (!env->det_rng) env->det_rng = 1;
    }
    if (env->alert_rate_per_h > 0.0f) alert_reset(env);
    env->tx_fan = env->tx_fan_prev = 0;

    if (env->catalogue_sync_steps > 0) cat_reset(env);

    env->k_active = env->rso_top_k_min > 0
        ? env->rso_top_k_min + rand() % (env->rso_top_k - env->rso_top_k_min + 1) : env->rso_top_k;

    compute_observations(env);
    set_was_my_target(env);
}

// Episode snapshots, recorded by `vista eval --snapshot-every` and used as starting states of training
// A snapshot holds everything a step reads and changes during an episode: the clock, the accumulators, the hidden-
// error RNG, every satellite and RSO (truth, estimate, covariance, miss memory), the per-sensor observation counters
// and the per-RSO geometry caches. The configuration stays the env's own; the header guards against a mismatch.
#define OE_SNAP_MAGIC 0x4F45534EU
typedef struct {
    unsigned int magic, num_agents, num_rso, rso_bytes, sat_bytes;
    int tick;
    double u_mean_accum;
    unsigned long long err_rng;
    float ep_point_attempts, ep_point_misses, epoch_time, U_ref;
} SnapHeader;

static size_t snapshot_size(const OrbitalEyes* env) {
    size_t n = (size_t)env->num_rso, a = (size_t)env->num_agents;
    return sizeof(SnapHeader) + a * sizeof(Satellite) + n * sizeof(RSO) + a * n * sizeof(int)
         + n * (21 + 27) * sizeof(float);
}

static void snapshot_save(const OrbitalEyes* env, unsigned char* buf) {
    size_t n = (size_t)env->num_rso, a = (size_t)env->num_agents;
    SnapHeader h = {OE_SNAP_MAGIC, (unsigned)a, (unsigned)n, (unsigned)sizeof(RSO), (unsigned)sizeof(Satellite),
                    env->tick, env->u_mean_accum, env->err_rng, env->ep_point_attempts, env->ep_point_misses,
                    env->epoch_time, env->U_ref};
    memcpy(buf, &h, sizeof h); buf += sizeof h;
    memcpy(buf, env->satellites, a * sizeof(Satellite)); buf += a * sizeof(Satellite);
    memcpy(buf, env->rsos, n * sizeof(RSO)); buf += n * sizeof(RSO);
    memcpy(buf, env->steps_since_observed, a * n * sizeof(int)); buf += a * n * sizeof(int);
    memcpy(buf, env->rso_geom, n * 21 * sizeof(float)); buf += n * 21 * sizeof(float);
    memcpy(buf, env->rso_hw, n * 27 * sizeof(float));
}

// Returns 0 on success, -1 if the snapshot was recorded with another population or layout.
static int snapshot_load(OrbitalEyes* env, const unsigned char* buf) {
    size_t n = (size_t)env->num_rso, a = (size_t)env->num_agents;
    SnapHeader h;
    memcpy(&h, buf, sizeof h); buf += sizeof h;
    if (h.magic != OE_SNAP_MAGIC || h.num_agents != a || h.num_rso != n || h.rso_bytes != sizeof(RSO)
            || h.sat_bytes != sizeof(Satellite) || h.tick < 0 || h.tick >= env->max_steps)
        return -1;
    env->tick = h.tick; env->u_mean_accum = h.u_mean_accum; env->err_rng = h.err_rng;
    env->ep_point_attempts = h.ep_point_attempts; env->ep_point_misses = h.ep_point_misses;
    env->epoch_time = h.epoch_time; env->U_ref = h.U_ref;
    memcpy(env->satellites, buf, a * sizeof(Satellite)); buf += a * sizeof(Satellite);
    memcpy(env->rsos, buf, n * sizeof(RSO)); buf += n * sizeof(RSO);
    memcpy(env->steps_since_observed, buf, a * n * sizeof(int)); buf += a * n * sizeof(int);
    memcpy(env->rso_geom, buf, n * 21 * sizeof(float)); buf += n * 21 * sizeof(float);
    memcpy(env->rso_hw, buf, n * 27 * sizeof(float));
    memset(env->rewards, 0, a * sizeof(float));
    memset(env->terminals, 0, a * sizeof(unsigned char));
    if (env->catalogue_sync_steps > 0) cat_reset(env);   // a loaded state starts with a shared catalogue
    if (env->alert_rate_per_h > 0.0f) alert_reset(env);   // and without an alert
    env->tx_fan = env->tx_fan_prev = 0;                  // and with nothing lit
    compute_observations(env);
    set_was_my_target(env);
    return 0;
}

// Observations of every sensor
static void compute_observations(OrbitalEyes* env) {
    rso_geometry(env);

    // random retrieval: a fresh score per object and step
    int pmode = env->priority_mode;
    if (pmode == 3) {
        for (int r = 0; r < env->num_rso; r++) env->base_priority[r] = randf(0.0f, 1.0f);
    }

    for (int a = 0; a < env->num_agents; a++) {
        Satellite* sat = &env->satellites[a];
        float* obs = env->observations + a * env->obs_size;
        int n_swapped = env->catalogue_sync_steps > 0 ? cat_swap_in(env, a) : 0;   // this sensor's catalogue view

        memset(obs, 0, env->obs_size * sizeof(float));

        // Ego token: position, velocity, boresight, last action slot / (K - 1), 0, FOV / pi
        int idx = 0;
        obs[idx++] = sat->pos[0] / env->obs_dist_norm;
        obs[idx++] = sat->pos[1] / env->obs_dist_norm;
        obs[idx++] = sat->pos[2] / env->obs_dist_norm;
        obs[idx++] = sat->vel[0] / env->obs_vel_norm;
        obs[idx++] = sat->vel[1] / env->obs_vel_norm;
        obs[idx++] = sat->vel[2] / env->obs_vel_norm;
        obs[idx++] = sat->sensor_dir[0];
        obs[idx++] = sat->sensor_dir[1];
        obs[idx++] = sat->sensor_dir[2];
        obs[idx++] = (float)sat->last_action_idx / (float)(env->k_active > 1 ? env->k_active - 1 : 1);
        obs[idx++] = 0.0f;
        obs[idx++] = sat->fov / PI;

        // Teammate tokens: relative position, boresight, detected at the last step
        int agent_idx = 0;
        for (int j = 0; j < env->num_agents; j++) {
            if (j == a) continue;
            Satellite* other = &env->satellites[j];
            int base = env->agents_obs_offset + agent_idx * OTHER_AGENT_SIZE;
            obs[base + 0] = (other->pos[0] - sat->pos[0]) / env->obs_dist_norm;
            obs[base + 1] = (other->pos[1] - sat->pos[1]) / env->obs_dist_norm;
            obs[base + 2] = (other->pos[2] - sat->pos[2]) / env->obs_dist_norm;
            obs[base + 3] = other->sensor_dir[0];
            obs[base + 4] = other->sensor_dir[1];
            obs[base + 5] = other->sensor_dir[2];
            obs[base + 6] = (float)other->observed_any;
            agent_idx++;
        }

        // Reachability of every estimate (Earth occlusion, range, elevation mask, darkness and sunlight for a
        // telescope), branchless so the scan vectorises, then the retrieval score; unreachable objects rank last
        {
            float sx = sat->pos[0], sy = sat->pos[1], sz = sat->pos[2];
            float sat_c = sx * sx + sy * sy + sz * sz
                        - EARTH_RADIUS_KM * EARTH_RADIUS_KM;
            int use_earth = env->enable_earth_mask;
            int use_range = env->enable_range_mask;
            float max_r2 = env->max_obs_range * env->max_obs_range;
            int use_elev = env->ground_sensor && env->min_elevation_deg > 0.0f;
            float se = sinf(env->min_elevation_deg * DEG2RAD), elev_k = se * se * (sx * sx + sy * sy + sz * sz);
            const RSO* rsos = env->rsos;
            const float* bp = env->base_priority;
            int* rf = env->reachable_flags;
            float* pv = env->priority_sort_values;
            int opt_on = optical_lit(env, a), opt_dark = opt_on ? station_dark(env, sat) : 1;
            for (int r = 0; r < env->num_rso; r++) {
                const float* vp = rsos[r].est_pos;
                float dx = vp[0] - sx;
                float dy = vp[1] - sy;
                float dz = vp[2] - sz;
                float aa = dx * dx + dy * dy + dz * dz;
                float b = 2.0f * (sx * dx + sy * dy + sz * dz);
                float inv2a = 0.5f / aa;
                float tstar = -b * inv2a;
                float min_f = sat_c - b * b * inv2a * 0.5f;
                int blocked = use_earth & (tstar > 0.0f) & (tstar < 1.0f)
                            & (min_f < 0.0f);
                int out_of_range = use_range & (aa > max_r2);
                float dup = dx * sx + dy * sy + dz * sz;   // sin(elevation) |d| |sat|
                int low = use_elev & ((dup < 0.0f) | (dup * dup < elev_k * aa));
                int reachable = !(blocked | out_of_range | low);
                if (opt_on) reachable = reachable & opt_dark & sunlit(env, vp);   // dark site, sunlit object
                rf[r] = reachable;
                pv[r] = reachable ? bp[r] : bp[r] - 1e6f;
            }
            if (pmode == 6) {
                for (int r = 0; r < env->num_rso; r++) {
                    if (!rf[r]) { pv[r] = -1e6f; continue; }
                    float e, t;
                    candidate_physics(env, sat, &env->rsos[r], &e, &t);
                    pv[r] = detection_prob_total(env, sat, &env->rsos[r]) * e / (env->dt + t);
                }
            }
        }
        top_k_desc(env->priority_sort_indices, env->priority_sort_values,
                   env->num_rso, env->k_active,
                   env->topk_out_indices, env->topk_out_values);

        // Candidate tokens
        int tokens_written = 0;
        for (int k = 0; k < env->k_active; k++) {
            int rso_idx = env->topk_out_indices[k];
            RSO* rso = &env->rsos[rso_idx];
            const float* rp = rso->est_pos;
            const float* rv = rso->est_vel;

            env->top_k_indices[a * env->rso_top_k + tokens_written] = rso_idx;

            int base = env->rso_obs_offset + tokens_written * RSO_TOKEN_SIZE;

            // Relative position
            obs[base + 0] = (rp[0] - sat->pos[0]) / env->obs_dist_norm;
            obs[base + 1] = (rp[1] - sat->pos[1]) / env->obs_dist_norm;
            obs[base + 2] = (rp[2] - sat->pos[2]) / env->obs_dist_norm;

            // Relative velocity
            obs[base + 3] = (rv[0] - sat->vel[0]) / env->obs_vel_norm;
            obs[base + 4] = (rv[1] - sat->vel[1]) / env->obs_vel_norm;
            obs[base + 5] = (rv[2] - sat->vel[2]) / env->obs_vel_norm;

            // Sigmas and age, log-scaled
            obs[base + 6] = logf(1.0f + rso->u_r / env->obs_u_norm);
            obs[base + 7] = logf(1.0f + rso->u_t / env->obs_u_norm);
            obs[base + 8] = logf(1.0f + rso->u_n / env->obs_u_norm);
            obs[base + 9] = logf(1.0f + rso->sigma_vel / env->obs_u_vel_norm);
            obs[base + 10] = logf(1.0f + rso->age / env->obs_age_norm);

            // In the field of view now
            float dx = rp[0] - sat->pos[0];
            float dy = rp[1] - sat->pos[1];
            float dz = rp[2] - sat->pos[2];
            float dist = vec3_len(dx, dy, dz);
            int visible = env->reachable_flags[rso_idx];
            if (visible && dist > 1e-6f) {
                float dot = (dx * sat->sensor_dir[0] + dy * sat->sensor_dir[1]
                           + dz * sat->sensor_dir[2]) / dist;
                if (dot < cosf(sat->fov)) visible = 0;
            }
            // slot 12, read by the action mask. Ground sites: observable (above the mask, in range, not occluded,
            // lit); in view now is time to acquire 0 (slot 17). Satellites: observable and in view now.
            obs[base + 12] = env->ground_sensor ? (float)env->reachable_flags[rso_idx] : (float)visible;

            obs[base + 14] = 0.0f;  // selected at the last step, set by set_was_my_target

            // steps since this sensor detected it
            int sso = env->steps_since_observed[a * env->num_rso + rso_idx];
            obs[base + 15] = (sso < 0) ? -1.0f
                           : clampf((float)sso / env->obs_age_norm, 0.0f, 1.0f);
            // miss memory: the share of the detection probability a retry loses (the scheduler's rule; 1 = blocked)
            int miss_tick, miss_agent;
            cat_miss_view(env, a, rso_idx, &miss_tick, &miss_agent);
            float v = 0.0f;
            if (miss_tick >= 0) {
                float el = (float)(env->tick - miss_tick) * env->dt;
                float m0 = miss_agent == a ? env->miss_token_same : env->miss_token_other;
                v = el < env->miss_token_tabu ? 1.0f : (1.0f - m0) * expf(-el / fmaxf(env->miss_token_tau, 1e-3f));
            }
            obs[base + 16] = v;

            // detection probability, time to acquire, expected gain, and in slot 11 the retrieval score as the
            // expected gain per step, Pd * EIG * dt / (dt + t_acq)
            obs[base + 13] = detection_prob_total(env, sat, rso);
            float e, t;
            candidate_physics(env, sat, rso, &e, &t);
            obs[base + 17] = tanhf(t / 60.0f);
            obs[base + 18] = logf(1.0f + e / env->obs_u_norm);
            float sc = detection_prob_total(env, sat, rso) * e * env->dt / (env->dt + t);
            obs[base + 11] = logf(1.0f + sc / env->obs_u_norm);

            tokens_written++;
        }

        for (int k = tokens_written; k < env->rso_top_k; k++) {
            env->top_k_indices[a * env->rso_top_k + k] = -1;
        }
        // the alert message, at the step it arrives only
        if (env->alert_rate_per_h > 0.0f && env->alert_msg_tick[a] == env->tick)
            memcpy(obs + env->message_obs_offset, env->alert_msg + MESSAGE_OBS_SIZE * a, MESSAGE_OBS_SIZE * sizeof(float));
        if (n_swapped) cat_swap_out(env, n_swapped);
    }
}

// Token slot 14: the object this sensor selected at the last step
static void set_was_my_target(OrbitalEyes* env) {
    for (int a = 0; a < env->num_agents; a++) {
        Satellite* sat = &env->satellites[a];
        int prev_global_rso = -1;
        if (env->tick > 0) {
            prev_global_rso = sat->last_action;
        }

        for (int k = 0; k < env->rso_top_k; k++) {
            int global_idx = env->top_k_indices[a * env->rso_top_k + k];
            if (global_idx < 0) continue;
            float* obs = env->observations + a * env->obs_size;
            int base = env->rso_obs_offset + k * RSO_TOKEN_SIZE;
            obs[base + 14] = (global_idx == prev_global_rso) ? 1.0f : 0.0f;
        }
    }
}

void c_step(OrbitalEyes* env) {
    env->tick++;
    env->epoch_time += env->dt;

    memset(env->rewards, 0, env->num_agents * sizeof(float));
    memset(env->terminals, 0, env->num_agents * sizeof(unsigned char));
    for (int a = 0; a < env->num_agents; a++) env->satellites[a].step_gain = 0.0f;

    // 1. Motion: sites turn with the Earth, satellites and objects follow their Keplerian orbits, the hidden errors
    // are propagated, and maybe an alert is issued
    if (env->ground_sensor) update_ground_sites(env);
    for (int i = 0; i < env->num_agents && !env->ground_sensor; i++) {
        Satellite* s = &env->satellites[i];
        propagate_cached_rot(
            s->oe_a, s->oe_e, s->oe_M0, env->epoch_time,
            s->oe_n, s->oe_sqrt_mu_a, s->oe_sqrt_1_e2,
            s->oe_Px, s->oe_Py, s->oe_Pz, s->oe_Qx, s->oe_Qy, s->oe_Qz,
            &s->pos[0], &s->pos[1], &s->pos[2],
            &s->vel[0], &s->vel[1], &s->vel[2]);
    }
    for (int i = 0; i < env->num_rso; i++) {
        RSO* r = &env->rsos[i];
        propagate_cached_rot(
            r->oe_a, r->oe_e, r->oe_M0, env->epoch_time,
            r->oe_n, r->oe_sqrt_mu_a, r->oe_sqrt_1_e2,
            r->oe_Px, r->oe_Py, r->oe_Pz, r->oe_Qx, r->oe_Qy, r->oe_Qz,
            &r->pos[0], &r->pos[1], &r->pos[2],
            &r->vel[0], &r->vel[1], &r->vel[2]);
    }
    for (int i = 0; i < env->num_rso; i++) err_propagate(env, &env->rsos[i]);
    if (env->catalogue_sync_steps > 0)
        for (int i = 0; i < env->num_rso; i++)
            if (env->cat_seen[i]) err_transition(env, &env->rsos[i], env->cat_d + 6 * i);
    if (env->alert_rate_per_h > 0.0f) alert_step(env);

    // 2. Actions: each sensor slews towards its own catalogue view of the selected object
    for (int a = 0; a < env->num_agents; a++) {
        Satellite* sat = &env->satellites[a];
        int action = env->actions[a];
        action = clampi(action, 0, env->k_active - 1);
        sat->last_action_idx = action;
        int global_rso = env->top_k_indices[a * env->rso_top_k + action];
        if (global_rso >= 0 && global_rso < env->num_rso) {
            float target_dir[3], tp[3];
            cat_view_pos(env, a, global_rso, tp);
            target_dir[0] = tp[0] - sat->pos[0];
            target_dir[1] = tp[1] - sat->pos[1];
            target_dir[2] = tp[2] - sat->pos[2];
            vec3_normalize(&target_dir[0], &target_dir[1], &target_dir[2]);

            slew_sensor(sat->sensor_dir, target_dir,
                       sat->max_slew_rate, env->dt);
            sat->last_action = global_rso;
        }
    }

    // 3. Detections: the true object inside the field of view, unblocked, in range and above the mask; a telescope
    // also needs a dark site and a sunlit object and detects it with its photometric probability; an alert may fade
    // the attempt
    for (int i = 0; i < env->num_rso; i++) {
        env->rsos[i].num_agents_observing = 0;
    }
    int total_observations = 0;
    if (env->bistatic_tx >= 0) {
        env->tx_fan_prev = env->tx_fan; env->tx_fan = 0;
        for (int j = 0; j < 3; j++) env->tx_dir_prev[j] = env->tx_dir[j];
    }

    for (int a = 0; a < env->num_agents; a++) {
        Satellite* sat = &env->satellites[a];
        int agent_observed_any = 0;
        int global_rso = sat->last_action;
        if (global_rso >= 0 && global_rso < env->num_rso) {
            RSO* rso = &env->rsos[global_rso];

            float dx = rso->pos[0] - sat->pos[0];
            float dy = rso->pos[1] - sat->pos[1];
            float dz = rso->pos[2] - sat->pos[2];
            float dist = vec3_len(dx, dy, dz);
            int visible = 1;

            if (dist > 1e-6f) {
                float dot = (dx * sat->sensor_dir[0] + dy * sat->sensor_dir[1]
                           + dz * sat->sensor_dir[2]) / dist;
                if (dot < cosf(sat->fov)) visible = 0;
            }
            if (visible && env->enable_earth_mask) {
                if (earth_occluded(sat->pos, rso->pos)) visible = 0;
            }
            if (visible && env->enable_range_mask) {
                if (dist > env->max_obs_range) visible = 0;
            }
            if (visible && below_mask(env, sat->pos, rso->pos)) visible = 0;
            // a telescope in daylight makes no attempt
            int daylight = 0;
            if (optical_lit(env, a)) {
                if (!station_dark(env, sat)) { daylight = 1; visible = 0; }
                else if (visible && (!sunlit(env, rso->pos)
                         || det_uniform(env) >= photometric_prob(env, sat, rso->pos, rso->size))) visible = 0;
            }
            if (visible && alert_fades(env, a, sat->pos, rso->pos)) visible = 0;
            // bistatic pair: the transmitter lights a fan and measures nothing; the receiver hears only objects in
            // the fan lit in the previous step. Neither leaves miss evidence where nothing was lit.
            int no_evidence = 0;
            if (env->bistatic_tx >= 0) {
                if (a == env->bistatic_tx) {
                    env->tx_fan = 1;
                    for (int j = 0; j < 3; j++) env->tx_dir[j] = sat->sensor_dir[j];
                    visible = 0; no_evidence = 1;
                } else if (a == env->bistatic_rx) {
                    const float* tp = env->satellites[env->bistatic_tx].pos;
                    float v[3] = {rso->pos[0] - tp[0], rso->pos[1] - tp[1], rso->pos[2] - tp[2]};
                    float vn = vec3_len(v[0], v[1], v[2]);
                    int lit = env->tx_fan_prev && vn > 1e-6f
                        && (v[0] * env->tx_dir_prev[0] + v[1] * env->tx_dir_prev[1] + v[2] * env->tx_dir_prev[2]) / vn
                           >= cosf(env->bistatic_fan_deg * DEG2RAD)
                        && !(env->enable_earth_mask && earth_occluded(tp, rso->pos))
                        && !(env->enable_range_mask && vn > env->max_obs_range)
                        && !below_mask(env, tp, rso->pos);
                    if (!lit) { visible = 0; no_evidence = 1; }
                }
            }

            if (!daylight && !no_evidence) {
                // attempt = boresight on the estimate as this sensor knows it; miss = the true object not detected
                float ep[3];
                cat_view_pos(env, a, global_rso, ep);
                float ex = ep[0] - sat->pos[0], ey = ep[1] - sat->pos[1];
                float ez = ep[2] - sat->pos[2];
                float ed = vec3_len(ex, ey, ez);
                if (ed > 1e-6f && (ex * sat->sensor_dir[0] + ey * sat->sensor_dir[1]
                                   + ez * sat->sensor_dir[2]) / ed >= cosf(sat->fov)) {
                    env->ep_point_attempts += 1.0f;
                    if (!visible) {
                        env->ep_point_misses += 1.0f; rso->last_miss_tick = env->tick; rso->last_miss_agent = a;
                        if (env->catalogue_sync_steps > 0) env->cat_own_miss[a * env->num_rso + global_rso] = env->tick;
                    }
                }
            }
            if (visible) {
                rso->num_agents_observing++;
                env->steps_since_observed[a * env->num_rso + global_rso] = 0;
                total_observations++;
                agent_observed_any = 1;
            }
        }
        sat->observed_any = agent_observed_any;
    }

    // 4. Filter: predict every covariance one step, then one update per sensor that detected the object, each paid
    // the drop of the look-ahead uncertainty its update gives (the transmitter of a bistatic pair the receiver's)
    float mean_age = 0.0f;
    for (int i = 0; i < env->num_rso; i++) {
        RSO* r = &env->rsos[i];
        int cat = env->catalogue_sync_steps > 0;
        if (cat && env->cat_seen[i]) cat_view_predict(env, i);   // a view kept since an earlier step
        ekf_predict_fixed_dt_order2(r->P, r->pos, env->ekf_sigma_a, env->dt);
        if (r->num_agents_observing > 0) {
            // catalogue views: the observers know this step's measurements, the others keep the prior entry
            float cat_e0[6];
            unsigned int cat_bits = 0;
            if (cat) {
                for (int a = 0; a < env->num_agents; a++)
                    if (env->satellites[a].observed_any && env->satellites[a].last_action == i) cat_bits |= 1u << a;
                if (cat_bits && !env->cat_seen[i]) cat_view_start(env, i);
                memcpy(cat_e0, r->err, sizeof(cat_e0));
            }
            for (int a = 0; a < env->num_agents; a++) {
                const Satellite* s = &env->satellites[a];
                if (!(s->observed_any && s->last_action == i)) continue;
                float u0 = horizon_u_sum(env, i);
                if (is_radar(env, s)) ekf_update_radar(env, r, s);
                else ekf_update_angles(env, r, s);
                float gain = u0 - horizon_u_sum(env, i);
                env->satellites[a].step_gain += gain;
                if (env->bistatic_tx >= 0 && a == env->bistatic_rx) env->satellites[env->bistatic_tx].step_gain += gain;
            }
            if (cat_bits) {
                for (int k = 0; k < 6; k++) env->cat_d[6 * i + k] += cat_e0[k] - r->err[k];
                env->cat_seen[i] |= cat_bits;
            }
            r->age = 0.0f;
        } else {
            r->age += env->dt;
        }
        if (env->ground_sensor) ekf_repair_pd(r->P);
        float cat_e1[3] = {r->err[0], r->err[1], r->err[2]};   // before the cap below
        if (env->ekf_sigma_max > 0.0f) {
            // Consistent cap: shrink the position error and its covariance by the same factor (P_rr by s^2,
            // P_rv by s, err_r by s), keeping the r-v correlation that drives the growth. Rebuilding P from RTN
            // sigmas (below) would drop that correlation while the hidden error keeps growing.
            float sg_r, sg_t, sg_n, sg_v;
            ekf_rtn_sigmas(r->P, r->pos, r->vel, &sg_r, &sg_t, &sg_n, &sg_v);
            float smx = fmaxf(sg_r, fmaxf(sg_t, sg_n)), lim = 0.999f * env->ekf_sigma_max;
            if (isfinite(smx) && smx > lim) {
                float s = lim / smx;
                for (int i = 0; i < 3; i++) {
                    for (int j = 0; j < 3; j++) r->P[i * 6 + j] *= s * s;
                    for (int j = 3; j < 6; j++) { r->P[i * 6 + j] *= s; r->P[j * 6 + i] *= s; }
                    r->err[i] *= s;
                }
                rso_update_estimate(r);
            }
        }
        if (cat && env->cat_seen[i]) {
            // the same cap on the view, which keeps its own error: err + d before the cap, scaled by its factor
            float sv = 1.0f;
            float* Pv = env->cat_P + 36 * i;
            if (env->ekf_sigma_max > 0.0f) {
                float sg_r, sg_t, sg_n, sg_v;
                ekf_rtn_sigmas(Pv, r->pos, r->vel, &sg_r, &sg_t, &sg_n, &sg_v);
                float smx = fmaxf(sg_r, fmaxf(sg_t, sg_n)), lim = 0.999f * env->ekf_sigma_max;
                if (isfinite(smx) && smx > lim) {
                    sv = lim / smx;
                    for (int k = 0; k < 3; k++) {
                        for (int j = 0; j < 3; j++) Pv[k * 6 + j] *= sv * sv;
                        for (int j = 3; j < 6; j++) { Pv[k * 6 + j] *= sv; Pv[j * 6 + k] *= sv; }
                    }
                }
            }
            for (int k = 0; k < 3; k++) env->cat_d[6 * i + k] = sv * (cat_e1[k] + env->cat_d[6 * i + k]) - r->err[k];
        }
        if (ekf_sync_rso_uncertainty(r, env)) {
            // P rebuilt (non-finite or velocity cap, rare): redraw the hidden error from the new P.
            err_sample(env, r);
            if (cat) env->cat_seen[i] = 0;   // the views restart from the redrawn entry
        }
        mean_age += r->age;
    }

    // a pair detected at this step was set to 0 above and counts 1 after this
    for (int i = 0; i < env->num_agents * env->num_rso; i++) {
        if (env->steps_since_observed[i] >= 0) {
            env->steps_since_observed[i]++;
        }
    }

    {
        double su = 0.0;
        for (int i = 0; i < env->num_rso; i++) su += env->rsos[i].u_sum;
        env->u_mean_accum += su / (double)env->num_rso;
    }

    // 5. Reward: each sensor its own look-ahead gain, in units of the mean initial uncertainty
    for (int a = 0; a < env->num_agents; a++) {
        env->rewards[a] = env->satellites[a].step_gain / env->U_ref;
    }
    for (int a = 0; a < env->num_agents; a++) {
        env->log.episode_return += env->rewards[a];
    }
    env->log.total_observations += (float)total_observations;

    // 6. End of episode: log and reset
    int done = (env->tick >= env->max_steps);
    if (done) {
        for (int a = 0; a < env->num_agents; a++) {
            env->terminals[a] = 1;
        }

        env->log.episode_length += (float)env->tick;
        env->log.episode_return /= (float)env->num_agents;

        float sum_U = 0.0f, max_U = 0.0f;
        int above_threshold = 0;
        for (int i = 0; i < env->num_rso; i++) {
            float U = env->rsos[i].u_sum;
            sum_U += U;
            if (U > max_U) max_U = U;
            if (U > env->uncertainty_threshold) above_threshold++;
        }
        env->log.mean_uncertainty += sum_U / (float)env->num_rso;
        env->log.time_avg_uncertainty += (float)(env->u_mean_accum / (double)(env->tick > 0 ? env->tick : 1));
        env->log.pointing_attempts += env->ep_point_attempts;
        env->log.pointing_misses += env->ep_point_misses;
        env->log.max_uncertainty += max_U;
        env->log.fraction_above_threshold += (float)above_threshold / (float)env->num_rso;
        env->log.mean_age += mean_age / (float)env->num_rso;
        env->log.effective_tracked += (float)env->num_rso * (1.0f - (float)above_threshold / (float)env->num_rso);

        env->log.n += 1.0f;
        c_reset(env);
        return;  // c_reset builds the observations
    }

    if (env->catalogue_sync_steps > 0 && env->tick - env->last_sync_tick >= env->catalogue_sync_steps) cat_sync(env);

    compute_observations(env);
    set_was_my_target(env);
}

// Render helpers
// Diorama mode: all ECI km positions are scaled so Earth radius = 1.0 unit.
// This keeps everything inside Raylib's default clip planes (near=0.01, far=1000).
// Satellites/RSOs are drawn with exaggerated sizes for visibility.
#define RENDER_SCALE (1.0f / EARTH_RADIUS_KM)
// ECI(x,y,z) → Raylib Y-up (x, z, -y) scaled to diorama. We negate y→z so
// the ECI +x/+y plane maps to Raylib +x/−z, keeping right-hand orientation.
static inline Vector3 eci_to_rl(float ex, float ey, float ez) {
    return (Vector3){ ex * RENDER_SCALE, ez * RENDER_SCALE, -ey * RENDER_SCALE };
}

// Draw a wireframe cone from apex along direction with half-angle and length.
// Uses line segments to form a conical wireframe. Neon look on dark background.
static void draw_sensor_cone(Vector3 apex, float dir_x, float dir_y, float dir_z,
                              float half_angle, float length, int segments, Color col) {
    // Build a local frame: forward = dir, right and up perpendicular
    float fx = dir_x, fy = dir_y, fz = dir_z;

    // Pick an arbitrary non-parallel vector for cross product
    float ux, uy, uz;
    if (fabsf(fx) < 0.9f) { ux = 1; uy = 0; uz = 0; }
    else                   { ux = 0; uy = 1; uz = 0; }

    // right = normalize(forward × up_guess)
    float rx, ry, rz;
    vec3_cross(fx, fy, fz, ux, uy, uz, &rx, &ry, &rz);
    float rlen = vec3_len(rx, ry, rz);
    if (rlen < 1e-12f) return;
    rx /= rlen; ry /= rlen; rz /= rlen;

    // up = right × forward
    vec3_cross(rx, ry, rz, fx, fy, fz, &ux, &uy, &uz);
    float ulen = vec3_len(ux, uy, uz);
    if (ulen < 1e-12f) return;
    ux /= ulen; uy /= ulen; uz /= ulen;

    float cone_radius = length * tanf(half_angle);
    float tip_x = apex.x + fx * length;
    float tip_y = apex.y + fy * length;
    float tip_z = apex.z + fz * length;

    Vector3 prev_ring = {0};
    for (int i = 0; i <= segments; i++) {
        float theta = 2.0f * PI * (float)i / (float)segments;
        float ct = cosf(theta), st = sinf(theta);

        Vector3 ring_pt = {
            tip_x + cone_radius * (ct * rx + st * ux),
            tip_y + cone_radius * (ct * ry + st * uy),
            tip_z + cone_radius * (ct * rz + st * uz)
        };

        // Spoke line from apex to ring
        if (i % (segments / 4) == 0) {
            DrawLine3D(apex, ring_pt, col);
        }
        // Ring segment
        if (i > 0) {
            DrawLine3D(prev_ring, ring_pt, col);
        }
        prev_ring = ring_pt;
    }
}

// Translucent filled cone (triangle fan apex→ring). Both winding orders are
// emitted so the fill is visible regardless of backface culling / view side.
static void draw_sensor_cone_fill(Vector3 apex, float dir_x, float dir_y, float dir_z,
                                   float half_angle, float length, int segments, Color col) {
    float fx = dir_x, fy = dir_y, fz = dir_z;
    float ux, uy, uz;
    if (fabsf(fx) < 0.9f) { ux = 1; uy = 0; uz = 0; }
    else                   { ux = 0; uy = 1; uz = 0; }
    float rx, ry, rz;
    vec3_cross(fx, fy, fz, ux, uy, uz, &rx, &ry, &rz);
    float rlen = vec3_len(rx, ry, rz);
    if (rlen < 1e-12f) return;
    rx /= rlen; ry /= rlen; rz /= rlen;
    vec3_cross(rx, ry, rz, fx, fy, fz, &ux, &uy, &uz);

    float cone_radius = length * tanf(half_angle);
    Vector3 tip = { apex.x + fx * length, apex.y + fy * length, apex.z + fz * length };

    Vector3 prev = {0};
    for (int i = 0; i <= segments; i++) {
        float theta = 2.0f * PI * (float)i / (float)segments;
        float ct = cosf(theta), st = sinf(theta);
        Vector3 p = {
            tip.x + cone_radius * (ct * rx + st * ux),
            tip.y + cone_radius * (ct * ry + st * uy),
            tip.z + cone_radius * (ct * rz + st * uz)
        };
        if (i > 0) {
            DrawTriangle3D(apex, prev, p, col);
            DrawTriangle3D(apex, p, prev, col);
        }
        prev = p;
    }
}

// Faint full orbit ellipse from Keplerian elements (RAAN/omega in radians,
// already including any J2 secular drift at the current epoch).
static void draw_orbit_ring(float a, float e, float raan, float omega,
                             float cos_inc, float sin_inc, int segments, Color col) {
    float Px, Py, Pz, Qx, Qy, Qz;
    precompute_rotation_columns(raan, omega, cos_inc, sin_inc,
                                &Px, &Py, &Pz, &Qx, &Qy, &Qz);
    float p_semi = a * (1.0f - e * e);
    Vector3 prev = {0};
    for (int i = 0; i <= segments; i++) {
        float nu = 2.0f * PI * (float)i / (float)segments;
        float cn = cosf(nu), sn = sinf(nu);
        float r = p_semi / (1.0f + e * cn);
        float x = r * cn, y = r * sn;
        Vector3 pt = eci_to_rl(Px * x + Qx * y, Py * x + Qy * y, Pz * x + Qz * y);
        if (i > 0) DrawLine3D(prev, pt, col);
        prev = pt;
    }
}

// Render
void c_render(OrbitalEyes* env) {
    if (!env->client) {
        SetConfigFlags(FLAG_MSAA_4X_HINT);
        InitWindow(1920, 1080, "Orbital Eyes — SSA Sensor Scheduling");
        if (env->render_fps <= 0) env->render_fps = 60;
        SetTargetFPS(env->render_fps);
        env->client = (Client*)calloc(1, sizeof(Client));
        env->client->cam_yaw   = 45.0f;
        env->client->cam_pitch = 25.0f;
        env->client->cam_dist  = 3.5f;  // ~3.5 Earth radii from center
        env->client->camera = (Camera3D){
            .position   = (Vector3){0, 2.0f, 3.0f},
            .target     = (Vector3){0, 0, 0},
            .up         = (Vector3){0, 1, 0},
            .fovy       = 60.0f,
            .projection = CAMERA_PERSPECTIVE,
        };
        // Starfield: fixed points on a far sphere (inside clip planes), with a
        // deterministic LCG so the sky is identical every run.
        unsigned int seed = 0x9E3779B9u;
        for (int i = 0; i < OE_NUM_STARS; i++) {
            seed = seed * 1664525u + 1013904223u;
            float u = (float)(seed >> 8) / 16777216.0f;
            seed = seed * 1664525u + 1013904223u;
            float v = (float)(seed >> 8) / 16777216.0f;
            seed = seed * 1664525u + 1013904223u;
            float w = (float)(seed >> 8) / 16777216.0f;
            float z = 2.0f * u - 1.0f;
            float th = 2.0f * PI * v;
            float rr = sqrtf(fmaxf(0.0f, 1.0f - z * z));
            float R = 80.0f;
            env->client->stars[i] = (Vector3){R * rr * cosf(th), R * z, R * rr * sinf(th)};
            env->client->star_b[i] = (unsigned char)(60 + (int)(w * 160.0f));
        }
        env->client->last_tick = -1;
    }

    if (IsKeyDown(KEY_ESCAPE)) exit(0);

    // FPS control: = to increase, - to decrease (tap, not hold)
    if (IsKeyPressed(KEY_EQUAL) || IsKeyPressed(KEY_KP_ADD)) {
        env->render_fps = clampi(env->render_fps + 5, 1, 240);
        SetTargetFPS(env->render_fps);
    }
    if (IsKeyPressed(KEY_MINUS) || IsKeyPressed(KEY_KP_SUBTRACT)) {
        env->render_fps = clampi(env->render_fps - 5, 1, 240);
        SetTargetFPS(env->render_fps);
    }

    Client* cl = env->client;

    // Camera controls
    float cam_speed = 0.04f;
    if (IsKeyDown(KEY_W)) cl->camera.target.z -= cam_speed;
    if (IsKeyDown(KEY_S)) cl->camera.target.z += cam_speed;
    if (IsKeyDown(KEY_A)) cl->camera.target.x -= cam_speed;
    if (IsKeyDown(KEY_D)) cl->camera.target.x += cam_speed;
    if (IsKeyDown(KEY_UP))    cl->cam_pitch += 1.0f;
    if (IsKeyDown(KEY_DOWN))  cl->cam_pitch -= 1.0f;
    if (IsKeyDown(KEY_LEFT))  cl->cam_yaw   -= 1.0f;
    if (IsKeyDown(KEY_RIGHT)) cl->cam_yaw   += 1.0f;

    if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
        Vector2 delta = GetMouseDelta();
        cl->cam_yaw   -= delta.x * 0.3f;
        cl->cam_pitch += delta.y * 0.3f;
    }

    cl->cam_dist += GetMouseWheelMove() * -0.3f;
    if (cl->cam_dist < 1.5f)  cl->cam_dist = 1.5f;
    if (cl->cam_dist > 20.0f) cl->cam_dist = 20.0f;
    cl->cam_pitch = clampf(cl->cam_pitch, 5.0f, 89.0f);

    float yaw_rad  = cl->cam_yaw   * DEG2RAD;
    float pitch_rad = cl->cam_pitch * DEG2RAD;
    cl->camera.position.x = cl->camera.target.x + cl->cam_dist * cosf(pitch_rad) * sinf(yaw_rad);
    cl->camera.position.z = cl->camera.target.z + cl->cam_dist * cosf(pitch_rad) * cosf(yaw_rad);
    cl->camera.position.y = cl->camera.target.y + cl->cam_dist * sinf(pitch_rad);

    // Render-only sideways offset: shift the whole view so the orbit pivot
    // projects at ~65% of screen width, clearing the left HUD column.
    Camera3D view = cl->camera;
    {
        float fx = view.target.x - view.position.x;
        float fy = view.target.y - view.position.y;
        float fz = view.target.z - view.position.z;
        float rx, ry, rz;
        vec3_cross(fx, fy, fz, 0.0f, 1.0f, 0.0f, &rx, &ry, &rz);
        float rl = vec3_len(rx, ry, rz);
        if (rl > 1e-6f) {
            float aspect = (float)GetScreenWidth() / (float)GetScreenHeight();
            float s = 0.15f * 2.0f * tanf(view.fovy * 0.5f * DEG2RAD) * aspect * cl->cam_dist;
            rx /= rl; ry /= rl; rz /= rl;
            view.position.x -= rx * s; view.position.y -= ry * s; view.position.z -= rz * s;
            view.target.x   -= rx * s; view.target.y   -= ry * s; view.target.z   -= rz * s;
        }
    }

    BeginDrawing();
    ClearBackground((Color){4, 6, 14, 255});

    BeginMode3D(view);

    // Starfield backdrop
    for (int i = 0; i < OE_NUM_STARS; i++) {
        unsigned char b = cl->star_b[i];
        DrawPoint3D(cl->stars[i], (Color){b, b, (unsigned char)fminf(255, b + 30), 255});
    }

    // Earth: solid dark globe (real depth occlusion) + neon wireframe
    DrawSphereEx((Vector3){0, 0, 0}, 0.985f, 32, 32, (Color){5, 9, 22, 255});
    DrawSphereWires((Vector3){0, 0, 0}, 1.0f, 24, 24, (Color){20, 60, 130, 200});
    DrawSphereWires((Vector3){0, 0, 0}, 1.003f, 16, 16, (Color){30, 80, 160, 100});
    // Equator ring
    DrawCircle3D((Vector3){0, 0, 0}, 1.005f, (Vector3){1, 0, 0}, 90.0f,
                 (Color){40, 100, 180, 220});
    // Atmosphere rim: camera-facing glow rings just above the surface
    {
        Vector3 cp = view.position;
        float cp_len = sqrtf(cp.x*cp.x + cp.y*cp.y + cp.z*cp.z);
        if (cp_len > 1e-6f) {
            // DrawCircle3D rotates the XY-plane circle; align its normal (+z
            // after rotation) with the camera direction.
            Vector3 n = {cp.x / cp_len, cp.y / cp_len, cp.z / cp_len};
            Vector3 axis = {-n.y, n.x, 0.0f};  // z-hat × n
            float axis_len = sqrtf(axis.x*axis.x + axis.y*axis.y);
            float ang = acosf(clampf(n.z, -1.0f, 1.0f)) * RAD2DEG;
            if (axis_len < 1e-6f) { axis = (Vector3){1, 0, 0}; ang = (n.z > 0) ? 0.0f : 180.0f; }
            DrawCircle3D((Vector3){0, 0, 0}, 1.025f, axis, ang, (Color){60, 160, 255, 90});
            DrawCircle3D((Vector3){0, 0, 0}, 1.045f, axis, ang, (Color){40, 120, 220, 50});
            DrawCircle3D((Vector3){0, 0, 0}, 1.070f, axis, ang, (Color){25, 80, 180, 25});
        }
    }

    // Neon color palette (indexed by orbit_id for multi-orbit distinction)
    Color orbit_colors[] = {
        {0, 255, 200, 255},   // orbit 0: cyan-green (SSO default)
        {255, 100, 255, 255}, // orbit 1: magenta
        {255, 255, 0, 255},   // orbit 2: yellow
        {0, 200, 255, 255},   // orbit 3: sky blue
        {255, 150, 0, 255},   // orbit 4: orange
        {100, 255, 50, 255},  // orbit 5: lime green
        {180, 80, 255, 255},  // orbit 6: purple
        {0, 255, 120, 255},   // orbit 7: spring green
    };
    int nsc = 8;

    // Exaggerated visual sizes (in diorama units, 1 unit = 1 Earth radius)
    float sat_size  = 0.018f;  // satellite marker radius
    float rso_scale = (env->render_rso_scale > 0.0f) ? env->render_rso_scale : 1.0f;
    // Density adaptation: shrink RSO markers as the catalogue grows so dense
    // populations (e.g. 20k) read as a debris field instead of a solid shell.
    // Reference 2000 RSOs = baseline size; never enlarged below that.
    float density_f = sqrtf(2000.0f / (float)env->num_rso);
    density_f = clampf(density_f, 0.2f, 1.0f);
    float rso_size  = 0.008f * rso_scale * density_f;  // RSO marker base radius
    // Very large catalogues: draw RSOs as single points instead of wire spheres
    int rso_point_mode = (env->num_rso > 5000);
    float cone_len  = env->enable_range_mask
                        ? env->max_obs_range * RENDER_SCALE
                        : 0.5f;  // sensor FOV cone length = actual observation range

    // Pre-compute per-RSO visibility: can this RSO be seen by at least one
    // satellite (not earth-occluded, not out of range)? Ignores sensor pointing.
    int rso_visible_any[env->num_rso];
    for (int i = 0; i < env->num_rso; i++) {
        rso_visible_any[i] = 0;
        RSO* r = &env->rsos[i];
        for (int a = 0; a < env->num_agents && !rso_visible_any[i]; a++) {
            Satellite* s = &env->satellites[a];
            float dx = r->pos[0] - s->pos[0];
            float dy = r->pos[1] - s->pos[1];
            float dz = r->pos[2] - s->pos[2];
            float dist = vec3_len(dx, dy, dz);
            if (dist < 1e-6f) { rso_visible_any[i] = 1; continue; }
            if (env->enable_earth_mask && earth_occluded(s->pos, r->pos)) continue;
            if (env->enable_range_mask && dist > env->max_obs_range) continue;
            rso_visible_any[i] = 1;
        }
    }

    // Orbit rings: one faint neon ellipse per orbital plane
    {
        int drawn[64];
        int n_drawn = 0;
        for (int i = 0; i < env->num_agents && !env->ground_sensor; i++) {
            Satellite* s = &env->satellites[i];
            int seen = 0;
            for (int k = 0; k < n_drawn; k++) if (drawn[k] == s->orbit_id) { seen = 1; break; }
            if (seen || n_drawn >= 64) continue;
            drawn[n_drawn++] = s->orbit_id;
            Color rc = orbit_colors[s->orbit_id % nsc]; rc.a = 80;
            draw_orbit_ring(s->oe_a, s->oe_e, s->oe_raan, s->oe_omega,
                            s->oe_cos_inc, s->oe_sin_inc, 96, rc);
        }
    }

    // Satellites
    for (int i = 0; i < env->num_agents; i++) {
        Satellite* s = &env->satellites[i];
        Vector3 pos = eci_to_rl(s->pos[0], s->pos[1], s->pos[2]);
        Color col = orbit_colors[s->orbit_id % nsc];

        // Satellite body
        DrawSphereWires(pos, sat_size, 8, 8, col);
        // Glow halo
        Color glow = col; glow.a = 60;
        DrawSphereWires(pos, sat_size * 1.6f, 6, 6, glow);
        // Velocity tick (direction of motion along the orbit)
        {
            float vlen = vec3_len(s->vel[0], s->vel[1], s->vel[2]);
            if (vlen > 1e-6f) {
                Vector3 vd = eci_to_rl(s->vel[0], s->vel[1], s->vel[2]);
                float vl = sqrtf(vd.x*vd.x + vd.y*vd.y + vd.z*vd.z);
                if (vl > 1e-9f) {
                    Vector3 vtip = { pos.x + vd.x / vl * sat_size * 3.0f,
                                     pos.y + vd.y / vl * sat_size * 3.0f,
                                     pos.z + vd.z / vl * sat_size * 3.0f };
                    Color vcol = col; vcol.a = 140;
                    DrawLine3D(pos, vtip, vcol);
                }
            }
        }

        // Nadir line (satellite to Earth center)
        Color nadir_col = col; nadir_col.a = 50;
        DrawLine3D(pos, (Vector3){0, 0, 0}, nadir_col);

        // Sensor boresight direction (convert to Raylib frame, normalize only)
        Vector3 bore_dir = eci_to_rl(s->sensor_dir[0], s->sensor_dir[1], s->sensor_dir[2]);
        // eci_to_rl applies RENDER_SCALE so re-normalize the direction
        float bd_len = sqrtf(bore_dir.x*bore_dir.x + bore_dir.y*bore_dir.y + bore_dir.z*bore_dir.z);
        if (bd_len > 1e-9f) { bore_dir.x /= bd_len; bore_dir.y /= bd_len; bore_dir.z /= bd_len; }

        // Boresight line
        Vector3 bore_end = {
            pos.x + bore_dir.x * cone_len * 1.5f,
            pos.y + bore_dir.y * cone_len * 1.5f,
            pos.z + bore_dir.z * cone_len * 1.5f
        };
        DrawLine3D(pos, bore_end, col);

        // FOV cone (wireframe): soft outline, the translucent fill carries it
        Color cone_col = col; cone_col.a = 90;
        draw_sensor_cone(pos, bore_dir.x, bore_dir.y, bore_dir.z,
                         s->fov, cone_len, 32, cone_col);
    }

    // RSOs: dual-shell visualization
    // Outer shell = uncertainty level (cyan=low → magenta=high, continuous ramp)
    // Inner shell = visibility status (green=visible to ≥1 sat, gray=masked)
    // Camera-space basis for point-mode cross markers (billboarded dots).
    // NOTE: raylib's DrawPoint3D is a 0.1-unit line — far too long here.
    Vector3 cam_right, cam_up;
    {
        Vector3 fwd = { view.target.x - view.position.x,
                        view.target.y - view.position.y,
                        view.target.z - view.position.z };
        float fl = sqrtf(fwd.x*fwd.x + fwd.y*fwd.y + fwd.z*fwd.z);
        fwd.x /= fl; fwd.y /= fl; fwd.z /= fl;
        cam_right = (Vector3){ fwd.z, 0.0f, -fwd.x };  // fwd × world-up (y)
        float rl = sqrtf(cam_right.x*cam_right.x + cam_right.z*cam_right.z);
        if (rl < 1e-6f) { cam_right = (Vector3){1, 0, 0}; rl = 1.0f; }
        cam_right.x /= rl; cam_right.z /= rl;
        cam_up = (Vector3){ cam_right.y*fwd.z - cam_right.z*fwd.y,
                            cam_right.z*fwd.x - cam_right.x*fwd.z,
                            cam_right.x*fwd.y - cam_right.y*fwd.x };
    }
    for (int i = 0; i < env->num_rso; i++) {
        RSO* r = &env->rsos[i];
        float U = r->u_sum;

        // Outer shell: continuous cyan→magenta ramp, saturating at threshold
        float f = clampf(U / env->uncertainty_threshold, 0.0f, 1.0f);
        f = f * f;  // bias toward cyan so mid-range doesn't wash out pink
        Color outer_col = {
            (unsigned char)(255.0f * f),
            (unsigned char)(255.0f * (1.0f - f)),
            (unsigned char)(220.0f - 40.0f * f),
            200
        };

        // Inner shell: visibility binary
        //   Visible to ≥1 satellite → bright green
        //   Masked (earth-occluded / out-of-range) → dim gray-blue
        Color inner_col;
        if (rso_visible_any[i]) {
            inner_col = (Color){0, 255, 80, 255};   // neon green
        } else {
            inner_col = (Color){60, 60, 80, 140};   // dim gray-blue (clearly not magenta)
        }

        Vector3 pos = eci_to_rl(r->pos[0], r->pos[1], r->pos[2]);
        float sz = rso_size + r->size * 0.003f * rso_scale * density_f;

        // Override colors when actively being observed: orange
        if (r->num_agents_observing > 0) {
            outer_col = (Color){255, 160, 0, 255};   // bright orange
            inner_col = (Color){255, 200, 50, 255};   // warm yellow-orange
        }

        // Dense-catalogue mode: one tiny cross marker per RSO (uncertainty ramp
        // color, dimmed when masked); spheres + pulse only for observed objects.
        if (rso_point_mode) {
            if (r->num_agents_observing > 0) {
                DrawSphereWires(pos, sz * 1.6f, 5, 5, outer_col);
                DrawSphereWires(pos, sz * 2.4f, 4, 4, (Color){255, 180, 30, 120});
            } else {
                Color pc = outer_col;
                pc.a = rso_visible_any[i] ? 255 : 90;
                float h = sz;
                DrawLine3D((Vector3){pos.x - cam_right.x*h, pos.y - cam_right.y*h, pos.z - cam_right.z*h},
                           (Vector3){pos.x + cam_right.x*h, pos.y + cam_right.y*h, pos.z + cam_right.z*h}, pc);
                DrawLine3D((Vector3){pos.x - cam_up.x*h, pos.y - cam_up.y*h, pos.z - cam_up.z*h},
                           (Vector3){pos.x + cam_up.x*h, pos.y + cam_up.y*h, pos.z + cam_up.z*h}, pc);
            }
            continue;
        }

        // Motion trail: fading streak opposite the velocity vector
        {
            Vector3 vd = eci_to_rl(r->vel[0], r->vel[1], r->vel[2]);
            float vl = sqrtf(vd.x*vd.x + vd.y*vd.y + vd.z*vd.z);
            if (vl > 1e-9f) {
                // Hotter objects get longer tails; whole trail shrinks with density
                float trail_len = (0.06f + 0.06f * f) * density_f;
                Color t1 = outer_col; t1.a = 90;
                Color t2 = outer_col; t2.a = 25;
                Vector3 mid = { pos.x - vd.x / vl * trail_len * 0.5f,
                                pos.y - vd.y / vl * trail_len * 0.5f,
                                pos.z - vd.z / vl * trail_len * 0.5f };
                Vector3 tail = { pos.x - vd.x / vl * trail_len,
                                 pos.y - vd.y / vl * trail_len,
                                 pos.z - vd.z / vl * trail_len };
                DrawLine3D(pos, mid, t1);
                DrawLine3D(mid, tail, t2);
            }
        }

        // Outer wireframe (uncertainty / observed) — swells slightly with U
        DrawSphereWires(pos, sz * (1.6f + 0.8f * f), 6, 6, outer_col);
        // Inner wireframe (visibility / observed)
        DrawSphereWires(pos, sz, 5, 5, inner_col);

        // If actively being observed this step, add orange pulse
        if (r->num_agents_observing > 0) {
            DrawSphereWires(pos, sz * 2.2f, 4, 4, (Color){255, 180, 30, 120});
        }
    }

    // Target lines: satellite → selected RSO
    for (int i = 0; i < env->num_agents; i++) {
        Satellite* s = &env->satellites[i];
        if (s->last_action >= 0 && s->last_action < env->num_rso) {
            RSO* target = &env->rsos[s->last_action];
            Vector3 sp = eci_to_rl(s->pos[0], s->pos[1], s->pos[2]);
            Vector3 rp = eci_to_rl(target->pos[0], target->pos[1], target->pos[2]);
            if (s->observed_any && target->num_agents_observing > 0) {
                // Observation succeeded this step: hot photon-link
                DrawLine3D(sp, rp, (Color){255, 200, 60, 230});
            } else {
                Color link_col = orbit_colors[s->orbit_id % nsc]; link_col.a = 100;
                DrawLine3D(sp, rp, link_col);
            }
        }
    }

    // Translucent FOV cone fills (drawn last so they blend over the scene)
    for (int i = 0; i < env->num_agents; i++) {
        Satellite* s = &env->satellites[i];
        Vector3 pos = eci_to_rl(s->pos[0], s->pos[1], s->pos[2]);
        Vector3 bore_dir = eci_to_rl(s->sensor_dir[0], s->sensor_dir[1], s->sensor_dir[2]);
        float bd_len = sqrtf(bore_dir.x*bore_dir.x + bore_dir.y*bore_dir.y + bore_dir.z*bore_dir.z);
        if (bd_len < 1e-9f) continue;
        bore_dir.x /= bd_len; bore_dir.y /= bd_len; bore_dir.z /= bd_len;
        Color fill = orbit_colors[s->orbit_id % nsc];
        fill.a = s->observed_any ? 48 : 24;  // brighter beam on a successful obs
        draw_sensor_cone_fill(pos, bore_dir.x, bore_dir.y, bore_dir.z,
                              s->fov, cone_len, 32, fill);
    }

    EndMode3D();

    // Satellite labels (screen-space, only when in front of the camera)
    {
        Vector3 cam_fwd = {
            view.target.x - view.position.x,
            view.target.y - view.position.y,
            view.target.z - view.position.z
        };
        for (int i = 0; i < env->num_agents; i++) {
            Satellite* s = &env->satellites[i];
            Vector3 pos = eci_to_rl(s->pos[0], s->pos[1], s->pos[2]);
            Vector3 rel = { pos.x - view.position.x,
                            pos.y - view.position.y,
                            pos.z - view.position.z };
            if (rel.x * cam_fwd.x + rel.y * cam_fwd.y + rel.z * cam_fwd.z <= 0.0f)
                continue;  // behind camera
            Vector2 sp = GetWorldToScreen(pos, view);
            if (sp.x < -50 || sp.x > GetScreenWidth() + 50 ||
                sp.y < -50 || sp.y > GetScreenHeight() + 50) continue;
            Color lc = orbit_colors[s->orbit_id % nsc]; lc.a = 220;
            char lbl[16];
            snprintf(lbl, sizeof(lbl), "S%d", i);
            DrawText(lbl, (int)sp.x + 10, (int)sp.y - 18, 14, lc);
        }
    }

    // HUD left 30% column: stats (top half) + U(t) (bottom half)
    int sw = GetScreenWidth(), sh = GetScreenHeight();
    Color txt = {200, 220, 240, 255};
    Color panel_bg   = {0, 0, 0, 170};
    Color panel_edge = {0, 255, 200, 60};
    Color label_col  = {140, 160, 180, 220};
    char buf[256];

    float mean_U = 0.0f, max_U = 0.0f;
    int above_thresh = 0, total_obs = 0, total_visible = 0;
    for (int i = 0; i < env->num_rso; i++) {
        float U = env->rsos[i].u_sum;
        mean_U += U;
        if (U > max_U) max_U = U;
        if (U > env->uncertainty_threshold) above_thresh++;
        if (env->rsos[i].num_agents_observing > 0) total_obs++;
        if (rso_visible_any[i]) total_visible++;
    }
    mean_U /= (float)env->num_rso;
    float frac_above = (float)above_thresh / (float)env->num_rso;

    int m = 16;                         // outer margin
    int col_w = (int)(0.30f * sw);      // HUD column width
    int pw_panel = col_w - 2 * m;

    // Top-left half: mission stats
    {
        int hx = m, hy = m, hh = sh / 2 - 2 * m;
        DrawRectangle(hx, hy, pw_panel, hh, panel_bg);
        DrawRectangleLines(hx, hy, pw_panel, hh, panel_edge);
        int x = hx + 22, y = hy + 20, row = 44;

        DrawText("MISSION", x, y, 26, label_col); y += row;

        snprintf(buf, sizeof(buf), "Sensors  %d    Orbits  %d", env->num_agents, env->num_orbits);
        DrawText(buf, x, y, 26, (Color){0, 255, 200, 255}); y += row;
        snprintf(buf, sizeof(buf), "RSOs  %d    Top-K  %d", env->num_rso, env->rso_top_k);
        DrawText(buf, x, y, 26, (Color){0, 255, 200, 255}); y += row + 10;

        snprintf(buf, sizeof(buf), "Mean U      %.2f km", mean_U);
        DrawText(buf, x, y, 26, (Color){100, 220, 255, 255}); y += row;
        snprintf(buf, sizeof(buf), "Max U       %.2f km", max_U);
        DrawText(buf, x, y, 26, (Color){100, 220, 255, 255}); y += row;
        snprintf(buf, sizeof(buf), "Above thr.  %d  (%.0f%%)", above_thresh, frac_above * 100.0f);
        DrawText(buf, x, y, 26,
                 frac_above > 0.5f ? (Color){255, 80, 180, 255} : (Color){0, 255, 180, 255}); y += row;
        snprintf(buf, sizeof(buf), "Observed    %d RSOs", total_obs);
        DrawText(buf, x, y, 26, (Color){255, 160, 0, 255}); y += row;
        snprintf(buf, sizeof(buf), "Visible     %d / %d", total_visible, env->num_rso);
        DrawText(buf, x, y, 26, (Color){0, 255, 80, 255}); y += row + 10;

        // Legend
        DrawRectangle(x, y + 4, 18, 18, (Color){0, 255, 220, 255});
        DrawText("Low U", x + 26, y, 22, label_col);
        DrawRectangle(x + 150, y + 4, 18, 18, (Color){255, 0, 180, 255});
        DrawText("High U", x + 176, y, 22, label_col);
        DrawRectangle(x + 310, y + 4, 18, 18, (Color){255, 160, 0, 255});
        DrawText("Observed", x + 336, y, 22, label_col); y += row;

        DrawText("RMB orbit | Scroll zoom | WASD pan | ESC quit",
                 x, hy + hh - 34, 18, (Color){100, 100, 120, 180});
    }

    // Bottom-left half: U(t) evolution
    // Record one sample per env step (render may run more often than step)
    if (env->tick != cl->last_tick) {
        cl->last_tick = env->tick;
        if (env->tick == 0) { cl->u_hist_len = 0; cl->u_hist_head = 0; }
        cl->u_hist[cl->u_hist_head] = mean_U;
        cl->u_hist_head = (cl->u_hist_head + 1) % OE_UHIST_LEN;
        if (cl->u_hist_len < OE_UHIST_LEN) cl->u_hist_len++;
    }
    if (cl->u_hist_len >= 2) {
        int gx = m, gy = sh / 2 + m, gh = sh / 2 - 2 * m;
        DrawRectangle(gx, gy, pw_panel, gh, panel_bg);
        DrawRectangleLines(gx, gy, pw_panel, gh, panel_edge);
        DrawText("MEAN UNCERTAINTY  U(t)", gx + 22, gy + 18, 26, label_col);
        snprintf(buf, sizeof(buf), "%.2f km", mean_U);
        DrawText(buf, gx + pw_panel - 22 - MeasureText(buf, 40), gy + 54, 40,
                 (Color){100, 220, 255, 255});

        float u_max = env->uncertainty_threshold;
        for (int k = 0; k < cl->u_hist_len; k++) {
            int idx = (cl->u_hist_head - cl->u_hist_len + k + OE_UHIST_LEN) % OE_UHIST_LEN;
            if (cl->u_hist[idx] > u_max) u_max = cl->u_hist[idx];
        }
        int px = gx + 22, py = gy + 110, pw = pw_panel - 44, ph = gh - 160;
        // Scale history over the episode length so the curve fills as time passes
        int span = env->max_steps > 0 ? env->max_steps : OE_UHIST_LEN;
        if (span > OE_UHIST_LEN) span = OE_UHIST_LEN;
        if (span < cl->u_hist_len) span = cl->u_hist_len;
        // Plot frame + threshold reference
        DrawRectangleLines(px, py, pw, ph, (Color){60, 80, 100, 120});
        int ty = py + ph - (int)((env->uncertainty_threshold / u_max) * (float)ph);
        DrawLine(px, ty, px + pw, ty, (Color){255, 0, 180, 110});
        DrawText("threshold", px + pw - MeasureText("threshold", 20) - 6,
                 ty - 26 > py ? ty - 26 : ty + 6, 20, (Color){255, 0, 180, 160});
        // History polyline, colored by level vs threshold
        int prev_x = 0, prev_y = 0;
        for (int k = 0; k < cl->u_hist_len; k++) {
            int idx = (cl->u_hist_head - cl->u_hist_len + k + OE_UHIST_LEN) % OE_UHIST_LEN;
            float v = cl->u_hist[idx];
            int x = px + (int)((float)k / (float)(span - 1) * (float)pw);
            int y = py + ph - (int)(clampf(v / u_max, 0.0f, 1.0f) * (float)ph);
            if (k > 0) {
                Color lc = (v > env->uncertainty_threshold)
                    ? (Color){255, 60, 200, 255} : (Color){0, 255, 200, 255};
                DrawLine(prev_x, prev_y, x, y, lc);
                DrawLine(prev_x, prev_y + 1, x, y + 1, lc);  // 2px for readability
            }
            prev_x = x; prev_y = y;
        }
        // Axis extremes
        snprintf(buf, sizeof(buf), "%.0f km", u_max);
        DrawText(buf, px + 6, py + 6, 20, label_col);
        DrawText("0", px + 6, py + ph - 26, 20, label_col);
        int tmin = (int)(env->max_steps * env->dt) / 60;
        snprintf(buf, sizeof(buf), "t = %d min", tmin);
        DrawText(buf, px + pw - MeasureText(buf, 20) - 6, py + ph - 26, 20, label_col);
    }

    // Top-right: step + sim clock
    {
        int tsec = (int)env->epoch_time;
        int days = tsec / 86400, hrs = (tsec / 3600) % 24;
        int mins = (tsec / 60) % 60, secs = tsec % 60;
        int cw = 460, ch = 116, cx = sw - cw - m, cy = m;
        DrawRectangle(cx, cy, cw, ch, panel_bg);
        DrawRectangleLines(cx, cy, cw, ch, panel_edge);
        snprintf(buf, sizeof(buf), "STEP  %d / %d", env->tick, env->max_steps);
        DrawText(buf, cx + cw - 22 - MeasureText(buf, 26), cy + 16, 26, txt);
        snprintf(buf, sizeof(buf), "T+ %dd %02d:%02d:%02d", days, hrs, mins, secs);
        DrawText(buf, cx + cw - 22 - MeasureText(buf, 36), cy + 58, 36, (Color){0, 255, 200, 255});
    }

    EndDrawing();
}

// Close
void c_close(OrbitalEyes* env) {
    if (env->client) {
        CloseWindow();
        free(env->client);
        env->client = NULL;
    }
    free(env->satellites);
    free(env->rsos);
    free(env->steps_since_observed);
    free(env->top_k_indices);
    free(env->priority_sort_indices);
    free(env->priority_sort_values);
    free(env->topk_out_indices);
    free(env->topk_out_values);
    free(env->base_priority);
    free(env->reachable_flags);
    free(env->rso_geom);
    free(env->rso_hw);
    free(env->cat_seen);
    free(env->cat_P);
    free(env->cat_d);
    free(env->cat_age);
    free(env->cat_miss);
    free(env->cat_own_miss);
    free(env->cat_save);
    free(env->cat_geom_save);
    free(env->cat_swapped);
    free(env->alert_onset);
    free(env->alert_end);
    free(env->alert_cone);
    free(env->alert_msg_tick);
    free(env->alert_msg);
}
