/*
 * Phase I simulator: one ground sensor keeps a small catalogue of LEO objects up to date.
 *
 * The sensor sits at a fixed site on a non-rotating Earth and points its telescope at the true position of the
 * object it selects, slewing at a limited rate. An object inside the field of view, above the horizon and within
 * range gives a position measurement whose noise grows as the geometric quality (range, off-boresight angle, size)
 * drops. Every object carries a 6x6 covariance propagated each step under two-body gravity; the reported
 * uncertainties are its RTN position sigmas. Action k selects candidate slot k (slot k is always object k), action
 * K holds the current pointing.
 *
 * Observation of one sensor: [ego (12) | teammates (N-1) x 7 | candidates K x 19].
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

// Observation token sizes
#define SELF_OBS_SIZE     12
#define OTHER_AGENT_SIZE   7
#define RSO_TOKEN_SIZE    19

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

// Ground sensor
typedef struct {
    float pos[3];           // ECI position (km)
    float vel[3];           // ECI velocity (km/s), zero at a fixed site
    float sensor_dir[3];    // unit boresight
    float fov;              // half-cone angle (radians)
    float max_slew_rate;    // rad/s
    int last_action;        // object selected at the last step, -1 when holding
    int last_action_idx;    // slot of the last action, K for hold
    int observed_any;       // 1 if this sensor measured an object at the last step
} Satellite;

// Catalogue object. u_r, u_t, u_n and sigma_vel are the RTN sigmas of the covariance P, refreshed every step.
typedef struct {
    float pos[3];           // ECI position (km)
    float vel[3];           // ECI velocity (km/s)
    float u_r, u_t, u_n;    // RTN position sigmas (km)
    float sigma_vel;        // velocity sigma (km/s)
    float u_sum;            // u_r + u_t + u_n
    float age;              // time since the last measurement (s)
    float size;             // cross-section (m), enters the measurement quality
    int num_agents_observing; // sensors that measured it at the last step
    float P[36];            // 6x6 ECI covariance of [r, v], row-major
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
    float mean_step_reward;
    float final_u_ratio;
    float u_ref;
    float catalogue_badness;
    float tail_badness;
    float initial_mean_uncertainty;
    float initial_max_uncertainty;
    float initial_fraction_above_threshold;
    float initial_catalogue_badness;
    float time_avg_uncertainty;  // catalogue mean U averaged over the episode
    float n;
} Log;

// Rendering client
typedef struct {
    Camera3D camera;
    float cam_yaw;
    float cam_pitch;
    float cam_dist;
} Client;

typedef struct {
    Log log;                    // must be first
    float* observations;
    int* actions;
    float* rewards;
    unsigned char* terminals;

    Satellite* satellites;
    RSO* rsos;

    int* steps_since_observed;  // [agent * num_rso + rso], -1 = never
    int* top_k_indices;         // [agent * rso_top_k + k] = object behind slot k, -1 = empty
    float* sort_buffer;         // scratch for the tail terms, num_rso
    int* reachable_flags;       // per object: not blocked by the Earth and within range (reused per sensor)
    float* shortlist_score;     // per object: expected gain per unit time of the shortlist (reused per sensor)
    float* reduction_buffer;    // [num_rso * 3]: alpha_{r,t,n} * quality summed over the sensors

    // Core
    int num_agents;
    int num_rso;
    int max_steps;
    float dt;
    int rso_top_k;
    float ground_lat_deg;
    float ground_lon_deg;
    float ground_alt_km;

    // Sensor
    float fov_deg;          // FOV half-angle (degrees)
    float max_slew_rate_deg; // deg/s

    // Object population bounds
    float rso_a_min, rso_a_max;
    float rso_e_min, rso_e_max;
    float rso_inc_min, rso_inc_max;
    float rso_raan_min, rso_raan_max;
    float rso_omega_min, rso_omega_max;
    float rso_size_min, rso_size_max;

    // Uncertainty: growth of the initial catalogue sigmas over their initial age, measurement weights and floors
    float growth_a_r, growth_a_t, growth_a_n;   // km/s
    float growth_b_r, growth_b_t, growth_b_n;   // km/s^2
    float alpha_r, alpha_t, alpha_n;            // reduction weights, alpha_r also sets the effective quality
    float u_min_r, u_min_t, u_min_n;            // km
    float vel_u_min;                            // km/s
    float ekf_sigma_a;      // process-noise acceleration std (km/s^2)
    float ekf_meas_sigma;   // position measurement std at quality 1 (km)
    float ekf_sigma_max;    // cap on each RTN position sigma (km, 1e-3 of it on velocity); 0 = none

    // Initial catalogue, each object sampled uniformly in [min, max]
    float u_init_r, u_init_t, u_init_n;
    float u_init_r_max, u_init_t_max, u_init_n_max;
    float sigma_vel_init, sigma_vel_init_max;
    float age_init, age_init_max;

    // Measurement quality: weighted range, off-boresight and size factors
    float quality_dist_weight;
    float quality_angle_weight;
    float quality_size_weight;
    float max_obs_range;    // km

    int enable_earth_mask;
    int enable_range_mask;
    int shortlist;          // 0 = candidate slot k is object k (training); 1 = the K reachable objects with the largest
                            // expected gain per unit time, best first (zero-shot tests with more than K objects)

    // Reward: change and level of a tail-aware catalogue badness, plus bounded bonuses for low max and mean U
    float reward_u_ref;     // reference mean U for the log; 0 = initial mean
    float reward_mean_target;
    float reward_tail_target;
    float reward_max_target;
    float reward_fine_max_start;
    float reward_fine_max_target;
    float reward_fine_max_temperature;
    float reward_fine_max_weight;
    float reward_fine_bonus_scale;
    float reward_fine_mean_start;
    float reward_fine_mean_bonus_scale;
    float reward_clip_min;  // 0 = no clip
    float reward_clip_max;  // 0 = no clip
    float reward_mean_weight;
    float reward_tail_weight;
    float reward_max_weight;
    float reward_threshold_weight;
    float reward_tail_frac;
    float reward_delta_scale;
    float reward_level_scale;
    float uncertainty_threshold;

    // Filled by compute_precision_badness for the bonuses
    float precision_mean_uncertainty;
    float precision_max_uncertainty;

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
    float U_ref;
    float episode_return_accum;       // current episode return, not cleared by vec_log
    float total_observations_accum;   // current episode measurements, not cleared by vec_log
    float badness_prev;
    float badness_initial;
    float initial_mean_uncertainty;
    float initial_max_uncertainty;
    float initial_fraction_above_threshold;

    // Rendering
    Client* client;
    float render_rso_scale; // object marker size multiplier
    int render_fps;         // adjustable at runtime with +/-
} OrbitalEyesSandbox;

// Covariance filter. State [r, v] in ECI, two-body dynamics, white-noise acceleration process noise
// Q = sigma_a^2 [dt^3/3 I, dt^2/2 I; dt^2/2 I, dt I]. Every step the whole catalogue is predicted with a fixed-dt
// second-order transition; a measured object then gets a Joseph-form position update with
// sigma = ekf_meas_sigma / quality. Float32 throughout.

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

// Joseph-form covariance update for position-only measurement.
//   H = [I3 | 0],  R = sigma_meas^2 * I3,  K = P[:,0:3] (P[0:3,0:3] + R)^-1.
static inline void ekf_update_position(float P[36], float sigma_meas) {
    float sm2 = sigma_meas * sigma_meas;
    float S0 = P[0 * 6 + 0] + sm2, S1 = P[0 * 6 + 1],       S2 = P[0 * 6 + 2];
    float S3 = P[1 * 6 + 0],       S4 = P[1 * 6 + 1] + sm2, S5 = P[1 * 6 + 2];
    float S6 = P[2 * 6 + 0],       S7 = P[2 * 6 + 1],       S8 = P[2 * 6 + 2] + sm2;
    float det = S0 * (S4 * S8 - S5 * S7)
              - S1 * (S3 * S8 - S5 * S6)
              + S2 * (S3 * S7 - S4 * S6);
    if (fabsf(det) < 1e-20f) return;
    float idet = 1.0f / det;
    float Si[9];
    Si[0] = (S4 * S8 - S5 * S7) * idet;
    Si[1] = (S2 * S7 - S1 * S8) * idet;
    Si[2] = (S1 * S5 - S2 * S4) * idet;
    Si[3] = (S5 * S6 - S3 * S8) * idet;
    Si[4] = (S0 * S8 - S2 * S6) * idet;
    Si[5] = (S2 * S3 - S0 * S5) * idet;
    Si[6] = (S3 * S7 - S4 * S6) * idet;
    Si[7] = (S1 * S6 - S0 * S7) * idet;
    Si[8] = (S0 * S4 - S1 * S3) * idet;
    float K[18];
    for (int i = 0; i < 6; i++) {
        float p0 = P[i * 6 + 0], p1 = P[i * 6 + 1], p2 = P[i * 6 + 2];
        K[i * 3 + 0] = p0 * Si[0] + p1 * Si[3] + p2 * Si[6];
        K[i * 3 + 1] = p0 * Si[1] + p1 * Si[4] + p2 * Si[7];
        K[i * 3 + 2] = p0 * Si[2] + p1 * Si[5] + p2 * Si[8];
    }
    float M[36];
    mat6_identity(M);
    for (int i = 0; i < 6; i++) {
        M[i * 6 + 0] -= K[i * 3 + 0];
        M[i * 6 + 1] -= K[i * 3 + 1];
        M[i * 6 + 2] -= K[i * 3 + 2];
    }
    float MP[36], newP[36];
    mat6_mul(M, P, MP);
    mat6_mul_bt(MP, M, newP);
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            float s = K[i * 3 + 0] * K[j * 3 + 0]
                    + K[i * 3 + 1] * K[j * 3 + 1]
                    + K[i * 3 + 2] * K[j * 3 + 2];
            newP[i * 6 + j] += sm2 * s;
        }
    }
    mat6_copy(newP, P);
    mat6_symmetrize(P);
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

// RTN sigmas of an object from its covariance, with floors and the optional cap
static inline void ekf_sync_rso_uncertainty(RSO* r, const OrbitalEyesSandbox* env) {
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
}

static int calc_obs_size(int num_agents, int rso_top_k) {
    return SELF_OBS_SIZE + OTHER_AGENT_SIZE * (num_agents - 1)
           + RSO_TOKEN_SIZE * rso_top_k;
}

// Allocation, after the configuration is read
void init(OrbitalEyesSandbox* env) {
    env->satellites = (Satellite*)calloc(env->num_agents, sizeof(Satellite));
    env->rsos = (RSO*)calloc(env->num_rso, sizeof(RSO));
    env->steps_since_observed = (int*)calloc(
        env->num_agents * env->num_rso, sizeof(int));
    env->top_k_indices = (int*)calloc(
        env->num_agents * env->rso_top_k, sizeof(int));
    env->sort_buffer = (float*)calloc(env->num_rso, sizeof(float));
    env->reachable_flags = (int*)calloc(env->num_rso, sizeof(int));
    env->shortlist_score = (float*)calloc(env->num_rso, sizeof(float));
    env->reduction_buffer = (float*)calloc(env->num_rso * 3, sizeof(float));

    env->obs_size = calc_obs_size(env->num_agents, env->rso_top_k);

    env->self_obs_offset = 0;
    env->agents_obs_offset = SELF_OBS_SIZE;
    env->rso_obs_offset = SELF_OBS_SIZE + OTHER_AGENT_SIZE * (env->num_agents - 1);

    float fov_rad = env->fov_deg * DEG2RAD;
    float slew_rad = env->max_slew_rate_deg * DEG2RAD;
    for (int i = 0; i < env->num_agents; i++) {
        env->satellites[i].fov = fov_rad;
        env->satellites[i].max_slew_rate = slew_rad;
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

// Measurement quality in [0, 1]: weighted range, off-boresight and size factors
static float compute_obs_quality(
    OrbitalEyesSandbox* env, const float* sat_pos, const float* sat_dir,
    const float* rso_pos, float rso_size)
{
    float dx = rso_pos[0] - sat_pos[0];
    float dy = rso_pos[1] - sat_pos[1];
    float dz = rso_pos[2] - sat_pos[2];
    float dist = vec3_len(dx, dy, dz);
    if (dist < 1e-6f) return 1.0f;

    // Distance factor: linearly decreasing with distance
    float dist_factor = 1.0f - clampf(dist / env->max_obs_range, 0.0f, 1.0f);

    // Angle factor: cosine of off-boresight angle
    float dot = (dx * sat_dir[0] + dy * sat_dir[1] + dz * sat_dir[2]) / dist;
    float angle_factor = clampf(dot, 0.0f, 1.0f);

    // Size factor: larger objects are easier to observe
    float size_factor = clampf(rso_size, 0.1f, 10.0f) / 10.0f;

    float quality = env->quality_dist_weight * dist_factor
                  + env->quality_angle_weight * angle_factor
                  + env->quality_size_weight * size_factor;

    float total_weight = env->quality_dist_weight + env->quality_angle_weight
                       + env->quality_size_weight;
    if (total_weight > 0.0f) quality /= total_weight;

    return clampf(quality, 0.0f, 1.0f);
}

// Candidate features: the drop of u_r + u_t + u_n one measurement would give with the boresight on the object, and
// the time to bring the object into the field of view at the maximum slew rate (object motion ignored)
static inline void candidate_physics(OrbitalEyesSandbox* env, const Satellite* sat, const RSO* rso,
                                     float* eig, float* t_acq) {
    float d[3] = {rso->pos[0] - sat->pos[0], rso->pos[1] - sat->pos[1], rso->pos[2] - sat->pos[2]};
    float dist = sqrtf(fmaxf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2], 1e-12f));
    float c = clampf((d[0] * sat->sensor_dir[0] + d[1] * sat->sensor_dir[1] + d[2] * sat->sensor_dir[2]) / dist, -1.0f, 1.0f);
    *t_acq = fmaxf(acosf(c) - sat->fov, 0.0f) / fmaxf(sat->max_slew_rate, 1e-9f);
    float on_target[3] = {d[0] / dist, d[1] / dist, d[2] / dist};
    float q = compute_obs_quality(env, sat->pos, on_target, rso->pos, rso->size);
    float n = env->ekf_meas_sigma / fmaxf(q, 0.05f);
    float s3[3] = {rso->u_r, rso->u_t, rso->u_n};
    float e = 0.0f;
    for (int i = 0; i < 3; i++) e += s3[i] - s3[i] * n / sqrtf(s3[i] * s3[i] + n * n + 1e-12f);
    *eig = e;
}

// Log-scaled catalogue badness against the custody threshold, reported in the episode log
static float compute_catalogue_badness(OrbitalEyesSandbox* env, float* out_tail_badness) {
    float target = env->uncertainty_threshold;
    if (target <= 1e-6f) target = env->U_ref;
    if (target <= 1e-6f) target = 1.0f;

    float sum_badness = 0.0f;
    int above_threshold = 0;
    for (int i = 0; i < env->num_rso; i++) {
        float U = env->rsos[i].u_sum;
        float x = fmaxf(U / target, 0.0f);
        float b = log1pf(x);
        env->sort_buffer[i] = b;
        sum_badness += b;
        if (x > 1.0f) above_threshold++;
    }

    // Sort descending for the worst-tail term. num_rso is small in these envs.
    for (int i = 1; i < env->num_rso; i++) {
        float key = env->sort_buffer[i];
        int j = i - 1;
        while (j >= 0 && env->sort_buffer[j] < key) {
            env->sort_buffer[j + 1] = env->sort_buffer[j];
            j--;
        }
        env->sort_buffer[j + 1] = key;
    }

    int tail_n = (int)ceilf(env->reward_tail_frac * (float)env->num_rso);
    if (tail_n < 1) tail_n = 1;
    if (tail_n > env->num_rso) tail_n = env->num_rso;

    float tail_sum = 0.0f;
    for (int i = 0; i < tail_n; i++) tail_sum += env->sort_buffer[i];

    float mean_badness = sum_badness / (float)env->num_rso;
    float tail_badness = tail_sum / (float)tail_n;
    float frac_above = (float)above_threshold / (float)env->num_rso;

    if (out_tail_badness) *out_tail_badness = tail_badness;

    return env->reward_mean_weight * mean_badness
         + env->reward_tail_weight * tail_badness
         + env->reward_threshold_weight * frac_above;
}

// Reward badness: log terms of the mean, top-tail and maximum U against fixed targets, plus a sigmoid around the
// fine max-U target
static float compute_precision_badness(OrbitalEyesSandbox* env) {
    float sum_U = 0.0f;
    float max_U = 0.0f;

    for (int i = 0; i < env->num_rso; i++) {
        float U = fmaxf(env->rsos[i].u_sum, 0.0f);
        sum_U += U;
        if (U > max_U) max_U = U;
        env->sort_buffer[i] = U;
    }

    // Sort descending so the top tail is a stable p90-style population term.
    for (int i = 1; i < env->num_rso; i++) {
        float key = env->sort_buffer[i];
        int j = i - 1;
        while (j >= 0 && env->sort_buffer[j] < key) {
            env->sort_buffer[j + 1] = env->sort_buffer[j];
            j--;
        }
        env->sort_buffer[j + 1] = key;
    }

    int tail_n = (int)ceilf(env->reward_tail_frac * (float)env->num_rso);
    if (tail_n < 1) tail_n = 1;
    if (tail_n > env->num_rso) tail_n = env->num_rso;

    float tail_sum = 0.0f;
    for (int i = 0; i < tail_n; i++) {
        tail_sum += env->sort_buffer[i];
    }

    float mean_U = sum_U / (float)env->num_rso;
    float tail_U = tail_sum / (float)tail_n;
    env->precision_mean_uncertainty = mean_U;
    env->precision_max_uncertainty = max_U;
    float mean_target = fmaxf(env->reward_mean_target, 1e-6f);
    float tail_target = fmaxf(env->reward_tail_target, 1e-6f);
    float max_target = fmaxf(env->reward_max_target, 1e-6f);

    float max_ratio = max_U / max_target;
    // Preserve the original log reward and add only a gentle excess penalty
    // above the target, so one neglected RSO gets extra attention without
    // changing the reward landscape in the normal operating range.
    float max_badness = log1pf(max_ratio)
                      + 0.25f * fmaxf(max_ratio - 1.0f, 0.0f);

    // Add a bounded, smooth signal around the difficult fine regime. This
    // term is saturated for very large max-U values, then becomes informative
    // as the worst RSO crosses the configured fine target and improves below
    // it. The existing log/max terms still provide the coarse-to-fine signal.
    float fine_target = fmaxf(env->reward_fine_max_target, 1e-6f);
    float fine_temperature = fmaxf(env->reward_fine_max_temperature, 1e-3f);
    float fine_x = clampf((max_U - fine_target) / fine_temperature, -20.0f, 20.0f);
    float fine_badness = 1.0f / (1.0f + expf(-fine_x));

    return env->reward_mean_weight * log1pf(mean_U / mean_target)
         + env->reward_tail_weight * log1pf(tail_U / tail_target)
         + env->reward_max_weight * max_badness
         + env->reward_fine_max_weight * fine_badness;
}

static float precision_goal_badness(OrbitalEyesSandbox* env) {
    // At each configured target, every log1p(U / target) term equals log(2).
    // The sigmoid fine-regime term is centered at 0.5 when max-U equals its
    // transition target, so the level reward is neutral at that boundary.
    float weight_sum = env->reward_mean_weight
                     + env->reward_tail_weight
                     + env->reward_max_weight;
    return fmaxf(weight_sum, 1e-6f) * logf(2.0f)
         + env->reward_fine_max_weight * 0.5f;
}

// Bounded staged score for the difficult max-U margin. It starts at a
// configured onset, then grows more strongly below the fine threshold.
static float compute_fine_max_score(OrbitalEyesSandbox* env) {
    float mid = fmaxf(env->reward_fine_max_target,
                      env->reward_max_target + 1e-3f);
    float start = fmaxf(env->reward_fine_max_start, mid + 1e-3f);
    float final_target = fmaxf(env->reward_max_target, 1e-6f);

    float max_U = env->precision_max_uncertainty;

    float x_coarse = clampf((start - max_U) / (start - mid), 0.0f, 1.0f);
    float x_fine = clampf((mid - max_U) / (mid - final_target), 0.0f, 1.0f);
    // The square-root ramp gives a useful signal immediately below the
    // plateau onset, while the smoothstep keeps the final region bounded.
    float coarse = sqrtf(x_coarse);
    float fine = x_fine * x_fine * (3.0f - 2.0f * x_fine);

    return 0.35f * coarse + 0.65f * fine;
}

static float compute_fine_mean_score(OrbitalEyesSandbox* env) {
    float target = fmaxf(env->reward_mean_target, 1e-6f);
    float start = fmaxf(env->reward_fine_mean_start, target + 1e-3f);
    float mean_U = env->precision_mean_uncertainty;
    float x = clampf((start - mean_U) / (start - target), 0.0f, 1.0f);
    return sqrtf(x);
}

static void compute_observations(OrbitalEyesSandbox* env);
static void set_was_my_target(OrbitalEyesSandbox* env);

// Position of the site, and optionally the boresight reset to the zenith
static void set_ground_sensor_state(OrbitalEyesSandbox* env, Satellite* s, int reset_pointing) {
    float lat = env->ground_lat_deg * DEG2RAD;
    float lon = env->ground_lon_deg * DEG2RAD;
    float radius = EARTH_RADIUS_KM + env->ground_alt_km;
    float cos_lat = cosf(lat);
    float ux = cos_lat * cosf(lon);
    float uy = cos_lat * sinf(lon);
    float uz = sinf(lat);

    s->pos[0] = radius * ux;
    s->pos[1] = radius * uy;
    s->pos[2] = radius * uz;
    s->vel[0] = 0.0f;
    s->vel[1] = 0.0f;
    s->vel[2] = 0.0f;

    if (reset_pointing) {
        s->sensor_dir[0] = ux;
        s->sensor_dir[1] = uy;
        s->sensor_dir[2] = uz;
        vec3_normalize(&s->sensor_dir[0], &s->sensor_dir[1], &s->sensor_dir[2]);
    }
}

void c_reset(OrbitalEyesSandbox* env) {
    env->tick = 0;
    env->u_mean_accum = 0.0;
    env->epoch_time = 0.0f;

    // Sensors at the site, boresight at the zenith
    for (int a = 0; a < env->num_agents; a++) {
        Satellite* s = &env->satellites[a];
        set_ground_sensor_state(env, s, 1);
        s->last_action = 0;
        s->last_action_idx = 0;
        s->observed_any = 0;
    }

    // Objects with random orbital elements
    for (int i = 0; i < env->num_rso; i++) {
        RSO* r = &env->rsos[i];
        r->oe_a = randf(env->rso_a_min, env->rso_a_max);
        r->oe_e = randf(env->rso_e_min, env->rso_e_max);
        r->oe_inc = randf(env->rso_inc_min * DEG2RAD, env->rso_inc_max * DEG2RAD);
        r->oe_raan = randf(env->rso_raan_min * DEG2RAD, env->rso_raan_max * DEG2RAD);
        r->oe_omega = randf(env->rso_omega_min * DEG2RAD, env->rso_omega_max * DEG2RAD);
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

        r->size = randf(env->rso_size_min, env->rso_size_max);
        r->num_agents_observing = 0;
    }

    for (int i = 0; i < env->num_agents * env->num_rso; i++) {
        env->steps_since_observed[i] = -1;
    }

    memset(env->top_k_indices, 0,
           env->num_agents * env->rso_top_k * sizeof(int));

    // Zero rewards, terminals, and episode-local accumulators. The Log struct
    // is a report buffer and may be cleared by vec_log between episode ends.
    memset(env->rewards, 0, env->num_agents * sizeof(float));
    memset(env->terminals, 0, env->num_agents * sizeof(unsigned char));
    env->episode_return_accum = 0.0f;
    env->total_observations_accum = 0.0f;

    // Reference mean U of the log
    {
        float sum_U_init = 0.0f;
        for (int i = 0; i < env->num_rso; i++) {
            sum_U_init += env->rsos[i].u_sum;
        }
        if (env->reward_u_ref > 0.0f) {
            env->U_ref = env->reward_u_ref;
        } else {
            env->U_ref = sum_U_init / (float)env->num_rso;
        }
    }
    if (env->U_ref < 1e-6f) env->U_ref = 1.0f;  // safety
    {
        float sum_U0 = 0.0f;
        float max_U0 = 0.0f;
        int above_threshold0 = 0;
        for (int i = 0; i < env->num_rso; i++) {
            float U0 = env->rsos[i].u_sum;
            sum_U0 += U0;
            if (U0 > max_U0) max_U0 = U0;
            if (U0 > env->uncertainty_threshold) above_threshold0++;
        }
        env->initial_mean_uncertainty = sum_U0 / (float)env->num_rso;
        env->initial_max_uncertainty = max_U0;
        env->initial_fraction_above_threshold = (float)above_threshold0 / (float)env->num_rso;
    }
    env->badness_initial = compute_precision_badness(env);
    env->badness_prev = env->badness_initial;
    if (env->badness_initial < 1e-6f) env->badness_initial = 1.0f;

    compute_observations(env);
    set_was_my_target(env);
}

// State snapshots, for the rollout planner that simulates candidate actions on exact copies of the env.
// Phase I has no hidden state: the catalogue is the truth and a step draws no random numbers, so a snapshot holds
// the clock, the reward accumulators, every sensor and object and the per-sensor counters. The configuration stays
// the env's own; the header guards against a mismatch.
#define OES_SNAP_MAGIC 0x4F455331U
typedef struct {
    unsigned int magic, num_agents, num_rso, rso_bytes, sat_bytes, top_k;
    int tick;
    double u_mean_accum;
    float epoch_time, U_ref, episode_return_accum, total_observations_accum, badness_prev, badness_initial;
    float initial_mean_uncertainty, initial_max_uncertainty, initial_fraction_above_threshold;
} SnapHeader;

static size_t snapshot_size(const OrbitalEyesSandbox* env) {
    size_t n = (size_t)env->num_rso, a = (size_t)env->num_agents, k = (size_t)env->rso_top_k;
    return sizeof(SnapHeader) + a * sizeof(Satellite) + n * sizeof(RSO) + a * n * sizeof(int) + a * k * sizeof(int);
}

static void snapshot_save(const OrbitalEyesSandbox* env, unsigned char* buf) {
    size_t n = (size_t)env->num_rso, a = (size_t)env->num_agents, k = (size_t)env->rso_top_k;
    SnapHeader h = {OES_SNAP_MAGIC, (unsigned)a, (unsigned)n, (unsigned)sizeof(RSO), (unsigned)sizeof(Satellite),
                    (unsigned)k, env->tick, env->u_mean_accum, env->epoch_time, env->U_ref,
                    env->episode_return_accum, env->total_observations_accum, env->badness_prev, env->badness_initial,
                    env->initial_mean_uncertainty, env->initial_max_uncertainty, env->initial_fraction_above_threshold};
    memcpy(buf, &h, sizeof h); buf += sizeof h;
    memcpy(buf, env->satellites, a * sizeof(Satellite)); buf += a * sizeof(Satellite);
    memcpy(buf, env->rsos, n * sizeof(RSO)); buf += n * sizeof(RSO);
    memcpy(buf, env->steps_since_observed, a * n * sizeof(int)); buf += a * n * sizeof(int);
    memcpy(buf, env->top_k_indices, a * k * sizeof(int));
}

// Returns 0 on success, -1 if the snapshot was recorded with another population or layout.
static int snapshot_load(OrbitalEyesSandbox* env, const unsigned char* buf) {
    size_t n = (size_t)env->num_rso, a = (size_t)env->num_agents, k = (size_t)env->rso_top_k;
    SnapHeader h;
    memcpy(&h, buf, sizeof h); buf += sizeof h;
    if (h.magic != OES_SNAP_MAGIC || h.num_agents != a || h.num_rso != n || h.rso_bytes != sizeof(RSO)
            || h.sat_bytes != sizeof(Satellite) || h.top_k != k || h.tick < 0 || h.tick >= env->max_steps)
        return -1;
    env->tick = h.tick; env->u_mean_accum = h.u_mean_accum; env->epoch_time = h.epoch_time;
    env->U_ref = h.U_ref; env->episode_return_accum = h.episode_return_accum;
    env->total_observations_accum = h.total_observations_accum; env->badness_prev = h.badness_prev;
    env->badness_initial = h.badness_initial; env->initial_mean_uncertainty = h.initial_mean_uncertainty;
    env->initial_max_uncertainty = h.initial_max_uncertainty;
    env->initial_fraction_above_threshold = h.initial_fraction_above_threshold;
    memcpy(env->satellites, buf, a * sizeof(Satellite)); buf += a * sizeof(Satellite);
    memcpy(env->rsos, buf, n * sizeof(RSO)); buf += n * sizeof(RSO);
    memcpy(env->steps_since_observed, buf, a * n * sizeof(int)); buf += a * n * sizeof(int);
    memcpy(env->top_k_indices, buf, a * k * sizeof(int));
    memset(env->rewards, 0, a * sizeof(float));
    memset(env->terminals, 0, a * sizeof(unsigned char));
    compute_observations(env);
    set_was_my_target(env);
    return 0;
}

// Observations of every sensor
static void compute_observations(OrbitalEyesSandbox* env) {
    float fov_cos = cosf(env->satellites[0].fov);  // all sensors have the same FOV

    for (int a = 0; a < env->num_agents; a++) {
        Satellite* sat = &env->satellites[a];
        float* obs = env->observations + a * env->obs_size;

        memset(obs, 0, env->obs_size * sizeof(float));

        // Ego token: position, velocity, boresight, last action slot / K, 0, FOV / pi
        int idx = 0;
        obs[idx++] = tanhf(sat->pos[0] / env->obs_dist_norm);
        obs[idx++] = tanhf(sat->pos[1] / env->obs_dist_norm);
        obs[idx++] = tanhf(sat->pos[2] / env->obs_dist_norm);
        obs[idx++] = tanhf(sat->vel[0] / env->obs_vel_norm);
        obs[idx++] = tanhf(sat->vel[1] / env->obs_vel_norm);
        obs[idx++] = tanhf(sat->vel[2] / env->obs_vel_norm);
        obs[idx++] = sat->sensor_dir[0];
        obs[idx++] = sat->sensor_dir[1];
        obs[idx++] = sat->sensor_dir[2];
        obs[idx++] = (float)sat->last_action_idx / (float)(env->rso_top_k > 0 ? env->rso_top_k : 1);
        obs[idx++] = 0.0f;
        obs[idx++] = sat->fov / PI;

        // Teammate tokens: relative position, boresight, measured at the last step
        int agent_idx = 0;
        for (int j = 0; j < env->num_agents; j++) {
            if (j == a) continue;
            Satellite* other = &env->satellites[j];
            int base = env->agents_obs_offset + agent_idx * OTHER_AGENT_SIZE;
            obs[base + 0] = tanhf((other->pos[0] - sat->pos[0]) / env->obs_dist_norm);
            obs[base + 1] = tanhf((other->pos[1] - sat->pos[1]) / env->obs_dist_norm);
            obs[base + 2] = tanhf((other->pos[2] - sat->pos[2]) / env->obs_dist_norm);
            obs[base + 3] = other->sensor_dir[0];
            obs[base + 4] = other->sensor_dir[1];
            obs[base + 5] = other->sensor_dir[2];
            obs[base + 6] = (float)other->observed_any;
            agent_idx++;
        }

        // Reachability of every object (Earth occlusion and range), branchless so the scan vectorises
        {
            float sx = sat->pos[0], sy = sat->pos[1], sz = sat->pos[2];
            float sat_c = sx * sx + sy * sy + sz * sz
                        - EARTH_RADIUS_KM * EARTH_RADIUS_KM;
            int use_earth = env->enable_earth_mask;
            int use_range = env->enable_range_mask;
            float max_r2 = env->max_obs_range * env->max_obs_range;
            const RSO* rsos = env->rsos;
            int* rf = env->reachable_flags;
            for (int r = 0; r < env->num_rso; r++) {
                float dx = rsos[r].pos[0] - sx;
                float dy = rsos[r].pos[1] - sy;
                float dz = rsos[r].pos[2] - sz;
                float aa = dx * dx + dy * dy + dz * dz;
                float b = 2.0f * (sx * dx + sy * dy + sz * dz);
                float inv2a = 0.5f / aa;
                float tstar = -b * inv2a;
                float min_f = sat_c - b * b * inv2a * 0.5f;
                int blocked = use_earth & (tstar > 0.0f) & (tstar < 1.0f)
                            & (min_f < 0.0f);
                int out_of_range = use_range & (aa > max_r2);
                int reachable = !(blocked | out_of_range);
                rf[r] = reachable;
            }
        }
        // Candidate tokens: slot k is object k, or the shortlist (unreachable objects rank last)
        if (env->shortlist) {
            for (int r = 0; r < env->num_rso; r++) {
                float e, t;
                candidate_physics(env, sat, &env->rsos[r], &e, &t);
                env->shortlist_score[r] = env->reachable_flags[r] ? e / (env->dt + t) : -1.0f;
            }
            for (int k = 0; k < env->rso_top_k; k++) {   // selection of the K best, ties to the lower index
                int best = -1;
                for (int r = 0; r < env->num_rso; r++)
                    if (env->shortlist_score[r] > -2.0f && (best < 0 || env->shortlist_score[r] > env->shortlist_score[best]))
                        best = r;
                env->top_k_indices[a * env->rso_top_k + k] = best;
                if (best >= 0) env->shortlist_score[best] = -3.0f;
            }
        }
        for (int k = 0; k < env->rso_top_k; k++) {
            int rso_idx = env->shortlist ? env->top_k_indices[a * env->rso_top_k + k] : ((k < env->num_rso) ? k : -1);
            if (rso_idx < 0) {
                env->top_k_indices[a * env->rso_top_k + k] = -1;
                continue;
            }
            RSO* rso = &env->rsos[rso_idx];
            env->top_k_indices[a * env->rso_top_k + k] = rso_idx;
            int base = env->rso_obs_offset + k * RSO_TOKEN_SIZE;

            // Relative position
            obs[base + 0] = tanhf((rso->pos[0] - sat->pos[0]) / env->obs_dist_norm);
            obs[base + 1] = tanhf((rso->pos[1] - sat->pos[1]) / env->obs_dist_norm);
            obs[base + 2] = tanhf((rso->pos[2] - sat->pos[2]) / env->obs_dist_norm);

            // Relative velocity
            obs[base + 3] = tanhf((rso->vel[0] - sat->vel[0]) / env->obs_vel_norm);
            obs[base + 4] = tanhf((rso->vel[1] - sat->vel[1]) / env->obs_vel_norm);
            obs[base + 5] = tanhf((rso->vel[2] - sat->vel[2]) / env->obs_vel_norm);

            // Sigmas and age, log-scaled
            obs[base + 6] = tanhf(logf(1.0f + rso->u_r / env->obs_u_norm));
            obs[base + 7] = tanhf(logf(1.0f + rso->u_t / env->obs_u_norm));
            obs[base + 8] = tanhf(logf(1.0f + rso->u_n / env->obs_u_norm));
            obs[base + 9] = tanhf(logf(1.0f + rso->sigma_vel / env->obs_u_vel_norm));
            obs[base + 10] = tanhf(logf(1.0f + rso->age / env->obs_age_norm));

            obs[base + 11] = rso->size / 10.0f;

            // Inside the field of view (for the quality); the action stays selectable while the object is reachable
            float dx = rso->pos[0] - sat->pos[0];
            float dy = rso->pos[1] - sat->pos[1];
            float dz = rso->pos[2] - sat->pos[2];
            float dist = vec3_len(dx, dy, dz);
            int reachable = env->reachable_flags[rso_idx];
            int visible = reachable;
            if (visible && dist > 1e-6f) {
                float dot = (dx * sat->sensor_dir[0] + dy * sat->sensor_dir[1]
                           + dz * sat->sensor_dir[2]) / dist;
                if (dot < fov_cos) visible = 0;
            }
            obs[base + 12] = (float)reachable;

            // measurement quality inside the field of view, 0 outside
            float quality = visible ? compute_obs_quality(env, sat->pos, sat->sensor_dir,
                                                          rso->pos, rso->size) : 0.0f;
            obs[base + 13] = quality;

            obs[base + 14] = 0.0f;  // selected at the last step, set by set_was_my_target

            // steps since this sensor measured it, and sensors that measured it at the last step
            int sso = env->steps_since_observed[a * env->num_rso + rso_idx];
            obs[base + 15] = (sso < 0) ? -1.0f
                           : clampf((float)sso / env->obs_age_norm, 0.0f, 1.0f);
            obs[base + 16] = (float)rso->num_agents_observing / (float)env->num_agents;

            // time to acquire and expected gain of one measurement
            float e, t;
            candidate_physics(env, sat, rso, &e, &t);
            obs[base + 17] = tanhf(t / 60.0f);
            obs[base + 18] = tanhf(logf(1.0f + e / env->obs_u_norm));
        }
    }
}

// Token slot 14: the object this sensor selected at the last step
static void set_was_my_target(OrbitalEyesSandbox* env) {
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

void c_step(OrbitalEyesSandbox* env) {
    env->tick++;
    env->epoch_time += env->dt;

    memset(env->rewards, 0, env->num_agents * sizeof(float));
    memset(env->terminals, 0, env->num_agents * sizeof(unsigned char));

    // 1. Motion: the sensors stay at their site, the objects follow their Keplerian orbits
    for (int i = 0; i < env->num_agents; i++) {
        set_ground_sensor_state(env, &env->satellites[i], 0);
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

    // 2. Actions: slot k slews towards object k, action K holds the pointing
    for (int a = 0; a < env->num_agents; a++) {
        Satellite* sat = &env->satellites[a];
        int action = env->actions[a];
        action = clampi(action, 0, env->rso_top_k);
        sat->last_action_idx = action;
        int global_rso = (action < env->rso_top_k) ? env->top_k_indices[a * env->rso_top_k + action] : -1;
        // holding also clears the previous target marker
        sat->last_action = -1;
        if (global_rso >= 0 && global_rso < env->num_rso) {
            RSO* target_rso = &env->rsos[global_rso];
            float target_dir[3];
            target_dir[0] = target_rso->pos[0] - sat->pos[0];
            target_dir[1] = target_rso->pos[1] - sat->pos[1];
            target_dir[2] = target_rso->pos[2] - sat->pos[2];
            vec3_normalize(&target_dir[0], &target_dir[1], &target_dir[2]);

            slew_sensor(sat->sensor_dir, target_dir,
                       sat->max_slew_rate, env->dt);
            sat->last_action = global_rso;
        }
    }

    // 3. Measurements: the selected object, if it is inside the field of view, unblocked and within range
    memset(env->reduction_buffer, 0, env->num_rso * 3 * sizeof(float));
    for (int i = 0; i < env->num_rso; i++) {
        env->rsos[i].num_agents_observing = 0;
    }

    float fov_cos = cosf(env->satellites[0].fov);
    int total_observations = 0;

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
                if (dot < fov_cos) visible = 0;
            }
            if (visible && env->enable_earth_mask) {
                if (earth_occluded(sat->pos, rso->pos)) visible = 0;
            }
            if (visible && env->enable_range_mask) {
                if (dist > env->max_obs_range) visible = 0;
            }

            if (visible) {
                float quality = compute_obs_quality(env, sat->pos, sat->sensor_dir,
                                                   rso->pos, rso->size);
                env->reduction_buffer[global_rso * 3 + 0] += env->alpha_r * quality;
                env->reduction_buffer[global_rso * 3 + 1] += env->alpha_t * quality;
                env->reduction_buffer[global_rso * 3 + 2] += env->alpha_n * quality;

                rso->num_agents_observing++;
                env->steps_since_observed[a * env->num_rso + global_rso] = 0;
                total_observations++;
                agent_observed_any = 1;
            }
        }
        sat->observed_any = agent_observed_any;
    }

    // 4. Filter: predict every covariance one step, update the measured ones. The quality summed over the
    // sensors sets the measurement noise.
    float mean_age = 0.0f;
    for (int i = 0; i < env->num_rso; i++) {
        RSO* r = &env->rsos[i];

        float red_r = env->reduction_buffer[i * 3 + 0];
        float red_t = env->reduction_buffer[i * 3 + 1];
        float red_n = env->reduction_buffer[i * 3 + 2];

        ekf_predict_fixed_dt_order2(r->P, r->pos, env->ekf_sigma_a, env->dt);
        if (red_r > 0.0f || red_t > 0.0f || red_n > 0.0f) {
            float q_eff = red_r / fmaxf(env->alpha_r, 1e-12f);
            if (q_eff < 0.05f) q_eff = 0.05f;
            ekf_update_position(r->P, env->ekf_meas_sigma / q_eff);
            r->age = 0.0f;
        } else {
            r->age += env->dt;
        }
        ekf_sync_rso_uncertainty(r, env);
        mean_age += r->age;
    }

    // a pair measured at this step was set to 0 above and counts 1 after this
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

    // 5. Reward: drop and level of the badness, plus the bounded fine-regime bonuses, clipped, shared by the team
    float reward_badness_curr = compute_precision_badness(env);
    float r_direct = env->reward_delta_scale
              * (env->badness_prev - reward_badness_curr);
    r_direct += env->reward_level_scale
              * (precision_goal_badness(env) - reward_badness_curr);
    if (env->reward_fine_bonus_scale > 0.0f) {
        r_direct += env->reward_fine_bonus_scale
                  * compute_fine_max_score(env);
    }
    if (env->reward_fine_mean_bonus_scale > 0.0f) {
        r_direct += env->reward_fine_mean_bonus_scale
                  * compute_fine_mean_score(env);
    }
    env->badness_prev = reward_badness_curr;

    int done = (env->tick >= env->max_steps);
    if (env->reward_clip_min < 0.0f && r_direct < env->reward_clip_min) {
        r_direct = env->reward_clip_min;
    }
    if (env->reward_clip_max > 0.0f && r_direct > env->reward_clip_max) {
        r_direct = env->reward_clip_max;
    }
    for (int a = 0; a < env->num_agents; a++) {
        env->rewards[a] = r_direct;
    }

    // Episode totals kept apart from env->log, which vec_log clears at every report
    for (int a = 0; a < env->num_agents; a++) {
        env->episode_return_accum += env->rewards[a];
    }
    env->total_observations_accum += (float)total_observations;

    // 6. End of episode: log and reset
    if (done) {
        for (int a = 0; a < env->num_agents; a++) {
            env->terminals[a] = 1;
        }

        float episode_return = env->episode_return_accum / (float)env->num_agents;
        env->log.episode_return += episode_return;
        env->log.episode_length += (float)env->tick;
        env->log.mean_step_reward += episode_return / fmaxf((float)env->tick, 1.0f);
        env->log.total_observations += env->total_observations_accum;

        float sum_U = 0.0f, max_U = 0.0f;
        int above_threshold = 0;
        for (int i = 0; i < env->num_rso; i++) {
            float U = env->rsos[i].u_sum;
            sum_U += U;
            if (U > max_U) max_U = U;
            if (U > env->uncertainty_threshold) above_threshold++;
        }
        float final_mean_U = sum_U / (float)env->num_rso;
        float final_frac_above = (float)above_threshold / (float)env->num_rso;
        env->log.mean_uncertainty += final_mean_U;
        env->log.time_avg_uncertainty += (float)(env->u_mean_accum / (double)(env->tick > 0 ? env->tick : 1));
        env->log.max_uncertainty += max_U;
        env->log.fraction_above_threshold += final_frac_above;
        env->log.mean_age += mean_age / (float)env->num_rso;
        env->log.effective_tracked += (float)env->num_rso * (1.0f - final_frac_above);
        env->log.final_u_ratio += final_mean_U / fmaxf(env->U_ref, 1e-6f);
        env->log.u_ref += env->U_ref;
        float final_tail_badness = 0.0f;
        float final_catalogue_badness = compute_catalogue_badness(env, &final_tail_badness);
        env->log.catalogue_badness += final_catalogue_badness;
        env->log.tail_badness += final_tail_badness;
        env->log.initial_mean_uncertainty += env->initial_mean_uncertainty;
        env->log.initial_max_uncertainty += env->initial_max_uncertainty;
        env->log.initial_fraction_above_threshold += env->initial_fraction_above_threshold;
        env->log.initial_catalogue_badness += env->badness_initial;

        env->log.n += 1.0f;
        c_reset(env);
        return;  // c_reset builds the observations
    }

    compute_observations(env);
    set_was_my_target(env);
}

// Rendering

// Wireframe cone from apex along direction with half-angle and length.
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

// Render
// Diorama mode: all ECI km positions are scaled so Earth radius = 1.0 unit.
// This keeps everything inside Raylib's default clip planes (near=0.01, far=1000).
// Satellites/RSOs are drawn with exaggerated sizes for visibility.
#define RENDER_SCALE (1.0f / EARTH_RADIUS_KM)
// ECI(x,y,z) → Raylib Y-up (x, z, -y) scaled to diorama. We negate y→z so
// the ECI +x/+y plane maps to Raylib +x/−z, keeping right-hand orientation.
static inline Vector3 eci_to_rl(float ex, float ey, float ez) {
    return (Vector3){ ex * RENDER_SCALE, ez * RENDER_SCALE, -ey * RENDER_SCALE };
}

void c_render(OrbitalEyesSandbox* env) {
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

    BeginDrawing();
    ClearBackground((Color){4, 6, 14, 255});

    BeginMode3D(cl->camera);

    // Earth: wireframe globe (radius = 1.0 in diorama units)
    DrawSphereWires((Vector3){0, 0, 0}, 1.0f, 24, 24, (Color){20, 60, 130, 200});
    DrawSphereWires((Vector3){0, 0, 0}, 1.003f, 16, 16, (Color){30, 80, 160, 100});
    // Equator ring
    DrawCircle3D((Vector3){0, 0, 0}, 1.005f, (Vector3){1, 0, 0}, 90.0f,
                 (Color){40, 100, 180, 220});

    Color sensor_col = {0, 255, 200, 255};

    // Exaggerated visual sizes (in diorama units, 1 unit = 1 Earth radius)
    float sat_size  = 0.03f;   // satellite marker radius (50% of original)
    float rso_scale = (env->render_rso_scale > 0.0f) ? env->render_rso_scale : 1.0f;
    float rso_size  = 0.008f * rso_scale;  // RSO marker base radius, scaled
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

    // Satellites
    for (int i = 0; i < env->num_agents; i++) {
        Satellite* s = &env->satellites[i];
        Vector3 pos = eci_to_rl(s->pos[0], s->pos[1], s->pos[2]);
        Color col = sensor_col;

        // Satellite body
        DrawSphereWires(pos, sat_size, 8, 8, col);
        // Glow halo
        Color glow = col; glow.a = 60;
        DrawSphereWires(pos, sat_size * 1.6f, 6, 6, glow);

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

        // FOV cone (wireframe)
        Color cone_col = col; cone_col.a = 200;
        draw_sensor_cone(pos, bore_dir.x, bore_dir.y, bore_dir.z,
                         s->fov, cone_len, 16, cone_col);
    }

    // RSOs: dual-shell visualization
    // Outer shell = uncertainty level (cyan=low → magenta=high)
    // Inner shell = visibility status (green=visible to ≥1 sat, red=masked)
    for (int i = 0; i < env->num_rso; i++) {
        RSO* r = &env->rsos[i];
        float U = r->u_sum;

        // Outer shell: binary threshold — cyan if below, magenta if above
        Color outer_col;
        if (U > env->uncertainty_threshold) {
            outer_col = (Color){255, 0, 180, 200};   // magenta
        } else {
            outer_col = (Color){0, 255, 220, 200};   // cyan
        }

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
        float sz = rso_size + r->size * 0.003f * rso_scale;

        // Override colors when actively being observed: orange
        if (r->num_agents_observing > 0) {
            outer_col = (Color){255, 160, 0, 255};   // bright orange
            inner_col = (Color){255, 200, 50, 255};   // warm yellow-orange
        }

        // Outer wireframe (uncertainty / observed)
        DrawSphereWires(pos, sz * 1.6f, 6, 6, outer_col);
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
            Color link_col = sensor_col; link_col.a = 100;
            DrawLine3D(sp, rp, link_col);
        }
    }

    EndMode3D();

    // HUD
    int hx = 10, hy = 10;
    DrawRectangle(hx, hy, 420, 290, (Color){0, 0, 0, 170});
    Color txt = {200, 220, 240, 255};
    char buf[256];

    snprintf(buf, sizeof(buf), "Step: %d / %d", env->tick, env->max_steps);
    DrawText(buf, hx+10, hy+10, 20, txt);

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

    snprintf(buf, sizeof(buf), "Agents: %d   RSOs: %d   Top-K: %d",
             env->num_agents, env->num_rso, env->rso_top_k);
    DrawText(buf, hx+10, hy+38, 16, (Color){0, 255, 200, 255});

    snprintf(buf, sizeof(buf), "Mean Uncertainty: %.3f", mean_U);
    DrawText(buf, hx+10, hy+62, 16, (Color){100, 220, 255, 255});

    snprintf(buf, sizeof(buf), "Max  Uncertainty: %.3f", max_U);
    DrawText(buf, hx+10, hy+82, 16, (Color){100, 220, 255, 255});

    snprintf(buf, sizeof(buf), "Above threshold: %d / %d (%.0f%%)",
             above_thresh, env->num_rso, frac_above * 100.0f);
    DrawText(buf, hx+10, hy+104, 16,
             frac_above > 0.5f ? (Color){255, 80, 180, 255} : (Color){0, 255, 180, 255});

    snprintf(buf, sizeof(buf), "Currently observed: %d RSOs", total_obs);
    DrawText(buf, hx+10, hy+124, 16, (Color){255, 160, 0, 255});

    snprintf(buf, sizeof(buf), "Visible to >= 1 sat: %d / %d   Masked: %d",
             total_visible, env->num_rso, env->num_rso - total_visible);
    DrawText(buf, hx+10, hy+146, 16, (Color){0, 255, 80, 255});

    // Legend
    DrawRectangle(hx+10, hy+194, 10, 10, (Color){0, 255, 220, 255});
    DrawText("Low uncert.", hx+24, hy+193, 12, (Color){160, 180, 200, 200});
    DrawRectangle(hx+120, hy+194, 10, 10, (Color){255, 0, 180, 255});
    DrawText("High uncert.", hx+134, hy+193, 12, (Color){160, 180, 200, 200});
    DrawRectangle(hx+240, hy+194, 10, 10, (Color){0, 255, 80, 255});
    DrawText("Visible", hx+254, hy+193, 12, (Color){160, 180, 200, 200});
    DrawRectangle(hx+310, hy+194, 10, 10, (Color){60, 60, 80, 255});
    DrawText("Masked", hx+324, hy+193, 12, (Color){160, 180, 200, 200});
    DrawRectangle(hx+10, hy+210, 10, 10, (Color){255, 160, 0, 255});
    DrawText("Observed", hx+24, hy+209, 12, (Color){160, 180, 200, 200});

    DrawText("Outer ring = uncertainty | Inner = visibility | Orange = observed",
             hx+10, hy+228, 11, (Color){120, 120, 140, 180});

    DrawText("RMB drag: orbit | Scroll: zoom | WASD: pan | Arrows: tilt | ESC: quit",
             hx+10, hy+246, 13, (Color){100, 100, 120, 180});

    EndDrawing();
}

// Close
void c_close(OrbitalEyesSandbox* env) {
    if (env->client) {
        CloseWindow();
        free(env->client);
        env->client = NULL;
    }
    free(env->satellites);
    free(env->rsos);
    free(env->steps_since_observed);
    free(env->top_k_indices);
    free(env->sort_buffer);
    free(env->reachable_flags);
    free(env->shortlist_score);
    free(env->reduction_buffer);
}
