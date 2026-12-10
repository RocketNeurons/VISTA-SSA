// The window shared by the two simulators (raylib): camera, Earth, object sprites, text, the uncertainty chart and
// frame capture. Scene units are Earth radii with y up: ECI (x, y, z) km maps to (x, z, -y) / EARTH_RADIUS_KM.
//
// Environment variables: VISTA_FONT, a TrueType font for the text (set by the vista.envs package; without it raylib's
// built-in font), and VISTA_FRAMES, a folder that receives every drawn frame as a PNG (set by `vista eval --frames`).
#ifndef VISTA_RENDER_H
#define VISTA_RENDER_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "raylib.h"
#include "rlgl.h"

#ifndef EARTH_RADIUS_KM
#define EARTH_RADIUS_KM 6371.0f
#endif
#define VIEW_STARS 600
#define VIEW_HIST 4096
#define VIEW_FOVY 40.0f

typedef struct {
    float yaw, pitch, dist;     // camera around the Earth: degrees, degrees, Earth radii
    int spin;                   // slow automatic rotation, toggled with the space bar
    int fps;
    Font font;
    int own_font;
    Texture2D dot;              // soft round sprite of an object
    Vector3 stars[VIEW_STARS];
    unsigned char star_b[VIEW_STARS];
    float hist_h[VIEW_HIST];    // history of the catalogue mean uncertainty: time (h)
    float hist_u[VIEW_HIST];    // and value (km)
    int hist_n, last_tick;
    char frame_dir[512];
    int frame;
} Viewer;

static const Color VIEW_BG = {5, 7, 13, 255};
static const Color VIEW_INK = {226, 232, 240, 255};
static const Color VIEW_MUTED = {132, 146, 166, 255};
static const Color VIEW_FAINT = {58, 70, 90, 255};
static const Color VIEW_GOLD = {255, 200, 90, 255};      // a measurement
static const Color VIEW_TELESCOPE = {236, 240, 250, 255};
static const Color VIEW_RADAR = {120, 230, 140, 255};

static inline float view_clamp(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static inline Vector3 view_pos(const float* eci_km) {
    const float s = 1.0f / EARTH_RADIUS_KM;
    return (Vector3){eci_km[0] * s, eci_km[2] * s, -eci_km[1] * s};
}

static inline Vector3 view_dir(const float* eci) { return (Vector3){eci[0], eci[2], -eci[1]}; }

// Colour of an object by its uncertainty: cyan at 0.1 km to magenta at 100 km, on a logarithmic scale.
static inline Color view_ramp(float u_km) {
    float t = view_clamp((log10f(u_km > 1e-4f ? u_km : 1e-4f) + 1.0f) / 3.0f, 0.0f, 1.0f);
    return (Color){(unsigned char)(255.0f * t), (unsigned char)(255.0f * (1.0f - t)), 255, 255};
}

static Viewer* view_open(float yaw, float pitch, float dist, int spin, int fps) {
    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_MSAA_4X_HINT);
    InitWindow(1920, 1080, "VISTA");
    Viewer* v = (Viewer*)calloc(1, sizeof(Viewer));
    v->yaw = yaw; v->pitch = pitch; v->dist = dist; v->spin = spin;
    v->last_tick = -1;
    const char* font = getenv("VISTA_FONT");
    v->own_font = font && FileExists(font);
    v->font = v->own_font ? LoadFontEx(font, 48, NULL, 0) : GetFontDefault();
    if (v->own_font) {
        GenTextureMipmaps(&v->font.texture);
        SetTextureFilter(v->font.texture, TEXTURE_FILTER_TRILINEAR);
    }
    Image img = GenImageGradientRadial(64, 64, 0.0f, WHITE, (Color){255, 255, 255, 0});
    v->dot = LoadTextureFromImage(img);
    UnloadImage(img);
    SetTextureFilter(v->dot, TEXTURE_FILTER_BILINEAR);
    unsigned int seed = 0x9E3779B9u;   // the same sky every run
    for (int i = 0; i < VIEW_STARS; i++) {
        float u[3];
        for (int k = 0; k < 3; k++) {
            seed = seed * 1664525u + 1013904223u;
            u[k] = (float)(seed >> 8) / 16777216.0f;
        }
        float y = 2.0f * u[0] - 1.0f, th = 2.0f * PI * u[1], r = sqrtf(1.0f - y * y);
        v->stars[i] = (Vector3){80.0f * r * cosf(th), 80.0f * y, 80.0f * r * sinf(th)};
        v->star_b[i] = (unsigned char)(50 + (int)(u[2] * 130.0f));
    }
    const char* frames = getenv("VISTA_FRAMES");
    if (frames) snprintf(v->frame_dir, sizeof(v->frame_dir), "%s", frames);
    v->fps = fps > 0 ? fps : 60;
    SetTargetFPS(frames ? 0 : v->fps);
    return v;
}

static void view_close(Viewer* v) {
    UnloadTexture(v->dot);
    if (v->own_font) UnloadFont(v->font);
    CloseWindow();
    free(v);
}

// Drag or arrow keys rotate, the wheel zooms, space toggles the spin, + and - change the frame rate, escape quits.
static void view_controls(Viewer* v) {
    if (IsKeyDown(KEY_ESCAPE)) exit(0);
    if (IsKeyPressed(KEY_SPACE)) v->spin = !v->spin;
    int step = (IsKeyPressed(KEY_EQUAL) || IsKeyPressed(KEY_KP_ADD)) - (IsKeyPressed(KEY_MINUS) || IsKeyPressed(KEY_KP_SUBTRACT));
    if (step && !v->frame_dir[0]) {
        v->fps = (int)view_clamp((float)(v->fps + 5 * step), 5.0f, 240.0f);
        SetTargetFPS(v->fps);
    }
    v->yaw += (float)(IsKeyDown(KEY_RIGHT) - IsKeyDown(KEY_LEFT));
    v->pitch += (float)(IsKeyDown(KEY_UP) - IsKeyDown(KEY_DOWN));
    if (IsMouseButtonDown(MOUSE_BUTTON_LEFT) || IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
        Vector2 d = GetMouseDelta();
        v->yaw -= d.x * 0.3f;
        v->pitch += d.y * 0.3f;
    }
    if (v->spin) v->yaw += 0.12f;
    v->dist = view_clamp(v->dist - GetMouseWheelMove() * 0.2f, 1.3f, 20.0f);
}

// Camera looking at the Earth's centre from yaw and pitch, measured from the direction `toward` when it is not zero
// (so the view follows a ground network as the Earth turns). The Earth is drawn right of the text column.
static Camera3D view_camera(const Viewer* v, Vector3 toward) {
    float yaw = v->yaw * DEG2RAD, pitch = v->pitch * DEG2RAD;
    float len = sqrtf(toward.x * toward.x + toward.y * toward.y + toward.z * toward.z);
    if (len > 1e-6f) {
        yaw += atan2f(toward.x, toward.z);
        pitch += asinf(toward.y / len);
    }
    pitch = view_clamp(pitch, -1.48f, 1.48f);
    Vector3 p = {v->dist * cosf(pitch) * sinf(yaw), v->dist * sinf(pitch), v->dist * cosf(pitch) * cosf(yaw)};
    float h = sqrtf(p.x * p.x + p.z * p.z);
    float shift = 0.12f * 2.0f * tanf(0.5f * VIEW_FOVY * DEG2RAD) * (float)GetScreenWidth() / (float)GetScreenHeight() * v->dist;
    Vector3 right = {p.z / h * shift, 0.0f, -p.x / h * shift};
    return (Camera3D){.position = {p.x - right.x, p.y, p.z - right.z}, .target = {-right.x, 0.0f, -right.z},
                      .up = {0.0f, 1.0f, 0.0f}, .fovy = VIEW_FOVY, .projection = CAMERA_PERSPECTIVE};
}

// The Earth: a sphere lit from the direction `sun` (scene frame; NULL when the scenario has no Sun, then it is lit
// softly from the camera) under a graticule every 30 degrees that has turned by `turn` radians, and a thin rim of
// atmosphere.
static void view_earth(Camera3D cam, const Vector3* sun, float turn) {
    const int NLAT = 36, NLON = 72;
    float cl = sqrtf(cam.position.x * cam.position.x + cam.position.y * cam.position.y + cam.position.z * cam.position.z);
    Vector3 eye = {cam.position.x / cl, cam.position.y / cl, cam.position.z / cl};
    rlDrawRenderBatchActive();
    rlDisableBackfaceCulling();
    rlCheckRenderBatchLimit(NLAT * NLON * 6);
    rlBegin(RL_TRIANGLES);
    for (int i = 0; i < NLAT; i++) {
        for (int j = 0; j < NLON; j++) {
            Vector3 q[4];
            for (int k = 0; k < 4; k++) {
                float lat = ((float)(i + (k == 1 || k == 2)) / (float)NLAT - 0.5f) * PI;
                float lon = (float)(j + (k >= 2)) / (float)NLON * 2.0f * PI;
                q[k] = (Vector3){cosf(lat) * cosf(lon), sinf(lat), cosf(lat) * sinf(lon)};
            }
            const int corner[6] = {0, 1, 2, 0, 2, 3};
            for (int k = 0; k < 6; k++) {
                Vector3 n = q[corner[k]];
                float lit;
                if (sun) {
                    lit = view_clamp((n.x * sun->x + n.y * sun->y + n.z * sun->z + 0.12f) / 0.24f, 0.0f, 1.0f);
                    lit = lit * lit * (3.0f - 2.0f * lit);
                } else {
                    lit = 0.2f + 0.45f * view_clamp(n.x * eye.x + n.y * eye.y + n.z * eye.z, 0.0f, 1.0f);
                }
                rlColor4ub((unsigned char)(8.0f + 20.0f * lit), (unsigned char)(13.0f + 47.0f * lit),
                           (unsigned char)(26.0f + 74.0f * lit), 255);
                rlVertex3f(0.995f * n.x, 0.995f * n.y, 0.995f * n.z);
            }
        }
    }
    rlEnd();
    rlDrawRenderBatchActive();
    rlEnableBackfaceCulling();

    const float R = 1.002f;
    for (int m = 0; m < 12; m++) {
        float th = turn + (float)m * PI / 6.0f;
        for (int s = 0; s < 48; s++) {
            float a = ((float)s / 48.0f - 0.5f) * PI, b = ((float)(s + 1) / 48.0f - 0.5f) * PI;
            DrawLine3D((Vector3){R * cosf(a) * cosf(th), R * sinf(a), -R * cosf(a) * sinf(th)},
                       (Vector3){R * cosf(b) * cosf(th), R * sinf(b), -R * cosf(b) * sinf(th)}, (Color){80, 130, 195, 55});
        }
    }
    for (int p = -2; p <= 2; p++) {
        float lat = (float)p * PI / 6.0f;
        Color c = {80, 130, 195, (unsigned char)(p == 0 ? 120 : 55)};
        for (int s = 0; s < 96; s++) {
            float a = (float)s / 96.0f * 2.0f * PI, b = (float)(s + 1) / 96.0f * 2.0f * PI;
            DrawLine3D((Vector3){R * cosf(lat) * cosf(a), R * sinf(lat), -R * cosf(lat) * sinf(a)},
                       (Vector3){R * cosf(lat) * cosf(b), R * sinf(lat), -R * cosf(lat) * sinf(b)}, c);
        }
    }

    // rim: circles facing the camera (DrawCircle3D turns the z axis onto the camera direction)
    Vector3 axis = {-eye.y, eye.x, 0.0f};
    float angle = acosf(view_clamp(eye.z, -1.0f, 1.0f)) * RAD2DEG;
    if (axis.x * axis.x + axis.y * axis.y < 1e-12f) axis = (Vector3){1.0f, 0.0f, 0.0f};
    DrawCircle3D((Vector3){0}, 1.012f, axis, angle, (Color){90, 170, 255, 90});
    DrawCircle3D((Vector3){0}, 1.03f, axis, angle, (Color){60, 130, 230, 40});
}

static void view_begin(const Viewer* v, Camera3D cam) {
    BeginDrawing();
    ClearBackground(VIEW_BG);
    BeginMode3D(cam);
    for (int i = 0; i < VIEW_STARS; i++) {
        unsigned char b = v->star_b[i];
        DrawPoint3D(v->stars[i], (Color){b, b, (unsigned char)(b + 30), 255});
    }
}

// Sprites add their light and do not hide each other; the Earth hides those behind it.
static void view_dots_begin(void) {
    rlDrawRenderBatchActive();
    BeginBlendMode(BLEND_ADDITIVE);
    rlDisableDepthMask();
}

static void view_dots_end(void) {
    rlDrawRenderBatchActive();
    EndBlendMode();
    rlEnableDepthMask();
}

static inline void view_dot(const Viewer* v, Camera3D cam, Vector3 p, float size, Color c) {
    DrawBillboard(cam, v->dot, p, size, c);
}

// A sensor: a solid core of constant size on screen, lit by a sprite between view_dots_begin and view_dots_end
static inline void view_sensor(const Viewer* v, Vector3 p, Color c) { DrawSphere(p, 0.0020f * v->dist, c); }

// A measurement: a line about 3 pixels wide
static inline void view_beam(const Viewer* v, Vector3 a, Vector3 b, Color c) {
    DrawCylinderEx(a, b, 0.0009f * v->dist, 0.0009f * v->dist, 5, c);
}

// 1 when the Earth hides the point p from the camera
static int view_hidden(Camera3D cam, Vector3 p) {
    Vector3 o = cam.position, d = {p.x - o.x, p.y - o.y, p.z - o.z};
    float dd = d.x * d.x + d.y * d.y + d.z * d.z;
    float t = view_clamp(-(o.x * d.x + o.y * d.y + o.z * d.z) / dd, 0.0f, 1.0f);
    Vector3 c = {o.x + t * d.x, o.y + t * d.y, o.z + t * d.z};
    return c.x * c.x + c.y * c.y + c.z * c.z < 0.98f;
}

static float view_text_width(const Viewer* v, const char* s, float size) {
    return MeasureTextEx(v->font, s, size, v->own_font ? 0.0f : size / 10.0f).x;
}

static void view_text(const Viewer* v, const char* s, float x, float y, float size, Color c) {
    DrawTextEx(v->font, s, (Vector2){x, y}, size, v->own_font ? 0.0f : size / 10.0f, c);
}

// A text label next to a point of the scene, unless the Earth hides it
static inline void view_label(const Viewer* v, Camera3D cam, Vector3 p, const char* s, Color c) {
    if (view_hidden(cam, p)) return;
    Vector2 q = GetWorldToScreen(p, cam);
    view_text(v, s, q.x + 12.0f, q.y - 26.0f, 22.0f, c);
}

// n with thousands separators
static const char* view_count(int n) {
    static char buf[32];
    if (n >= 1000000) snprintf(buf, sizeof(buf), "%d,%03d,%03d", n / 1000000, n / 1000 % 1000, n % 1000);
    else if (n >= 1000) snprintf(buf, sizeof(buf), "%d,%03d", n / 1000, n % 1000);
    else snprintf(buf, sizeof(buf), "%d", n);
    return buf;
}

// One sample of the catalogue mean uncertainty per simulated step that is drawn
static void view_sample(Viewer* v, int tick, float hours, float mean_u) {
    if (tick == v->last_tick) return;
    if (tick < v->last_tick) v->hist_n = 0;   // a new episode
    v->last_tick = tick;
    if (v->hist_n == VIEW_HIST) {             // full: keep every other sample
        for (int k = 0; k < VIEW_HIST / 2; k++) {
            v->hist_h[k] = v->hist_h[2 * k];
            v->hist_u[k] = v->hist_u[2 * k];
        }
        v->hist_n = VIEW_HIST / 2;
    }
    v->hist_h[v->hist_n] = hours;
    v->hist_u[v->hist_n++] = mean_u;
}

// The history of the catalogue mean uncertainty on a logarithmic axis, over the whole episode
static void view_chart(const Viewer* v, Rectangle r, float hours_end) {
    if (v->hist_n < 1) return;
    float lo = 1e9f, hi = -1e9f;
    for (int k = 0; k < v->hist_n; k++) {
        float l = log10f(v->hist_u[k] > 1e-4f ? v->hist_u[k] : 1e-4f);
        if (l < lo) lo = l;
        if (l > hi) hi = l;
    }
    lo -= 0.12f; hi += 0.12f;
    if (hi - lo < 0.5f) { float mid = 0.5f * (lo + hi); lo = mid - 0.25f; hi = mid + 0.25f; }
    char buf[32];
    const float steps[3] = {1.0f, 2.0f, 5.0f};
    for (int d = (int)floorf(lo); d <= (int)ceilf(hi); d++) {
        for (int k = 0; k < (hi - lo > 1.6f ? 1 : 3); k++) {
            float value = steps[k] * powf(10.0f, (float)d), l = log10f(value);
            if (l < lo || l > hi) continue;
            float y = r.y + r.height * (hi - l) / (hi - lo);
            DrawLineEx((Vector2){r.x, y}, (Vector2){r.x + r.width, y}, 1.0f, VIEW_FAINT);
            snprintf(buf, sizeof(buf), "%g", value);
            view_text(v, buf, r.x - view_text_width(v, buf, 20.0f) - 10.0f, y - 10.0f, 20.0f, VIEW_MUTED);
        }
    }
    DrawLineEx((Vector2){r.x, r.y + r.height}, (Vector2){r.x + r.width, r.y + r.height}, 1.0f, VIEW_MUTED);
    view_text(v, "0", r.x, r.y + r.height + 8.0f, 20.0f, VIEW_MUTED);
    snprintf(buf, sizeof(buf), "%.3g h", hours_end);
    view_text(v, buf, r.x + r.width - view_text_width(v, buf, 20.0f), r.y + r.height + 8.0f, 20.0f, VIEW_MUTED);
    Vector2 prev = {0};
    for (int k = 0; k < v->hist_n; k++) {
        float l = log10f(v->hist_u[k] > 1e-4f ? v->hist_u[k] : 1e-4f);
        Vector2 p = {r.x + r.width * view_clamp(v->hist_h[k] / hours_end, 0.0f, 1.0f), r.y + r.height * (hi - l) / (hi - lo)};
        if (k > 0) DrawLineEx(prev, p, 3.0f, VIEW_INK);
        prev = p;
    }
    DrawCircleV(prev, 5.0f, VIEW_INK);
}

// The text column: two lines that name the scenario, the clock, the catalogue mean uncertainty with its history, the
// colour scale of the objects and what the sensors did at this step.
static void view_hud(Viewer* v, const char* line1, const char* line2, int tick, int max_steps, float dt, float mean_u,
                     int measured, int in_view) {
    const float x = 44.0f, w = 430.0f;
    char buf[96];
    float hours = (float)tick * dt / 3600.0f, hours_end = (float)max_steps * dt / 3600.0f;
    view_sample(v, tick, hours, mean_u);

    view_text(v, line1, x, 40.0f, 36.0f, VIEW_INK);
    view_text(v, line2, x, 86.0f, 28.0f, VIEW_MUTED);

    int s = (int)((float)tick * dt);
    view_text(v, "Elapsed", x, 168.0f, 22.0f, VIEW_MUTED);
    snprintf(buf, sizeof(buf), "%02d:%02d:%02d", s / 3600, s / 60 % 60, s % 60);
    view_text(v, buf, x, 196.0f, 46.0f, VIEW_INK);
    DrawRectangle((int)x, 254, (int)w, 3, VIEW_FAINT);
    DrawRectangle((int)x, 254, (int)(w * view_clamp(hours / hours_end, 0.0f, 1.0f)), 3, VIEW_INK);

    view_text(v, "Catalogue mean uncertainty", x, 306.0f, 22.0f, VIEW_MUTED);
    snprintf(buf, sizeof(buf), mean_u < 10.0f ? "%.2f km" : "%.1f km", mean_u);
    view_text(v, buf, x, 334.0f, 64.0f, VIEW_INK);
    view_chart(v, (Rectangle){x + 56.0f, 430.0f, w - 56.0f, 280.0f}, hours_end);

    view_text(v, "Uncertainty of each object (km)", x, 786.0f, 22.0f, VIEW_MUTED);
    for (int i = 0; i < (int)w; i++)
        DrawRectangle((int)x + i, 820, 1, 14, view_ramp(powf(10.0f, -1.0f + 3.0f * (float)i / w)));
    const char* ticks[4] = {"0.1", "1", "10", "100"};
    for (int k = 0; k < 4; k++) {
        float tw = view_text_width(v, ticks[k], 20.0f);
        view_text(v, ticks[k], x + w * (float)k / 3.0f - (k == 0 ? 0.0f : (k == 3 ? tw : 0.5f * tw)), 842.0f, 20.0f, VIEW_MUTED);
    }

    DrawCircle((int)x + 8, 912, 8.0f, VIEW_GOLD);
    snprintf(buf, sizeof(buf), "Measured at this step: %d", measured);
    view_text(v, buf, x + 28.0f, 900.0f, 24.0f, VIEW_INK);
    if (in_view >= 0) {
        snprintf(buf, sizeof(buf), "In view of a sensor: %s (bright)", view_count(in_view));
        view_text(v, buf, x + 28.0f, 936.0f, 24.0f, VIEW_MUTED);
    }
    if (!v->frame_dir[0])
        view_text(v, "drag: rotate    wheel: zoom    space: spin    esc: quit", x, 1036.0f, 18.0f, VIEW_FAINT);
}

static void view_end(Viewer* v) {
    if (v->frame_dir[0]) {
        rlDrawRenderBatchActive();
        Image img = LoadImageFromScreen();
        ExportImage(img, TextFormat("%s/%06d.png", v->frame_dir, v->frame++));
        UnloadImage(img);
    }
    EndDrawing();
}

#endif
