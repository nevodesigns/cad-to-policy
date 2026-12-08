// grasp_bench: high-throughput randomized grasp-hold benchmark for the SO-101 (MuJoCo C API).
//
// Usage: grasp_bench <scene.xml> [trials=200] [seed=1] [out.csv]
//
// Per trial:
//   1. randomize object scale (0.8-1.3x), mass (20-100 g) and placement offset between the open jaws
//   2. close the jaw (gravity off), let it settle
//   3. gravity on, then a fast transfer move (base yaw + shoulder) and a shake
//   4. track object position in the gripper frame; slip = max deviation from the post-grasp position
// A trial passes if the max slip stays under 10 mm; it is a drop if slip exceeds 30 mm.

#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kPassMm = 10.0;
constexpr double kDropMm = 30.0;

int idBySuffix(const mjModel* m, mjtObj type, int count, const char* suffix) {
  const size_t ls = std::strlen(suffix);
  for (int i = 0; i < count; ++i) {
    const char* n = mj_id2name(m, type, i);
    if (!n) continue;
    const size_t ln = std::strlen(n);
    if (ln >= ls && std::strcmp(n + ln - ls, suffix) == 0) return i;
  }
  std::fprintf(stderr, "not found: %s\n", suffix);
  std::exit(2);
}

void step(const mjModel* m, mjData* d, double seconds) {
  const int n = static_cast<int>(seconds / m->opt.timestep);
  for (int i = 0; i < n; ++i) mj_step(m, d);
}

// object position expressed in the gripper body frame
void relPos(const mjData* d, int gripBody, int objBody, double out[3]) {
  double diff[3];
  mju_sub3(diff, d->xpos + 3 * objBody, d->xpos + 3 * gripBody);
  mju_mulMatTVec(out, d->xmat + 9 * gripBody, diff, 3, 3);
}

// half-extent of an oriented box (rotation R, half-sizes h) along unit axis a
double boxExtent(const double* R, const double* h, const double* a) {
  double e = 0;
  for (int k = 0; k < 3; ++k) e += h[k] * std::fabs(R[0 + k] * a[0] + R[3 + k] * a[1] + R[6 + k] * a[2]);
  return e;
}

double smoothstep(double t) { t = std::clamp(t, 0.0, 1.0); return t * t * (3 - 2 * t); }

struct Ids {
  int jaw, base, shoulder, fixedPad, movingPad, gripBody, objBody, objGeom, objQpos, objDof;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s scene.xml [trials] [seed] [out.csv]\n", argv[0]);
    return 1;
  }
  const int trials = argc > 2 ? std::atoi(argv[2]) : 200;
  const unsigned seed = argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : 1u;
  FILE* csv = argc > 4 ? std::fopen(argv[4], "w") : nullptr;

  char err[1000] = "";
  mjModel* m = mj_loadXML(argv[1], nullptr, err, sizeof(err));
  if (!m) { std::fprintf(stderr, "load error: %s\n", err); return 1; }
  mjData* d = mj_makeData(m);

  Ids id{};
  id.jaw = idBySuffix(m, mjOBJ_ACTUATOR, m->nu, "___6");
  id.base = idBySuffix(m, mjOBJ_ACTUATOR, m->nu, "___1");
  id.shoulder = idBySuffix(m, mjOBJ_ACTUATOR, m->nu, "___2");
  id.fixedPad = idBySuffix(m, mjOBJ_GEOM, m->ngeom, "fixed_finger_pad");
  id.movingPad = idBySuffix(m, mjOBJ_GEOM, m->ngeom, "moving_finger_pad");
  id.gripBody = m->geom_bodyid[id.fixedPad];
  id.objBody = idBySuffix(m, mjOBJ_BODY, m->nbody, "obj");
  id.objGeom = idBySuffix(m, mjOBJ_GEOM, m->ngeom, "obj_geom");
  const int objJnt = m->body_jntadr[id.objBody];
  id.objQpos = m->jnt_qposadr[objJnt];
  id.objDof = m->jnt_dofadr[objJnt];

  // nominal object properties to scale from
  double size0[3]; mju_copy3(size0, m->geom_size + 3 * id.objGeom);
  const double mass0 = m->body_mass[id.objBody];
  double inertia0[3]; mju_copy3(inertia0, m->body_inertia + 3 * id.objBody);
  const bool isBox = m->geom_type[id.objGeom] == mjGEOM_BOX;
  const double jawOpen = 1.2, jawClosed = m->actuator_ctrlrange[2 * id.jaw];

  std::mt19937 rng(seed);
  auto U = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };

  if (csv) std::fprintf(csv, "trial,scale,mass_g,off_close_mm,off_depth_mm,off_side_mm,move_s,base_rad,captured,max_slip_mm,final_slip_mm,pass,drop\n");

  int passes = 0, drops = 0, skipped = 0, misses = 0;
  double slipSum = 0;
  for (int t = 0; t < trials; ++t) {
    mj_resetData(m, d);

    // --- randomize object
    const bool nominal = std::getenv("GB_NOMINAL") != nullptr;
    double s = U(0.8, 1.3);
    double mass = U(0.02, 0.10);
    if (nominal) { s = 1.0; mass = mass0; }
    for (int k = 0; k < 3; ++k) m->geom_size[3 * id.objGeom + k] = size0[k] * s;
    const double* gs = m->geom_size + 3 * id.objGeom;
    m->geom_rbound[id.objGeom] = isBox ? std::sqrt(gs[0]*gs[0] + gs[1]*gs[1] + gs[2]*gs[2])
                                       : std::sqrt(gs[0]*gs[0] + gs[1]*gs[1]);
    for (int k = 0; k < 3; ++k) m->geom_aabb[6 * id.objGeom + 3 + k] = isBox ? gs[k] : (k < 2 ? gs[0] : gs[1]);
    m->body_mass[id.objBody] = mass;
    for (int k = 0; k < 3; ++k) m->body_inertia[3 * id.objBody + k] = inertia0[k] * (mass / mass0) * s * s;

    // --- open jaw, gravity off
    m->opt.gravity[2] = 0;
    d->ctrl[id.jaw] = jawOpen;
    step(m, d, 0.8);

    // --- place object in the real jaw gap (V-shaped for a hinge gripper)
    double ft[6];
    mj_geomDistance(m, d, id.fixedPad, id.movingPad, 0.3, ft);  // closest surface points
    double u[3]; mju_sub3(u, ft + 3, ft);  // closing axis: fixed pad -> moving pad
    mju_normalize3(u);
    double c0[3]; mju_add3(c0, ft, ft + 3); mju_scl3(c0, c0, 0.5);
    double v[3] = {d->geom_xmat[9 * id.fixedPad + 2], d->geom_xmat[9 * id.fixedPad + 5],
                   d->geom_xmat[9 * id.fixedPad + 8]};  // fixed pad long axis
    mju_addToScl3(v, u, -mju_dot3(v, u));
    mju_normalize3(v);
    double toC0[3]; mju_sub3(toC0, c0, d->xpos + 3 * id.gripBody);
    if (mju_dot3(v, toC0) < 0) mju_scl3(v, v, -1);  // point v toward the fingertips
    double w[3]; mju_cross(w, u, v);
    // centre c0 laterally on the pads' mid-plane (closest points can sit on a pad edge)
    {
      double pmid[3]; mju_add3(pmid, d->geom_xpos + 3 * id.fixedPad, d->geom_xpos + 3 * id.movingPad);
      mju_scl3(pmid, pmid, 0.5);
      double diff[3]; mju_sub3(diff, pmid, c0);
      mju_addToScl3(c0, w, mju_dot3(diff, w));
    }

    bool placed = false;
    double oc = 0, od = 0, os = 0;
    for (int attempt = 0; attempt < 80 && !placed; ++attempt) {
      oc = U(-0.008, 0.008); od = U(-0.02, 0.045); os = U(-0.004, 0.004);
      if (nominal) { oc = 0; od = 0.02; os = 0; }
      double pos[3]; mju_copy3(pos, c0);
      mju_addToScl3(pos, u, oc); mju_addToScl3(pos, v, od); mju_addToScl3(pos, w, os);
      mju_copy3(d->qpos + id.objQpos, pos);
      d->qpos[id.objQpos + 3] = 1; d->qpos[id.objQpos + 4] = d->qpos[id.objQpos + 5] = d->qpos[id.objQpos + 6] = 0;
      mju_zero(d->qvel + id.objDof, 6);
      mj_forward(m, d);
      placed = true;
      for (int c = 0; c < d->ncon && placed; ++c) {  // reject any initial overlap with the object
        const mjContact& con = d->contact[c];
        if ((con.geom[0] == id.objGeom || con.geom[1] == id.objGeom) && con.dist < 0.0005) placed = false;
      }
      // must sit between the pads, close enough for both to reach it
      if (placed) {
        double tmp[6];
        if (mj_geomDistance(m, d, id.objGeom, id.fixedPad, 0.1, tmp) > 0.025 ||
            mj_geomDistance(m, d, id.objGeom, id.movingPad, 0.1, tmp) > 0.025) placed = false;
      }
    }
    if (!placed) { ++skipped; continue; }

    // --- close and settle
    d->ctrl[id.jaw] = jawClosed;
    step(m, d, 0.8);
    // captured = object touches a geom on the fixed side AND one on the jaw
    bool touchFixed = false, touchJaw = false;
    const int jawBody = m->geom_bodyid[id.movingPad];
    for (int c = 0; c < d->ncon; ++c) {
      const mjContact& con = d->contact[c];
      int other = con.geom[0] == id.objGeom ? con.geom[1] : (con.geom[1] == id.objGeom ? con.geom[0] : -1);
      if (other < 0) continue;
      if (m->geom_bodyid[other] == id.gripBody) touchFixed = true;
      if (m->geom_bodyid[other] == jawBody) touchJaw = true;
    }
    const bool captured = touchFixed && touchJaw;
    if (std::getenv("GB_DEBUG"))
      std::fprintf(stderr, "trial %d after close: qacc-warn %d ncon %d jaw %.3f\n", t,
                   d->warning[mjWARN_BADQACC].number, d->ncon,
                   d->qpos[m->jnt_qposadr[m->actuator_trnid[2 * id.jaw]]]);
    double r0[3]; relPos(d, id.gripBody, id.objBody, r0);

    // --- gravity on, fast transfer + shake
    m->opt.gravity[2] = -9.81;
    double maxSlip = 0;
    auto track = [&]() {
      double r[3]; relPos(d, id.gripBody, id.objBody, r);
      double dv[3]; mju_sub3(dv, r, r0);
      maxSlip = std::max(maxSlip, 1000 * mju_norm3(dv));
    };
    const int n05 = static_cast<int>(0.5 / m->opt.timestep);
    for (int i = 0; i < n05; ++i) { mj_step(m, d); track(); }

    const double T = U(0.35, 0.9);
    const double baseTarget = U(-1.3, 1.3);
    const int nMove = static_cast<int>(T / m->opt.timestep);
    for (int i = 0; i < nMove; ++i) {
      const double a = smoothstep(static_cast<double>(i) / nMove);
      d->ctrl[id.base] = baseTarget * a;
      d->ctrl[id.shoulder] = -0.8 * a;
      mj_step(m, d); track();
    }
    const int nShake = static_cast<int>(1.0 / m->opt.timestep);
    for (int i = 0; i < nShake; ++i) {
      d->ctrl[id.base] = baseTarget + 0.3 * std::sin(2 * kPi * 2.0 * i * m->opt.timestep);
      mj_step(m, d); track();
    }
    for (int i = 0; i < n05; ++i) { mj_step(m, d); track(); }

    double r[3]; relPos(d, id.gripBody, id.objBody, r);
    double dv[3]; mju_sub3(dv, r, r0);
    const double finalSlip = 1000 * mju_norm3(dv);
    const bool drop = maxSlip > kDropMm;
    const bool pass = captured && maxSlip < kPassMm;
    passes += pass; drops += drop; misses += !captured; slipSum += std::min(maxSlip, 100.0);

    if (csv) std::fprintf(csv, "%d,%.3f,%.1f,%.2f,%.2f,%.2f,%.3f,%.3f,%d,%.2f,%.2f,%d,%d\n", t, s, mass * 1000,
                          oc * 1000, od * 1000, os * 1000, T, baseTarget, captured, maxSlip, finalSlip, pass, drop);
    if (std::getenv("GB_DEBUG"))
      std::fprintf(stderr, "trial %d unstable-warnings: qacc %d qvel %d qpos %d | captured %d slip %.1f\n", t,
                   d->warning[mjWARN_BADQACC].number, d->warning[mjWARN_BADQVEL].number,
                   d->warning[mjWARN_BADQPOS].number, captured, maxSlip);
  }

  const int valid = trials - skipped;
  std::printf("%s | valid %d/%d | pass %.1f%% | miss %.1f%% | drop %.1f%% | mean max-slip %.1f mm\n", argv[1],
              valid, trials, valid ? 100.0 * passes / valid : 0.0, valid ? 100.0 * misses / valid : 0.0,
              valid ? 100.0 * drops / valid : 0.0, valid ? slipSum / valid : 0.0);
  if (csv) std::fclose(csv);
  mj_deleteData(d);
  mj_deleteModel(m);
  return 0;
}
