// grasp_bench_v2: table-top pick benchmark for the SO-101 (MuJoCo C API + IK from so101.hpp).
//
// Usage: grasp_bench_v2 <scene.xml> [trials=200] [seed=1] [out.csv] [pos_noise_mm=5] [yaw_noise_deg=10]
//
// Per trial:
//   1. random object scale (0.8-1.2x), mass (20-80 g), position on the table in front of the robot, yaw
//   2. "perception" noise: the planner sees the object with a position error and a yaw error
//   3. IK pre-grasp 8 cm above the (noisy) object, fingers pointing down, jaw open; descend; close
//   4. lift 12 cm, then a fast base swing and a shake
// Outcomes: ik_fail (unreachable, excluded), captured (both fingers touch), lifted, pass (still held after swing).

#include "so101.hpp"

#include <random>
#include <string>

using namespace so101;

namespace {

constexpr double kPi = 3.14159265358979323846;

// trajectory dump (GB_DUMP=<trial> GB_DUMP_FILE=<csv>): qpos every 10 steps via the control callback
FILE* gDump = nullptr;
long gDumpStep = 0;
void dumpCallback(const mjModel* m, mjData* d) {
  if (!gDump || (gDumpStep++ % 10)) return;
  std::fprintf(gDump, "%.4f", d->time);
  for (int i = 0; i < m->nq; ++i) std::fprintf(gDump, ",%.6f", d->qpos[i]);
  std::fputc('\n', gDump);
}

struct Sim {
  const mjModel* m;
  mjData* d;
  const Arm& a;
  double q[6];  // current commanded joints

  void hold(double seconds) {
    const int n = static_cast<int>(seconds / m->opt.timestep);
    for (int i = 0; i < n; ++i) mj_step(m, d);
  }
  // move joints _1.._5 to q5 and the jaw to jaw over `seconds`, smoothstep profile
  template <class F>
  void moveTo(const double q5[5], double jaw, double seconds, F onStep) {
    double q0[6]; std::copy(q, q + 6, q0);
    const int n = std::max(1, static_cast<int>(seconds / m->opt.timestep));
    for (int i = 1; i <= n; ++i) {
      const double s = smoothstep(static_cast<double>(i) / n);
      for (int k = 0; k < 5; ++k) d->ctrl[a.act[k]] = q0[k] + (q5[k] - q0[k]) * s;
      d->ctrl[a.act[5]] = q0[5] + (jaw - q0[5]) * s;
      mj_step(m, d);
      onStep();
    }
    for (int k = 0; k < 5; ++k) q[k] = q5[k];
    q[5] = jaw;
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s scene.xml [trials] [seed] [out.csv] [pos_noise_mm] [yaw_noise_deg]\n", argv[0]);
    return 1;
  }
  const int trials = argc > 2 ? std::atoi(argv[2]) : 200;
  const unsigned seed = argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : 1u;
  FILE* csv = (argc > 4 && std::string(argv[4]) != "-") ? std::fopen(argv[4], "w") : nullptr;
  const double posNoise = (argc > 5 ? std::atof(argv[5]) : 5.0) / 1000.0;
  const double yawNoise = (argc > 6 ? std::atof(argv[6]) : 10.0) * kPi / 180.0;
  const bool debug = std::getenv("GB_DEBUG") != nullptr;

  char err[1000] = "";
  mjModel* m = mj_loadXML(argv[1], nullptr, err, sizeof(err));
  if (!m) { std::fprintf(stderr, "load error: %s\n", err); return 1; }
  mjData* d = mj_makeData(m);
  mjData* scratch = mj_makeData(m);

  const double jawOpen = 1.2;
  const Arm a = makeArm(m, jawOpen);
  const double jawClosed = m->actuator_ctrlrange[2 * a.act[5]];
  const int objBody = mustId(m, mjOBJ_BODY, m->nbody, "obj");
  const int objGeom = mustId(m, mjOBJ_GEOM, m->ngeom, "obj_geom");
  const int objQ = m->jnt_qposadr[m->body_jntadr[objBody]];
  const int objV = m->jnt_dofadr[m->body_jntadr[objBody]];
  const bool isBox = m->geom_type[objGeom] == mjGEOM_BOX;
  double size0[3]; mju_copy3(size0, m->geom_size + 3 * objGeom);
  const double mass0 = m->body_mass[objBody];
  double inertia0[3]; mju_copy3(inertia0, m->body_inertia + 3 * objBody);

  std::mt19937 rng(seed);
  auto U = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
  const double down[3] = {0, 0, -1};

  if (csv) std::fprintf(csv, "trial,scale,mass_g,x,y,yaw_deg,err_x_mm,err_y_mm,err_yaw_deg,ik_fail,captured,lifted,max_slip_mm,pass\n");
  int valid = 0, ikFails = 0, nCaptured = 0, nLifted = 0, nPass = 0;

  const int dumpTrial = std::getenv("GB_DUMP") ? std::atoi(std::getenv("GB_DUMP")) : -1;
  mjcb_control = dumpCallback;
  for (int t = 0; t < trials; ++t) {
    if (gDump) { std::fclose(gDump); gDump = nullptr; }
    if (t == dumpTrial) gDump = std::fopen(std::getenv("GB_DUMP_FILE") ? std::getenv("GB_DUMP_FILE") : "dump.csv", "w");
    mj_resetData(m, d);
    // --- object
    const bool fileMass = std::getenv("GB_FILE_MASS") != nullptr;  // keep the scene's own size/mass/inertia
    double s = U(0.8, 1.2), mass = U(0.02, 0.08);
    if (fileMass) { s = 1.0; mass = mass0; }
    for (int k = 0; k < 3; ++k) m->geom_size[3 * objGeom + k] = size0[k] * s;
    const double* gs = m->geom_size + 3 * objGeom;
    m->geom_rbound[objGeom] = isBox ? mju_norm3(gs) : std::sqrt(gs[0] * gs[0] + gs[1] * gs[1]);
    for (int k = 0; k < 3; ++k) m->geom_aabb[6 * objGeom + 3 + k] = isBox ? gs[k] : (k < 2 ? gs[0] : gs[1]);
    m->body_mass[objBody] = mass;
    for (int k = 0; k < 3; ++k) m->body_inertia[3 * objBody + k] = fileMass ? inertia0[k] : inertia0[k] * (mass / mass0) * s * s;
    mj_setConst(m, d);  // recompute derived constants after changing mass/size
    const double halfH = isBox ? gs[2] : gs[1];
    // place on the table in front of the robot (robot faces +x? use a ring and let IK decide reachability)
    const double r = U(0.16, 0.26), th = -kPi / 2 + U(-0.7, 0.7);  // robot faces -y at home
    const double ox = r * std::cos(th), oy = r * std::sin(th), yaw = U(-kPi / 4, kPi / 4);
    d->qpos[objQ + 0] = ox; d->qpos[objQ + 1] = oy; d->qpos[objQ + 2] = halfH + 0.0005;
    d->qpos[objQ + 3] = std::cos(yaw / 2); d->qpos[objQ + 4] = 0; d->qpos[objQ + 5] = 0; d->qpos[objQ + 6] = std::sin(yaw / 2);
    mju_zero(d->qvel + objV, 6);

    // --- robot starts at its home pose, jaw open
    Sim sim{m, d, a, {0, 0, 0, 0, 0, jawOpen}};
    for (int k = 0; k < 6; ++k) { d->qpos[a.qadr[k]] = sim.q[k]; d->ctrl[a.act[k]] = sim.q[k]; }
    mj_forward(m, d);
    sim.hold(0.3);

    // --- perception noise
    const double ex = U(-posNoise, posNoise), ey = U(-posNoise, posNoise), eyaw = U(-yawNoise, yawNoise);
    const double px = ox + ex, py = oy + ey;
    const double tcpZ = std::max(halfH * 1.2, a.tipExtent + 0.004);  // fingertips must clear the table

    // --- IK: pre-grasp then grasp (wrist roll chosen to align the closing axis with the seen yaw)
    double target[3] = {px, py, tcpZ + 0.08};
    double oerr = 0, e1 = 1e9;
    double qPre[5] = {0, 0, 0, 0, 0};
    {  // base yaw seed: the home pose faces -y; try both rotation senses and keep the better solution
      const double rel = std::remainder(std::atan2(py, px) + kPi / 2, 2 * kPi);
      for (double sgn : {1.0, -1.0}) {
        double qs[5] = {std::clamp(sgn * rel, a.lo[0], a.hi[0]), 0.3, 0.3, 0.6, 0};
        double oe = 0;
        const double e = solveIK(m, scratch, a, target, down, qs, &oe);
        if (e + 0.01 * oe < e1 + 0.01 * oerr) { e1 = e; oerr = oe; std::copy(qs, qs + 5, qPre); }
      }
    }
    // align the jaw: rotate joint _5 so the closing axis matches the seen object yaw (mod 90 deg for boxes)
    {
      double best = 1e9, bestQ = qPre[4];
      for (int k = -36; k <= 36; ++k) {
        double qq[5]; std::copy(qPre, qPre + 5, qq);
        qq[4] = std::clamp(qPre[4] + k * kPi / 72, a.lo[4], a.hi[4]);
        for (int i = 0; i < 5; ++i) scratch->qpos[a.qadr[i]] = qq[i];
        mj_kinematics(m, scratch);
        double u[3]; mju_sub3(u, scratch->geom_xpos + 3 * a.movingPad, scratch->geom_xpos + 3 * a.fixedPad);
        const double ang = std::atan2(u[1], u[0]);
        double dlt = std::remainder(ang - (yaw + eyaw), isBox ? kPi / 2 : 2 * kPi);
        if (!isBox) dlt = 0;  // cylinder: any roll is fine
        if (std::fabs(dlt) < best) { best = std::fabs(dlt); bestQ = qq[4]; }
      }
      qPre[4] = bestQ;
      e1 = solveIK(m, scratch, a, target, down, qPre, &oerr);
    }
    double qGrasp[5]; std::copy(qPre, qPre + 5, qGrasp);
    target[2] = tcpZ;
    double oerr2 = 0;
    const double e2 = solveIK(m, scratch, a, target, down, qGrasp, &oerr2);
    double qLift[5]; std::copy(qGrasp, qGrasp + 5, qLift);
    target[2] = tcpZ + 0.07;
    const double e3 = solveIK(m, scratch, a, target, down, qLift);
    if (e1 > 0.004 || e2 > 0.004 || e3 > 0.015 || oerr > 0.15 || oerr2 > 0.15) {
      ++ikFails;
      if (debug) std::fprintf(stderr, "t%d IKFAIL e1 %.1f e2 %.1f e3 %.1f mm ori %.2f %.2f rad obj (%.3f,%.3f) tcpZ %.3f tip %.3f\n", t, e1*1000, e2*1000, e3*1000, oerr, oerr2, ox, oy, tcpZ, a.tipExtent);
      if (csv) std::fprintf(csv, "%d,%.3f,%.1f,%.3f,%.3f,%.1f,%.1f,%.1f,%.1f,1,0,0,0,0\n", t, s, mass * 1000, ox, oy,
                            yaw * 180 / kPi, ex * 1000, ey * 1000, eyaw * 180 / kPi);
      continue;
    }
    ++valid;
    if (std::getenv("GB_AXES")) {  // report jaw axes vs radial direction at the grasp pose
      for (int i = 0; i < 5; ++i) scratch->qpos[a.qadr[i]] = qGrasp[i];
      scratch->qpos[a.qadr[5]] = jawOpen;
      mj_kinematics(m, scratch);
      double u[3]; mju_sub3(u, scratch->geom_xpos + 3 * a.movingPad, scratch->geom_xpos + 3 * a.fixedPad);
      mju_normalize3(u);
      const double rn = std::hypot(ox, oy);
      const double rad[3] = {ox / rn, oy / rn, 0};
      const double* R = scratch->geom_xmat + 9 * a.movingPad;
      std::fprintf(stderr, "closing-axis . radial = %+.2f  (u = %+.2f %+.2f %+.2f)  moving-pad x/y/z axes . radial = %+.2f %+.2f %+.2f\n",
                   mju_dot3(u, rad), u[0], u[1], u[2], R[0]*rad[0]+R[3]*rad[1], R[1]*rad[0]+R[4]*rad[1], R[2]*rad[0]+R[5]*rad[1]);
      const double* F = scratch->geom_xmat + 9 * a.fixedPad;
      std::fprintf(stderr, "  fixed-pad x/y/z axes . radial = %+.2f %+.2f %+.2f ; . closing = %+.2f %+.2f %+.2f\n",
                   F[0]*rad[0]+F[3]*rad[1], F[1]*rad[0]+F[4]*rad[1], F[2]*rad[0]+F[5]*rad[1],
                   F[0]*u[0]+F[3]*u[1]+F[6]*u[2], F[1]*u[0]+F[4]*u[1]+F[7]*u[2], F[2]*u[0]+F[5]*u[1]+F[8]*u[2]);
    }

    auto none = [] {};
    sim.moveTo(qPre, jawOpen, 1.2, none);
    sim.moveTo(qGrasp, jawOpen, 0.8, none);
    sim.hold(0.2);
    sim.moveTo(qGrasp, jawClosed, 0.6, none);
    sim.hold(0.3);

    bool touchFixed = false, touchJaw = false;
    for (int c = 0; c < d->ncon; ++c) {
      const mjContact& con = d->contact[c];
      const int other = con.geom[0] == objGeom ? con.geom[1] : (con.geom[1] == objGeom ? con.geom[0] : -1);
      if (other < 0) continue;
      // a finger contact may be on the finger body or on a welded child (bolt-on shoe)
      for (int b = m->geom_bodyid[other]; b > 0; b = m->body_parentid[b]) {
        if (b == a.jawBody) { touchJaw = true; break; }
        if (b == a.gripBody) { touchFixed = true; break; }
      }
    }
    const bool captured = touchFixed && touchJaw;

    sim.moveTo(qLift, jawClosed, 1.0, none);
    sim.hold(0.3);
    const bool lifted = d->xpos[3 * objBody + 2] > halfH + 0.035;

    // post-lift reference in gripper frame, then fast swing + shake
    auto rel = [&](double out[3]) {
      double diff[3]; mju_sub3(diff, d->xpos + 3 * objBody, d->xpos + 3 * a.gripBody);
      mju_mulMatTVec(out, d->xmat + 9 * a.gripBody, diff, 3, 3);
    };
    double r0[3]; rel(r0);
    double maxSlip = 0;
    auto track = [&] {
      double rr[3]; rel(rr);
      double dv[3]; mju_sub3(dv, rr, r0);
      maxSlip = std::max(maxSlip, 1000 * mju_norm3(dv));
    };
    double qSwing[5]; std::copy(qLift, qLift + 5, qSwing);
    qSwing[0] = std::clamp(qLift[0] + (qLift[0] > 0 ? -1.0 : 1.0), a.lo[0], a.hi[0]);
    sim.moveTo(qSwing, jawClosed, U(0.4, 0.8), track);
    const int nShake = static_cast<int>(0.8 / m->opt.timestep);
    for (int i = 0; i < nShake; ++i) {
      d->ctrl[a.act[0]] = qSwing[0] + 0.25 * std::sin(2 * kPi * 2.5 * i * m->opt.timestep);
      mj_step(m, d); track();
    }
    sim.hold(0.3); track();
    const bool stillUp = d->xpos[3 * objBody + 2] > 0.03;
    const bool pass = captured && lifted && stillUp && maxSlip < 15.0;
    nCaptured += captured; nLifted += lifted; nPass += pass;
    if (debug)
      std::fprintf(stderr, "t%d ik(%.1f,%.1f,%.1f mm) cap %d lift %d slip %.1f pass %d warn %d\n", t, e1 * 1000,
                   e2 * 1000, e3 * 1000, captured, lifted, maxSlip, pass, d->warning[mjWARN_BADQACC].number);
    if (csv) std::fprintf(csv, "%d,%.3f,%.1f,%.3f,%.3f,%.1f,%.1f,%.1f,%.1f,0,%d,%d,%.2f,%d\n", t, s, mass * 1000, ox, oy,
                          yaw * 180 / kPi, ex * 1000, ey * 1000, eyaw * 180 / kPi, captured, lifted, maxSlip, pass);
  }

  std::printf("%s | noise %.0f mm %.0f deg | valid %d (ik_fail %d) | captured %.1f%% | lifted %.1f%% | PASS %.1f%%\n",
              argv[1], posNoise * 1000, yawNoise * 180 / kPi, valid, ikFails,
              valid ? 100.0 * nCaptured / valid : 0.0, valid ? 100.0 * nLifted / valid : 0.0,
              valid ? 100.0 * nPass / valid : 0.0);
  if (csv) std::fclose(csv);
  mj_deleteData(scratch);
  mj_deleteData(d);
  mj_deleteModel(m);
  return 0;
}
