// cup_bench: off-centre paper cup pick for the SO-101 (MuJoCo C API + IK from so101.hpp).
//
// Usage: cup_bench <scene_cup.xml> [trials=200] [seed=1] [out.csv|-] [pos_noise_mm=10]
//                  [grip_torque_Nm=0.3] [wall_k_N_per_m=300] [crush_mm=3]
//
// The scene comes from scripts/make_cup_variants.py: a free cup body "obj" whose wall is made of
// sprung panels (slide joints "cup_wall_i", + = dent inward). Per trial:
//   1. random cup position on the table in front of the robot
//   2. "perception" noise: the planner sees the cup with a position error (uniform +-pos_noise per axis)
//   3. IK pre-grasp 8 cm above, fingers down, jaw fully open; descend; close with the gripper torque
//      limited to grip_torque (a simple grip-force setting)
//   4. lift 7 cm, fast base swing, shake
// Outcomes: captured, lifted, held (still in the gripper after swing and shake, slip < 15 mm),
//           max wall dent (mm) over the trial, peak panel spring force (N), crushed (dent > crush_mm),
//           ok = held and not crushed.

#include "so101.hpp"

#include <algorithm>
#include <random>
#include <string>
#include <vector>

using namespace so101;

namespace {
constexpr double kPi = 3.14159265358979323846;

// trajectory dump (GB_DUMP=<trial> GB_DUMP_FILE=<csv>): time + qpos every 10 steps, for rendering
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
  double q[6];
  const double* jawRef = nullptr;   // v4: live jaw command owned by the slip-adaptive grip (overrides moveTo's jaw)
  template <class F>
  void hold(double seconds, F onStep) {
    const int n = static_cast<int>(seconds / m->opt.timestep);
    for (int i = 0; i < n; ++i) {
      if (jawRef) d->ctrl[a.act[5]] = *jawRef;
      mj_step(m, d); onStep();
    }
  }
  template <class F>
  void moveTo(const double q5[5], double jaw, double seconds, F onStep) {
    double q0[6]; std::copy(q, q + 6, q0);
    const int n = std::max(1, static_cast<int>(seconds / m->opt.timestep));
    for (int i = 1; i <= n; ++i) {
      const double s = smoothstep(static_cast<double>(i) / n);
      for (int k = 0; k < 5; ++k) d->ctrl[a.act[k]] = q0[k] + (q5[k] - q0[k]) * s;
      d->ctrl[a.act[5]] = jawRef ? *jawRef : q0[5] + (jaw - q0[5]) * s;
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
    std::fprintf(stderr, "usage: %s scene_cup.xml [trials] [seed] [out.csv|-] [pos_noise_mm] [grip_torque_Nm] [wall_k] [crush_mm]\n", argv[0]);
    return 1;
  }
  const int trials = argc > 2 ? std::atoi(argv[2]) : 200;
  const unsigned seed = argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : 1u;
  FILE* csv = (argc > 4 && std::string(argv[4]) != "-") ? std::fopen(argv[4], "w") : nullptr;
  const double posNoise = (argc > 5 ? std::atof(argv[5]) : 10.0) / 1000.0;
  const double gripTorque = argc > 6 ? std::atof(argv[6]) : 0.3;
  const double wallK = argc > 7 ? std::atof(argv[7]) : 300.0;
  const double crushMm = argc > 8 ? std::atof(argv[8]) : 3.0;
  // grip control (env): GRIP_MODE=contact -> detect contact from jaw lag, then squeeze GRIP_SQUEEZE rad past it
  const bool gripContact = std::getenv("GRIP_MODE") && std::string(std::getenv("GRIP_MODE")) == "contact";
  const double gripSqueeze = std::getenv("GRIP_SQUEEZE") ? std::atof(std::getenv("GRIP_SQUEEZE")) : 0.05;
  const double gripSpeed = std::getenv("GRIP_SPEED") ? std::atof(std::getenv("GRIP_SPEED")) : 0.8;   // rad/s
  const double gripLag = std::getenv("GRIP_LAG") ? std::atof(std::getenv("GRIP_LAG")) : 0.04;       // rad
  // contact also detected when the jaw servo load exceeds GRIP_LOAD (N m); STS3215 servos report present load
  // v3: GRIP_TARGET (N m above free-motion load): close until the jaw servo load reaches it, then hold
  const double gripTarget = std::getenv("GRIP_TARGET") ? std::atof(std::getenv("GRIP_TARGET")) : 0.0;
  const double gripLoad = std::getenv("GRIP_LOAD") ? std::atof(std::getenv("GRIP_LOAD")) : 0.1;   // rise above free-motion load
  const bool debug = std::getenv("GB_DEBUG") != nullptr;
  // v4 slip-adaptive grip (GRIP_SLIP=1, needs GRIP_TARGET as the starting grip level): the cup position relative to
  // the gripper is tracked (as the wrist camera would, with SLIP_NOISE_MM noise); when it moves more than SLIP_MM
  // from the last seated position the grip level steps up by GRIP_STEP (N m), at most to GRIP_MAX.
  auto envd = [](const char* k, double dflt) { return std::getenv(k) ? std::atof(std::getenv(k)) : dflt; };
  const bool gripSlip = std::getenv("GRIP_SLIP") && std::atoi(std::getenv("GRIP_SLIP")) != 0;
  const double slipMm = envd("SLIP_MM", 2.0), slipNoiseMm = envd("SLIP_NOISE_MM", 0.5);
  const double gripStep = envd("GRIP_STEP", 0.05), gripMax = envd("GRIP_MAX", 0.45);
  std::mt19937 sensorRng(12345);   // separate stream so trial positions match v3 runs with the same seed
  std::normal_distribution<double> sensorN(0.0, 1.0);

  char err[1000] = "";
  mjModel* m = mj_loadXML(argv[1], nullptr, err, sizeof(err));
  if (!m) { std::fprintf(stderr, "load error: %s\n", err); return 1; }

  // wall panels: spring k, armature chosen so the panel mode stays near 150 rad/s at the scene timestep,
  // damping at 0.7 of critical. Quasi-static squeeze: dent ~ panel force / k.
  std::vector<int> wallQ, wallDof;
  const double omega = 150.0, armature = wallK / (omega * omega);
  for (int j = 0; j < m->njnt; ++j) {
    const char* nm = mj_id2name(m, mjOBJ_JOINT, j);
    if (nm && std::string(nm).rfind("cup_wall_", 0) == 0) {
      wallQ.push_back(m->jnt_qposadr[j]);
      const int dof = m->jnt_dofadr[j];
      wallDof.push_back(dof);
      m->jnt_stiffness[j] = wallK;
      m->qpos_spring[m->jnt_qposadr[j]] = 0;
      m->dof_armature[dof] = armature;
      m->dof_damping[dof] = 2 * 0.7 * std::sqrt(wallK * armature);
    }
  }
  if (wallQ.empty()) { std::fprintf(stderr, "no cup_wall_* joints in %s\n", argv[1]); return 1; }

  mjData* d = mj_makeData(m);
  mjData* scratch = mj_makeData(m);
  mj_setConst(m, d);

  const Arm a0 = makeArm(m, 1.2);
  const double jawMax = m->actuator_ctrlrange[2 * a0.act[5] + 1];   // fully open
  const Arm a = makeArm(m, jawMax);
  const double jawClosed = m->actuator_ctrlrange[2 * a.act[5]];
  m->actuator_forcerange[2 * a.act[5]] = -gripTorque;   // grip-force setting
  m->actuator_forcerange[2 * a.act[5] + 1] = gripTorque;
  m->actuator_forcelimited[a.act[5]] = 1;

  const int objBody = mustId(m, mjOBJ_BODY, m->nbody, "obj");
  const int objQ = m->jnt_qposadr[m->body_jntadr[objBody]];
  const int objV = m->jnt_dofadr[m->body_jntadr[objBody]];
  // cup height from the wall panels (body z of a panel = mid height)
  int wallJ0 = 0;
  for (int j = 0; j < m->njnt; ++j) if (m->jnt_qposadr[j] == wallQ[0]) { wallJ0 = j; break; }
  const int panel0 = m->jnt_bodyid[wallJ0];
  const double cupH = 2 * m->body_pos[3 * panel0 + 2];

  auto isCup = [&](int geom) {
    for (int b = m->geom_bodyid[geom]; b > 0; b = m->body_parentid[b]) if (b == objBody) return true;
    return false;
  };
  auto fingerSide = [&](int geom) {  // 1 = jaw, 2 = fixed finger, 0 = other
    for (int b = m->geom_bodyid[geom]; b > 0; b = m->body_parentid[b]) {
      if (b == a.jawBody) return 1;
      if (b == a.gripBody) return 2;
    }
    return 0;
  };

  // fixed-finger contact geom: the stock pad if it collides, otherwise the WG2 fixed shoe plate
  auto findSuffix = [&](const char* suf) {
    const std::string s(suf);
    for (int g = 0; g < m->ngeom; ++g) {
      const char* nm = mj_id2name(m, mjOBJ_GEOM, g);
      if (!nm) continue;
      const std::string n(nm);
      if (n.size() >= s.size() && n.compare(n.size() - s.size(), s.size(), s) == 0) return g;
    }
    return -1;
  };
  const int cupPad = findSuffix("cup1_fixed_pad_face");   // CUP1 pivot pad, if fitted
  const int fixedContact = cupPad >= 0 ? cupPad
      : (m->geom_contype[a.fixedPad] || m->geom_conaffinity[a.fixedPad]) ? a.fixedPad : findSuffix("wg1_fixed_plate");
  if (fixedContact < 0) { std::fprintf(stderr, "no fixed-finger contact geom\n"); return 1; }

  // cup rim radius, measured from the top edge of one wall panel with the cup at the origin
  double rimR = 0;
  {
    mj_resetData(m, scratch);
    mj_kinematics(m, scratch);
    int pg = -1;
    for (int g = 0; g < m->ngeom; ++g) if (m->geom_bodyid[g] == panel0) { pg = g; break; }
    const double* R = scratch->geom_xmat + 9 * pg;
    const double* c = scratch->geom_xpos + 3 * pg;
    const double hz = m->geom_size[3 * pg + 2];
    const double top[2] = {c[0] + R[2] * hz, c[1] + R[5] * hz};
    const double* cupP = scratch->xpos + 3 * objBody;
    rimR = std::hypot(top[0] - cupP[0], top[1] - cupP[1]) + m->geom_size[3 * pg];
  }
  const double clearMm = std::getenv("CUP_CLEAR_MM") ? std::atof(std::getenv("CUP_CLEAR_MM")) : 1.5;

  // horizontal TCP offset that puts the fixed finger's contact face clearMm outside the rim (jaw fully open)
  auto fixedFingerOffset = [&](const double q5[5], double off[2]) {
    for (int i = 0; i < 5; ++i) scratch->qpos[a.qadr[i]] = q5[i];
    scratch->qpos[a.qadr[5]] = jawMax;
    mj_kinematics(m, scratch);
    double p[3], dir[3]; tcpWorld(a, scratch, p, dir);
    double u[3]; mju_sub3(u, scratch->geom_xpos + 3 * a.fixedPad, scratch->geom_xpos + 3 * a.movingPad);
    u[2] = 0; mju_normalize3(u);
    const double* R = scratch->geom_xmat + 9 * fixedContact;
    const double* sz = m->geom_size + 3 * fixedContact;
    double rel[3]; mju_sub3(rel, scratch->geom_xpos + 3 * fixedContact, p);
    double s = mju_dot3(rel, u);
    for (int k = 0; k < 3; ++k) s -= std::fabs(R[k] * u[0] + R[3 + k] * u[1] + R[6 + k] * u[2]) * sz[k];
    const double shift = rimR + clearMm / 1000 - s;   // move the TCP along u by this much
    off[0] = shift * u[0]; off[1] = shift * u[1];
    if (std::getenv("GB_DEBUG"))
      std::fprintf(stderr, "  offset: rim %.1f mm, tcp->fixed face %.1f mm, shift %.1f mm, u (%.2f %.2f) tcpdir (%.2f %.2f %.2f)\n",
                   rimR * 1000, s * 1000, shift * 1000, u[0], u[1], dir[0], dir[1], dir[2]);
  };

  std::mt19937 rng(seed);
  auto U = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
  const double down[3] = {0, 0, -1};

  if (csv) std::fprintf(csv, "trial,x,y,err_x_mm,err_y_mm,ik_fail,captured,lifted,held,max_dent_mm,peak_panel_N,grip_N,crushed,ok\n");
  int valid = 0, ikFails = 0, nCap = 0, nLift = 0, nHeld = 0, nCrush = 0, nOk = 0;
  double sumDent = 0, sumGrip = 0, sumTight = 0, sumLevel = 0;
  std::vector<double> dents;

  const int dumpTrial = std::getenv("GB_DUMP") ? std::atoi(std::getenv("GB_DUMP")) : -1;
  mjcb_control = dumpCallback;
  for (int t = 0; t < trials; ++t) {
    if (gDump) { std::fclose(gDump); gDump = nullptr; }
    if (t == dumpTrial) gDump = std::fopen(std::getenv("GB_DUMP_FILE") ? std::getenv("GB_DUMP_FILE") : "dump.csv", "w");
    mj_resetData(m, d);
    const double r = U(0.16, 0.26), th = -kPi / 2 + U(-0.7, 0.7);   // robot faces -y at home
    const double ox = r * std::cos(th), oy = r * std::sin(th);
    d->qpos[objQ + 0] = ox; d->qpos[objQ + 1] = oy; d->qpos[objQ + 2] = 0.0005;
    d->qpos[objQ + 3] = 1; d->qpos[objQ + 4] = d->qpos[objQ + 5] = d->qpos[objQ + 6] = 0;
    mju_zero(d->qvel + objV, 6);

    Sim sim{m, d, a, {0, 0, 0, 0, 0, jawMax}};
    for (int k = 0; k < 6; ++k) { d->qpos[a.qadr[k]] = sim.q[k]; d->ctrl[a.act[k]] = sim.q[k]; }
    mj_forward(m, d);
    double maxDent = 0;
    auto watch = [&] { for (int q : wallQ) maxDent = std::max(maxDent, d->qpos[q]); };
    sim.hold(0.3, watch);
    maxDent = 0;  // ignore settling

    const double ex = U(-posNoise, posNoise), ey = U(-posNoise, posNoise);
    const double px = ox + ex, py = oy + ey;
    const double tcpZ = std::max(0.5 * cupH, a.tipExtent + 0.004);

    double target[3] = {px, py, tcpZ + 0.08};
    double oerr = 0, e1 = 1e9;
    double qPre[5] = {0, 0, 0, 0, 0};
    {
      const double rel = std::remainder(std::atan2(py, px) + kPi / 2, 2 * kPi);
      for (double sgn : {1.0, -1.0}) {
        double qs[5] = {std::clamp(sgn * rel, a.lo[0], a.hi[0]), 0.3, 0.3, 0.6, 0};
        double oe = 0;
        const double e = solveIK(m, scratch, a, target, down, qs, &oe);
        if (e + 0.01 * oe < e1 + 0.01 * oerr) { e1 = e; oerr = oe; std::copy(qs, qs + 5, qPre); }
      }
    }
    // place the fixed finger just outside the (seen) cup wall, then re-solve; two passes so the offset
    // matches the final wrist orientation
    double off[2] = {0, 0};
    for (int pass = 0; pass < 2; ++pass) {
      fixedFingerOffset(qPre, off);
      target[0] = px + off[0]; target[1] = py + off[1]; target[2] = tcpZ + 0.08;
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
      if (csv) std::fprintf(csv, "%d,%.3f,%.3f,%.1f,%.1f,1,0,0,0,0,0,0,0,0\n", t, ox, oy, ex * 1000, ey * 1000);
      continue;
    }
    // straight-down descent: IK waypoints every 1 cm so the fingers stay on a vertical line
    constexpr int kSteps = 8;
    double qWay[kSteps][5];
    {
      double qw[5]; std::copy(qPre, qPre + 5, qw);
      for (int i = 0; i < kSteps; ++i) {
        target[2] = tcpZ + 0.08 * (1.0 - static_cast<double>(i + 1) / kSteps);
        solveIK(m, scratch, a, target, down, qw);
        std::copy(qw, qw + 5, qWay[i]);
      }
      std::copy(qWay[kSteps - 1], qWay[kSteps - 1] + 5, qGrasp);
    }
    ++valid;

    sim.moveTo(qPre, jawMax, 1.2, watch);
    for (int i = 0; i < kSteps; ++i) sim.moveTo(qWay[i], jawMax, 0.8 / kSteps, watch);
    sim.hold(0.2, watch);
    if (debug) {
      double tp[3], td[3]; tcpWorld(a, d, tp, td);
      const double* fc = d->geom_xpos + 3 * fixedContact;
      std::fprintf(stderr, "  at grasp: tcp (%.3f %.3f %.3f) target (%.3f %.3f %.3f) fixed geom (%.3f %.3f %.3f) cup (%.3f %.3f) e %.1f %.1f %.1f mm\n",
                   tp[0], tp[1], tp[2], target[0], target[1], target[2], fc[0], fc[1], fc[2], d->xpos[3 * objBody], d->xpos[3 * objBody + 1],
                   e1 * 1000, e2 * 1000, e3 * 1000);
      std::fprintf(stderr, "  before close: cup z %.4f, contacts with cup:", d->xpos[3 * objBody + 2]);
      for (int c = 0; c < d->ncon; ++c) {
        const mjContact& con = d->contact[c];
        const int o = isCup(con.geom[0]) ? con.geom[1] : (isCup(con.geom[1]) ? con.geom[0] : -1);
        if (o >= 0 && fingerSide(o)) std::fprintf(stderr, " %s", mj_id2name(m, mjOBJ_GEOM, o));
      }
      std::fprintf(stderr, "\n");
    }
    double jawHold = jawClosed;   // jaw target kept during lift, swing and shake
    double contactQ = -1;         // jaw angle where contact was detected (contact mode)
    // v4 slip-adaptive state
    double jawCmd = 0, gripLevel = gripTarget, baseAvg = 0, seat[3] = {0, 0, 0};
    bool adaptOn = false, tightening = false;
    int nTight = 0, overCount = 0;
    long adaptStep = 0;
    const int camEvery = std::max(1, static_cast<int>(std::lround((1.0 / 30.0) / m->opt.timestep)));   // 30 Hz camera
    const double dqT = gripSpeed * m->opt.timestep;
    auto relCup = [&](double out[3]) {
      double diff[3]; mju_sub3(diff, d->xpos + 3 * objBody, d->xpos + 3 * a.gripBody);
      mju_mulMatTVec(out, d->xmat + 9 * a.gripBody, diff, 3, 3);
    };
    auto adapt = [&] {
      if (!adaptOn) return;
      if (tightening) {   // close further until the servo load reaches the new grip level
        const double load = std::fabs(d->actuator_force[a.act[5]]);
        if (load > baseAvg + gripLevel || jawCmd <= jawClosed) { tightening = false; relCup(seat); overCount = 0; }
        else jawCmd = std::max(jawClosed, jawCmd - dqT);
        return;
      }
      if (++adaptStep % camEvery) return;   // camera frame
      double rr[3]; relCup(rr);
      double dv[3]; mju_sub3(dv, rr, seat);
      for (double& v : dv) v += slipNoiseMm / 1000.0 * sensorN(sensorRng);
      overCount = 1000 * mju_norm3(dv) > slipMm ? overCount + 1 : 0;
      if (overCount >= 2 && gripLevel < gripMax - 1e-9) {   // two frames in a row: real slip, not noise
        gripLevel = std::min(gripMax, gripLevel + gripStep);
        tightening = true; ++nTight;
        if (debug) {
          double tr[3]; mju_sub3(tr, rr, seat);
          std::fprintf(stderr, "    slip %.1f mm (x %.1f y %.1f z %.1f, gripper frame) at t %.2f s cup z %.1f mm -> level %.2f\n",
                       1000 * mju_norm3(tr), 1000 * tr[0], 1000 * tr[1], 1000 * tr[2], d->time, 1000 * d->xpos[3 * objBody + 2], gripLevel);
        }
      }
    };
    auto watchA = [&] { watch(); adapt(); };
    if (gripContact) {
      // contact mode: ramp the jaw target slowly; when the measured jaw lags the target by more than
      // gripLag (rad) the fingers are blocked by the cup (STS3215 servos report present vs goal position).
      // Then hold the target gripSqueeze (rad) past the contact angle instead of fully closed.
      const int qJaw = a.qadr[5];
      double target = jawMax;
      const double dq = gripSpeed * m->opt.timestep;
      const int maxN = static_cast<int>((jawMax - jawClosed) / dq) + 1;
      // free-motion lag of a position servo with velocity damping: kv * speed / kp (plus friction / kp)
      const double kp = m->actuator_gainprm[mjNGAIN * a.act[5]];
      const double kv = -m->actuator_biasprm[mjNBIAS * a.act[5] + 2];
      const double freeLag = (kv * gripSpeed + m->dof_frictionloss[m->jnt_dofadr[m->actuator_trnid[2 * a.act[5]]]]) / kp;
      const int settle = static_cast<int>(0.4 / m->opt.timestep);   // skip the start-up load peak
      const int baseN = static_cast<int>(0.05 / m->opt.timestep);
      double baseLoad = 0; int nb = 0;
      for (int i = 0; i < maxN; ++i) {
        target = std::max(jawClosed, target - dq);
        d->ctrl[a.act[5]] = target;
        mj_step(m, d); watch();
        const bool lagHit = d->qpos[qJaw] - target > freeLag + gripLag;
        const double load = std::fabs(d->actuator_force[a.act[5]]);
        if (i > settle - baseN && i <= settle) { baseLoad += load; ++nb; }   // free-motion load baseline
        const bool loadHit = gripLoad > 0 && nb > 0 && load > baseLoad / nb + gripLoad;
        if (gripTarget > 0) {   // v3 grip-force mode: keep closing until the load reaches the target grip level
          if (i > settle && nb > 0 && load > baseLoad / nb + gripTarget) { contactQ = d->qpos[qJaw]; break; }
          continue;
        }
        if (i > settle && (lagHit || loadHit)) { contactQ = d->qpos[qJaw]; break; }
      }
      if (debug) std::fprintf(stderr, "  contact at jaw %.3f rad (free lag %.3f rad)\n", contactQ, freeLag);
      // v2: hold gripSqueeze past first contact. v3 (GRIP_TARGET): hold the target where the load reached the grip level,
      // which keeps that servo load (kp * lag) through the lift
      jawHold = contactQ < 0 ? jawClosed : (gripTarget > 0 ? target : std::max(jawClosed, contactQ - gripSqueeze));
      sim.q[5] = target;
      if (gripSlip && gripTarget > 0) {
        baseAvg = nb > 0 ? baseLoad / nb : 0;
        jawCmd = jawHold;
        sim.jawRef = &jawCmd;
      }
      sim.moveTo(qGrasp, jawHold, 0.3, watchA);
      sim.hold(0.4, watchA);
      if (gripSlip && gripTarget > 0) { relCup(seat); adaptOn = true; }   // watch for slip only once the cup has settled
      if (adaptOn) {
        // v4 test lift: raise 1 cm and pause; if the cup slipped (grip stepped up), set it back on the table,
        // let the tighter grip settle and try again (at most 6 tries), like a person re-gripping
        double qTest[5];
        for (int k = 0; k < 5; ++k) qTest[k] = qGrasp[k] + 0.15 * (qLift[k] - qGrasp[k]);
        auto finishTightening = [&] {
          for (int i = 0; tightening && i < static_cast<int>(1.0 / m->opt.timestep); ++i) {
            d->ctrl[a.act[5]] = jawCmd;
            mj_step(m, d); watchA();
          }
        };
        for (int tries = 0; tries < 6; ++tries) {
          relCup(seat); overCount = 0;
          const int before = nTight;
          sim.moveTo(qTest, jawHold, 0.4, watchA);
          sim.hold(0.25, watchA);
          finishTightening();
          if (nTight == before) break;   // no slip: the cup is seated
          adaptOn = false;
          sim.moveTo(qGrasp, jawHold, 0.3, watch);
          sim.hold(0.2, watch);
          adaptOn = true;
          // re-seat at the new grip level with the cup resting on the table
          tightening = true;
          finishTightening();
          sim.hold(0.2, watchA);
          if (gripLevel >= gripMax - 1e-9 && tries > 0 && nTight == before + 1) break;
        }
        relCup(seat); overCount = 0;
      }
    } else {
      sim.moveTo(qGrasp, jawClosed, 0.6, watch);
      // with a low torque limit the jaw closes slowly: wait until it stops (|qdot| < 0.02 rad/s for 0.2 s), max 3 s
      const int dofJaw = m->jnt_dofadr[m->actuator_trnid[2 * a.act[5]]];
      int still = 0;
      const int need = static_cast<int>(0.2 / m->opt.timestep), maxN = static_cast<int>(3.0 / m->opt.timestep);
      for (int i = 0; i < maxN && still < need; ++i) {
        mj_step(m, d); watch();
        still = std::fabs(d->qvel[dofJaw]) < 0.02 ? still + 1 : 0;
      }
    }

    bool touchFixed = false, touchJaw = false;
    double gripN = 0;
    for (int c = 0; c < d->ncon; ++c) {
      const mjContact& con = d->contact[c];
      int other = -1;
      if (isCup(con.geom[0])) other = con.geom[1];
      else if (isCup(con.geom[1])) other = con.geom[0];
      if (other < 0) continue;
      const int side = fingerSide(other);
      if (!side) continue;
      (side == 1 ? touchJaw : touchFixed) = true;
      mjtNum f6[6]; mj_contactForce(m, d, c, f6);
      if (side == 1) gripN += f6[0];   // normal force on the jaw side
    }
    const bool captured = touchFixed && touchJaw;
    if (debug) std::fprintf(stderr, "  start cup (%.3f %.3f) seen (%.3f %.3f)\n", ox, oy, px, py);
    if (debug) {
      double tcp[3], tdir[3]; tcpWorld(a, d, tcp, tdir);
      std::fprintf(stderr, "  after close: cup (%.3f %.3f %.3f) tcp (%.3f %.3f %.3f) jaw q %.3f\n", d->xpos[3*objBody], d->xpos[3*objBody+1],
                   d->xpos[3*objBody+2], tcp[0], tcp[1], tcp[2], d->qpos[a.qadr[5]]);
      for (int c = 0; c < d->ncon; ++c) {
        const mjContact& con = d->contact[c];
        if (!isCup(con.geom[0]) && !isCup(con.geom[1])) continue;
        const int o = isCup(con.geom[0]) ? con.geom[1] : con.geom[0];
        if (!fingerSide(o)) continue;
        mjtNum f6[6]; mj_contactForce(m, d, c, f6);
        std::fprintf(stderr, "    contact %s <-> %s  z %.1f mm  Fn %.2f N  normal (%.2f %.2f %.2f)\n", mj_id2name(m, mjOBJ_GEOM, con.geom[0]),
                     mj_id2name(m, mjOBJ_GEOM, con.geom[1]), 1000 * con.pos[2], f6[0], con.frame[0], con.frame[1], con.frame[2]);
      }
    }

    sim.moveTo(qLift, jawHold, 1.0, watchA);
    sim.hold(0.3, watchA);
    const bool lifted = d->xpos[3 * objBody + 2] > 0.035;

    auto rel = [&](double out[3]) {
      double diff[3]; mju_sub3(diff, d->xpos + 3 * objBody, d->xpos + 3 * a.gripBody);
      mju_mulMatTVec(out, d->xmat + 9 * a.gripBody, diff, 3, 3);
    };
    double r0[3]; rel(r0);
    double maxSlip = 0;
    auto track = [&] {
      watchA();
      double rr[3]; rel(rr);
      double dv[3]; mju_sub3(dv, rr, r0);
      maxSlip = std::max(maxSlip, 1000 * mju_norm3(dv));
    };
    double qSwing[5]; std::copy(qLift, qLift + 5, qSwing);
    qSwing[0] = std::clamp(qLift[0] + (qLift[0] > 0 ? -1.0 : 1.0), a.lo[0], a.hi[0]);
    sim.moveTo(qSwing, jawHold, U(0.4, 0.8), track);
    const int nShake = static_cast<int>(0.8 / m->opt.timestep);
    for (int i = 0; i < nShake; ++i) {
      d->ctrl[a.act[0]] = qSwing[0] + 0.25 * std::sin(2 * kPi * 2.5 * i * m->opt.timestep);
      mj_step(m, d); track();
    }
    sim.hold(0.3, track);
    const bool stillUp = d->xpos[3 * objBody + 2] > 0.03;
    const bool held = captured && lifted && stillUp && maxSlip < 15.0;
    const double dentMm = 1000 * maxDent;
    const bool crushed = dentMm > crushMm;
    const bool ok = held && !crushed;
    nCap += captured; nLift += lifted; nHeld += held; nCrush += crushed; nOk += ok;
    sumDent += dentMm; sumGrip += gripN; dents.push_back(dentMm);
    sumTight += nTight; sumLevel += gripLevel;
    if (debug && gripSlip) std::fprintf(stderr, "  v4: %d tightenings, final level %.2f N m\n", nTight, gripLevel);
    if (debug)
      std::fprintf(stderr, "t%d cap %d lift %d held %d dent %.2f mm grip %.2f N slip %.1f\n", t, captured, lifted, held, dentMm, gripN, maxSlip);
    if (csv) std::fprintf(csv, "%d,%.3f,%.3f,%.1f,%.1f,0,%d,%d,%d,%.3f,%.3f,%.3f,%d,%d\n", t, ox, oy, ex * 1000, ey * 1000,
                          captured, lifted, held, dentMm, wallK * maxDent, gripN, crushed, ok);
  }

  if (gDump) { std::fclose(gDump); gDump = nullptr; }
  std::sort(dents.begin(), dents.end());
  const double p95 = dents.empty() ? 0 : dents[static_cast<size_t>(0.95 * (dents.size() - 1))];
  const double v = valid ? valid : 1;
  std::printf("%s | noise %.0f mm | grip %.2f Nm | wall k %.0f N/m | valid %d (ik_fail %d) | captured %.1f%% | held %.1f%% | "
              "crushed %.1f%% | OK %.1f%% | dent mean %.2f p95 %.2f mm | grip mean %.2f N\n",
              argv[1], posNoise * 1000, gripTorque, wallK, valid, ikFails, 100 * nCap / v, 100 * nHeld / v,
              100 * nCrush / v, 100 * nOk / v, sumDent / v, p95, sumGrip / v);
  if (gripSlip)
    std::printf("v4 slip-adaptive: start %.2f, step %.2f, max %.2f N m, slip %.1f mm, noise %.1f mm | tightenings mean %.2f | "
                "final grip level mean %.3f N m\n", gripTarget, gripStep, gripMax, slipMm, slipNoiseMm, sumTight / v, sumLevel / v);
  if (csv) std::fclose(csv);
  mj_deleteData(scratch);
  mj_deleteData(d);
  mj_deleteModel(m);
  return 0;
}
