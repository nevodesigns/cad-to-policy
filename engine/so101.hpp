// so101.hpp: shared SO-101 helpers for the CAD to Policy C++ engine (MuJoCo C API).
//   - model lookups by name suffix (Cyberwave exports prefix every name with the twin UUID)
//   - a tool-centre point (TCP) between the finger pads, fixed in the gripper frame
//   - damped-least-squares inverse kinematics for position + finger pointing direction
#pragma once

#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace so101 {

inline int idBySuffix(const mjModel* m, mjtObj type, int count, const char* suffix) {
  const size_t ls = std::strlen(suffix);
  for (int i = 0; i < count; ++i) {
    const char* n = mj_id2name(m, type, i);
    if (!n) continue;
    const size_t ln = std::strlen(n);
    if (ln >= ls && std::strcmp(n + ln - ls, suffix) == 0) return i;
  }
  return -1;
}

inline int mustId(const mjModel* m, mjtObj type, int count, const char* suffix) {
  const int id = idBySuffix(m, type, count, suffix);
  if (id < 0) { std::fprintf(stderr, "not found: %s\n", suffix); std::exit(2); }
  return id;
}

struct Arm {
  int act[6];        // actuators for joints _1.._6 (index 5 = jaw)
  int qadr[6];       // qpos address of each joint
  int dadr[6];       // dof address of each joint
  double lo[6], hi[6];
  int fixedPad, movingPad, gripBody, jawBody;
  double tcpLocal[3];  // TCP in gripper body frame
  double dirLocal[3];  // finger pointing direction (toward tips) in gripper body frame
  double tipExtent;    // how far the fingertips reach beyond the TCP along dir (m)
};

// Build lookups and calibrate the TCP with the jaw at `jawOpen`.
inline Arm makeArm(const mjModel* m, double jawOpen) {
  Arm a{};
  const char* names[6] = {"___1", "___2", "___3", "___4", "___5", "___6"};
  for (int i = 0; i < 6; ++i) {
    a.act[i] = mustId(m, mjOBJ_ACTUATOR, m->nu, names[i]);
    const int j = m->actuator_trnid[2 * a.act[i]];
    a.qadr[i] = m->jnt_qposadr[j];
    a.dadr[i] = m->jnt_dofadr[j];
    a.lo[i] = m->jnt_range[2 * j];
    a.hi[i] = m->jnt_range[2 * j + 1];
  }
  a.fixedPad = mustId(m, mjOBJ_GEOM, m->ngeom, "fixed_finger_pad");
  a.movingPad = mustId(m, mjOBJ_GEOM, m->ngeom, "moving_finger_pad");
  a.gripBody = m->geom_bodyid[a.fixedPad];
  a.jawBody = m->geom_bodyid[a.movingPad];

  mjData* d = mj_makeData(m);
  d->qpos[a.qadr[5]] = jawOpen;
  mj_kinematics(m, d);
  const double* R = d->xmat + 9 * a.gripBody;
  const double* xg = d->xpos + 3 * a.gripBody;
  // TCP = midpoint of the two pad centres with the jaw open
  double mid[3];
  mju_add3(mid, d->geom_xpos + 3 * a.fixedPad, d->geom_xpos + 3 * a.movingPad);
  mju_scl3(mid, mid, 0.5);
  double diff[3]; mju_sub3(diff, mid, xg);
  mju_mulMatTVec(a.tcpLocal, R, diff, 3, 3);
  // finger direction = fixed pad long (z) axis, oriented away from the gripper body origin
  double dirW[3] = {d->geom_xmat[9 * a.fixedPad + 2], d->geom_xmat[9 * a.fixedPad + 5], d->geom_xmat[9 * a.fixedPad + 8]};
  if (mju_dot3(dirW, diff) < 0) mju_scl3(dirW, dirW, -1);
  mju_mulMatTVec(a.dirLocal, R, dirW, 3, 3);
  // fingertip reach beyond the TCP: fixed pad centre + half-length along dir, projected on dir
  double padC[3]; mju_sub3(padC, d->geom_xpos + 3 * a.fixedPad, mid);
  a.tipExtent = mju_dot3(padC, dirW) + m->geom_size[3 * a.fixedPad + 2];
  mj_deleteData(d);
  return a;
}

inline void tcpWorld(const Arm& a, const mjData* d, double p[3], double dir[3]) {
  const double* R = d->xmat + 9 * a.gripBody;
  double t[3];
  mju_mulMatVec(t, R, a.tcpLocal, 3, 3);
  mju_add3(p, d->xpos + 3 * a.gripBody, t);
  if (dir) mju_mulMatVec(dir, R, a.dirLocal, 3, 3);
}

// Solve joints _1.._5 so the TCP reaches `target` with fingers pointing along `want` (unit).
// `wristRoll` (rad) is added to joint _5 seed so callers can align the jaw with an object.
// Starts from q (5 values) and writes the solution back. Returns final position error (m).
inline double solveIK(const mjModel* m, mjData* scratch, const Arm& a, const double target[3], const double want[3],
                      double q[5], double* orientErr = nullptr, int iters = 300) {
  const int nv = m->nv;
  double* jacp = new double[3 * nv];
  double* jacr = new double[3 * nv];
  double posErr = 1e9, angErr = 1e9;
  const double lambda = 0.02, wOri = 0.15;
  for (int it = 0; it < iters; ++it) {
    for (int i = 0; i < 5; ++i) scratch->qpos[a.qadr[i]] = q[i];
    mj_kinematics(m, scratch);
    mj_comPos(m, scratch);
    double p[3], dir[3];
    tcpWorld(a, scratch, p, dir);
    double ep[3]; mju_sub3(ep, target, p);
    double eo[3]; mju_cross(eo, dir, want);  // rotation that turns dir toward want
    posErr = mju_norm3(ep);
    angErr = std::acos(std::clamp(mju_dot3(dir, want), -1.0, 1.0));
    if (posErr < 5e-4 && angErr < 0.02) break;
    mj_jac(m, scratch, jacp, jacr, p, a.gripBody);
    // J (6x5), e (6)
    double J[30], e[6] = {ep[0], ep[1], ep[2], wOri * eo[0], wOri * eo[1], wOri * eo[2]};
    for (int c = 0; c < 5; ++c) {
      const int dof = a.dadr[c];
      for (int r = 0; r < 3; ++r) {
        J[r * 5 + c] = jacp[r * nv + dof];
        J[(r + 3) * 5 + c] = wOri * jacr[r * nv + dof];
      }
    }
    // (J^T J + lambda^2 I) dq = J^T e
    double A[25] = {0}, b[5] = {0};
    for (int i = 0; i < 5; ++i) {
      for (int j = 0; j < 5; ++j)
        for (int r = 0; r < 6; ++r) A[i * 5 + j] += J[r * 5 + i] * J[r * 5 + j];
      A[i * 5 + i] += lambda * lambda;
      for (int r = 0; r < 6; ++r) b[i] += J[r * 5 + i] * e[r];
    }
    mju_cholFactor(A, 5, 0);
    double dq[5];
    mju_cholSolve(dq, A, b, 5);
    for (int i = 0; i < 5; ++i) {
      q[i] += std::clamp(dq[i], -0.15, 0.15);
      q[i] = std::clamp(q[i], a.lo[i], a.hi[i]);
    }
  }
  delete[] jacp;
  delete[] jacr;
  if (orientErr) *orientErr = angErr;
  return posErr;
}

inline double smoothstep(double t) { t = std::clamp(t, 0.0, 1.0); return t * t * (3 - 2 * t); }

}  // namespace so101
