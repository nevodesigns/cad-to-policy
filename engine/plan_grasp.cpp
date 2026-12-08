// plan_grasp: print SO-101 joint targets (radians) for a top-down grasp of an object at (x, y).
// Usage: plan_grasp <scene.xml> <x> <y> <tcp_z> [lift_m=0.07]
// Output (one line each): pre, grasp, lift as 5 joint values; then jaw_open and jaw_closed.
#include "so101.hpp"

using namespace so101;

int main(int argc, char** argv) {
  if (argc < 5) { std::fprintf(stderr, "usage: %s scene.xml x y tcp_z [lift]\n", argv[0]); return 1; }
  const double x = std::atof(argv[2]), y = std::atof(argv[3]), z = std::atof(argv[4]);
  const double lift = argc > 5 ? std::atof(argv[5]) : 0.07;
  char err[1000] = "";
  mjModel* m = mj_loadXML(argv[1], nullptr, err, sizeof(err));
  if (!m) { std::fprintf(stderr, "%s\n", err); return 1; }
  mjData* s = mj_makeData(m);
  const double jawOpen = 1.2;
  const Arm a = makeArm(m, jawOpen);
  const double down[3] = {0, 0, -1};
  const double kPi = 3.14159265358979323846;
  const double rel = std::remainder(std::atan2(y, x) + kPi / 2, 2 * kPi);
  double best[5] = {0}, bestE = 1e9;
  for (double sgn : {1.0, -1.0}) {
    double q[5] = {std::clamp(sgn * rel, a.lo[0], a.hi[0]), 0.3, 0.3, 0.6, 0};
    const double t[3] = {x, y, z + 0.08};
    double oe = 0;
    const double e = solveIK(m, s, a, t, down, q, &oe);
    if (e + 0.01 * oe < bestE) { bestE = e + 0.01 * oe; std::copy(q, q + 5, best); }
  }
  double qg[5]; std::copy(best, best + 5, qg);
  const double tg[3] = {x, y, z};
  const double eg = solveIK(m, s, a, tg, down, qg);
  double ql[5]; std::copy(qg, qg + 5, ql);
  const double tl[3] = {x, y, z + lift};
  const double el = solveIK(m, s, a, tl, down, ql);
  auto pr = [](const char* n, const double* q) { std::printf("%s %.5f %.5f %.5f %.5f %.5f\n", n, q[0], q[1], q[2], q[3], q[4]); };
  pr("pre", best); pr("grasp", qg); pr("lift", ql);
  std::printf("jaw %.5f %.5f\n", jawOpen, m->actuator_ctrlrange[2 * a.act[5]]);
  std::printf("err_mm %.2f %.2f %.2f tip %.4f\n", bestE * 1000, eg * 1000, el * 1000, a.tipExtent);
  mj_deleteData(s); mj_deleteModel(m);
  return 0;
}
