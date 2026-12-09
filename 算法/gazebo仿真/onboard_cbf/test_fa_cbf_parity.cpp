#include "fa_cbf_filter.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
  using namespace agtc::safety;
  DynamicRolloverCBF cbf;

  // Read binary double records from stdin:
  // each record = 8 inputs (v_des, omega_des, roll, pitch, wx, wy, wz, v_curr) + 81 patch doubles = 89 doubles
  std::vector<double> buf(89);
  while (std::fread(buf.data(), sizeof(double), 89, stdin) == 89) {
    const ForceAngleState fa = compute_force_angle_margin(buf[2], buf[3], 0.0, buf[0] * buf[1], 0.0);
    const CBFCommand cmd = cbf.filter(
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7], &buf[8]);
    double out[4] = {
        fa.theta_fa_deg,
        cmd.v_safe,
        cmd.omega_safe,
        cmd.intervened ? 1.0 : 0.0,
    };
    std::fwrite(out, sizeof(double), 4, stdout);
  }
  return 0;
}
