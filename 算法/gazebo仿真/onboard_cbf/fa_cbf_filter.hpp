#pragma once

// Zero-heap-allocation onboard Dynamic Force-Angle Stability Margin & Rollover CBF
// Complies with AGTC AGENTS.md (C++20, no fast-math, finite-value safety guards).

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "fa_cbf_filter.hpp must not be compiled with -ffast-math or -ffinite-math-only"
#endif

#include <algorithm>
#include <array>
#include <cmath>

namespace agtc::safety {

inline constexpr double kGravity = 9.81;
inline constexpr double kHalfLengthM = 0.2975;
inline constexpr double kHalfWidthM = 0.205;
inline constexpr double kNominalCogHeightM = 0.205;
inline constexpr double kPi = 3.14159265358979323846;

struct ForceAngleState {
  double theta_fa_deg;
  double theta_fa_lat_deg;
  double theta_fa_lon_deg;
  double ltr;
};

struct CBFConfig {
  double v_max = 2.6;
  double v_min = -1.2;
  double omega_max = 2.6;
  double theta_min_deg = 15.0;
  double lookahead_s = 0.18;
  double dt_ctrl = 0.05;
  double max_accel_mps2 = 4.0;
  double max_decel_mps2 = 4.0;
  double critical_roll_deg = 24.0;
  double recovery_gain = 1.8;
  double roughness_speed_gain = 1.5;
  double slope_speed_gain = 1.3;
  double cog_height_est_m = 0.205;
};

struct CBFCommand {
  double v_safe;
  double omega_safe;
  bool intervened;
};

inline double deg2rad(double deg) { return deg * (kPi / 180.0); }
inline double rad2deg(double rad) { return rad * (180.0 / kPi); }

inline ForceAngleState compute_force_angle_margin(
    double roll,
    double pitch,
    double ax_world_body = 0.0,
    double ay_world_body = 0.0,
    double az_world_body = 0.0,
    double cx = 0.0,
    double cy = 0.0,
    double cz = 0.0,
    double half_length_m = kHalfLengthM,
    double half_width_m = kHalfWidthM,
    double base_height_m = kNominalCogHeightM) {
  if (!std::isfinite(roll) || !std::isfinite(pitch) || !std::isfinite(ax_world_body) ||
      !std::isfinite(ay_world_body) || !std::isfinite(az_world_body)) {
    return ForceAngleState{-90.0, -90.0, -90.0, 1.0};
  }

  const double c_p = std::cos(roll);
  const double s_p = std::sin(roll);
  const double c_t = std::cos(pitch);
  const double s_t = std::sin(pitch);

  const double gx = kGravity * s_t * c_p;
  const double gy = -kGravity * s_p;
  const double gz = -kGravity * c_t * c_p;

  const double frx = gx - ax_world_body;
  const double fry = gy - ay_world_body;
  const double frz = gz - az_world_body;

  const double z_ground = -base_height_m - cz;

  const std::array<std::array<double, 3>, 4> corners = {{
      {half_length_m - cx, half_width_m - cy, z_ground},
      {half_length_m - cx, -half_width_m - cy, z_ground},
      {-half_length_m - cx, -half_width_m - cy, z_ground},
      {-half_length_m - cx, half_width_m - cy, z_ground},
  }};

  std::array<double, 4> thetas{};
  for (int i = 0; i < 4; ++i) {
    const auto& p0 = corners[i];
    const auto& p1 = corners[(i + 1) % 4];
    double ax_e = p1[0] - p0[0];
    double ay_e = p1[1] - p0[1];
    double az_e = p1[2] - p0[2];
    const double elen = std::sqrt(ax_e * ax_e + ay_e * ay_e + az_e * az_e);
    ax_e /= elen;
    ay_e /= elen;
    az_e /= elen;

    const double p_dot_a = p1[0] * ax_e + p1[1] * ay_e + p1[2] * az_e;
    double lx = p1[0] - p_dot_a * ax_e;
    double ly = p1[1] - p_dot_a * ay_e;
    double lz = p1[2] - p_dot_a * az_e;
    const double lnorm = std::sqrt(lx * lx + ly * ly + lz * lz);

    const double f_dot_a = frx * ax_e + fry * ay_e + frz * az_e;
    double fx = frx - f_dot_a * ax_e;
    double fy = fry - f_dot_a * ay_e;
    double fz = frz - f_dot_a * az_e;
    const double fnorm = std::sqrt(fx * fx + fy * fy + fz * fz);

    if (lnorm < 1e-9 || fnorm < 1e-9) {
      thetas[i] = -90.0;
      continue;
    }

    lx /= lnorm;
    ly /= lnorm;
    lz /= lnorm;
    fx /= fnorm;
    fy /= fnorm;
    fz /= fnorm;

    const double cx_fl = fy * lz - fz * ly;
    const double cy_fl = fz * lx - fx * lz;
    const double cz_fl = fx * ly - fy * lx;
    const double sin_th = cx_fl * ax_e + cy_fl * ay_e + cz_fl * az_e;
    const double cos_th = fx * lx + fy * ly + fz * lz;
    thetas[i] = rad2deg(std::atan2(sin_th, cos_th));
  }

  const double theta_lat = std::min(thetas[3], thetas[1]);
  const double theta_lon = std::min(thetas[0], thetas[2]);
  const double theta_min = std::min(theta_lat, theta_lon);
  const double ltr = (frz < -0.5)
                         ? std::min(1.0, std::abs(fry * (-z_ground)) / (half_width_m * (-frz)))
                         : 1.0;

  return ForceAngleState{theta_min, theta_lat, theta_lon, ltr};
}

class DynamicRolloverCBF {
 public:
  explicit DynamicRolloverCBF(const CBFConfig& cfg = CBFConfig{}) : cfg_(cfg) {}

  static void estimate_terrain_metrics(
      const double* patch_9x9, double& slope_x_rad, double& slope_y_rad, double& rough_m) {
    if (patch_9x9 == nullptr) {
      slope_x_rad = 0.0;
      slope_y_rad = 0.0;
      rough_m = 0.0;
      return;
    }
    for (int i = 0; i < 81; ++i) {
      if (!std::isfinite(patch_9x9[i])) {
        slope_x_rad = 0.0;
        slope_y_rad = 0.0;
        rough_m = 0.0;
        return;
      }
    }
    auto at = [patch_9x9](int r, int c) -> double { return patch_9x9[r * 9 + c]; };

    double sum_gx = 0.0;
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 9; ++c) {
        sum_gx += (at(5 + r, c) - at(1 + r, c));
      }
    }
    const double gx = (sum_gx / 36.0) / (4.0 * 0.4);

    double sum_gy = 0.0;
    for (int r = 0; r < 9; ++r) {
      for (int c = 0; c < 4; ++c) {
        sum_gy += (at(r, c) - at(r, 5 + c));
      }
    }
    const double gy = (sum_gy / 36.0) / (5.0 * 0.3);

    double sum_sq = 0.0;
    int cnt = 0;
    for (int r = 3; r <= 7; ++r) {
      for (int c = 1; c <= 7; ++c) {
        const double lap = at(r, c) - 0.5 * (at(r - 1, c) + at(r + 1, c));
        sum_sq += lap * lap;
        ++cnt;
      }
    }
    slope_x_rad = std::atan(gx);
    slope_y_rad = std::atan(gy);
    rough_m = std::sqrt(sum_sq / static_cast<double>(cnt));
  }

  CBFCommand filter(
      double v_des,
      double omega_des,
      double roll,
      double pitch,
      double wx,
      double wy,
      double wz,
      double v_curr,
      const double* patch_9x9 = nullptr) const {
    if (!std::isfinite(v_des) || !std::isfinite(omega_des) || !std::isfinite(roll) ||
        !std::isfinite(pitch) || !std::isfinite(wx) || !std::isfinite(wy) ||
        !std::isfinite(wz) || !std::isfinite(v_curr)) {
      return CBFCommand{0.0, 0.0, true};
    }

    (void)patch_9x9;
    (void)wz;
    (void)v_curr;

    const double phi = std::clamp(roll, -1.35, 1.35);
    const double th = std::clamp(pitch, -1.35, 1.35);

    const double tilt = std::hypot(phi, th);
    const double v_scale = std::max(0.30, 1.0 - cfg_.slope_speed_gain * std::max(0.0, tilt - 0.12));
    const double v_cap = std::clamp(1.90 * v_scale, 0.55, cfg_.v_max);
    const double v_min_cap = -std::min(std::abs(cfg_.v_min), v_cap);

    double v_safe = std::clamp(v_des, v_min_cap, v_cap);
    double omega_safe = std::clamp(omega_des, -cfg_.omega_max, cfg_.omega_max);

    const double c_p = std::cos(phi);
    const double s_p = std::sin(phi);
    const double tan_min = std::tan(deg2rad(cfg_.theta_min_deg));
    const double h_c = cfg_.cog_height_est_m;
    const double denom = h_c + kHalfWidthM * tan_min;
    const double numer = std::max(0.0, kHalfWidthM - h_c * tan_min);
    const double f_y_lim =
        (numer / std::max(1e-6, denom)) * (kGravity * std::max(0.2, std::cos(th) * c_p));
    const double g_y = -kGravity * s_p;
    const double ay_min = g_y - f_y_lim;
    const double ay_max = g_y + f_y_lim;

    const double crit_rad = deg2rad(cfg_.critical_roll_deg);
    const double ay = v_safe * omega_safe;
    if (ay < ay_min || ay > ay_max) {
      if (ay_min <= 0.0 && 0.0 <= ay_max && std::abs(v_safe) > 1.35) {
        const double ay_clamped = std::clamp(ay, ay_min, ay_max);
        omega_safe = std::clamp(ay_clamped / v_safe, -cfg_.omega_max, cfg_.omega_max);
      } else if (phi > 0.0 && v_safe >= 0.0 && std::abs(phi) > crit_rad) {
        omega_safe = std::min(omega_safe, 0.0);
      } else if (phi < 0.0 && v_safe >= 0.0 && std::abs(phi) > crit_rad) {
        omega_safe = std::max(omega_safe, 0.0);
      }
    }

    if (std::abs(phi) > crit_rad) {
      const double dir_downslope = (phi > 0.0) ? -1.0 : 1.0;
      omega_safe = 0.70 * (dir_downslope * cfg_.recovery_gain) + 0.30 * omega_safe;
      v_safe = std::max(v_min_cap, std::min(v_safe, 1.10));
    }

    const bool intervened =
        (std::abs(v_safe - v_des) > 0.04) || (std::abs(omega_safe - omega_des) > 0.04);
    return CBFCommand{v_safe, omega_safe, intervened};
  }

 private:
  CBFConfig cfg_;
};

}  // namespace agtc::safety
