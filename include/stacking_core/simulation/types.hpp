#pragma once

#include <stacking_core/contact.hpp>
#include <stacking_core/scene/snapshot.hpp>

#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace stacking_core {

enum class simulation_contact_model_e {
  single_point,
  limit_surface_4d,
  // limit_surface_4d plus tipping moments about the patch axes, bounded so
  // the center of pressure stays inside the estimated contact patch.
  limit_surface_6d,
  // Experimental, CPU only: the point cone plus a second cone at the support
  // points predicted after the step, ds/dq = Jc + ds/dn * dn/dq. Pairs
  // without support derivatives use single_point.
  extended_6d,
  // Experimental, CPU only: the point cone plus a cone at the material points
  // that will be the contact points after the step, predicted from the
  // incoming velocity. Pairs without support derivatives use single_point.
  lookahead_6d,
};

struct simulation_solver_config_t {
  // Reference scale used to normalise constraint rows against the body mass.
  // It does not regularise the velocity solve: the mass matrix does that, so
  // this value no longer damps motion.
  Scalar constraint_scale_reference = 1e-3;
  Scalar beta_init = 1.0;
  int beta_update_interval = 30;
  Scalar beta_min = 1e-4;
  Scalar beta_max = 1e4;
  int max_iters = 2000;
  Scalar tol_abs = 1e-4;
  Scalar tol_rel = 1e-5;
  int stagnation_window = 50;
  Scalar stagnation_tol = 0.01;
  Scalar stagnation_min_metric = 0.0;
  Scalar stagnation_headroom = 1.5;
  Scalar stagnation_max_metric = 10.0;
};

struct simulation_contact_config_t {
  simulation_contact_model_e model =
    simulation_contact_model_e::single_point;
  Scalar error_reduction_ratio = 0.2;
  // Per-body override of error_reduction_ratio. A contact uses the larger of
  // its two bodies' ratios, so a group of bodies only loses penetration
  // correction among themselves; contacts against unlisted bodies keep the
  // default. Bodies absent from the map use error_reduction_ratio.
  std::map<EntityId, Scalar> body_error_reduction_ratio;
  Scalar detection_margin = 0.1;
  Scalar patch_eps = 1e-4;
  Scalar patch_damping = 1e-10;
  // Experimental extended_6d: cap each tangential curvature radius of ds/dn
  // by the contact patch radius along its eigen-direction.
  bool extended_patch_cap = false;
  limit_surface_projection_config_t projection;
};

struct simulation_config_t {
  Vector3 gravity = Vector3 {0.0, 0.0, -9.81};
  // Implicit viscous decay rates in 1/s, independent of constraint scaling.
  // The scalar is the fallback for either unset component (legacy profiles).
  Scalar damping = 0.0;
  // Linear damping acts on COM translation; angular damping on rotation about
  // the COM. Offset-COM coupling is retained in the generalized damping matrix.
  std::optional<Scalar> linear_damping;
  std::optional<Scalar> angular_damping;
  simulation_contact_config_t contact;
  simulation_solver_config_t solver;
};

struct simulation_solver_stats_t {
  int iters = 0;
  bool converged = true;
  // Infinity norms after the final complete sweep. Primal is the contact
  // impulse change / beta, with contact-row scaling undone; dual is the
  // per-body momentum residual M*v - p - sum J_scaled' * impulse_scaled.
  Scalar primal_residual = 0.0;
  Scalar dual_residual = 0.0;
};

struct simulation_result_t {
  std::shared_ptr<SceneSnapshot const> snapshot;
  std::vector<contact_t> contacts;
  simulation_solver_stats_t solver;
};

}  // namespace stacking_core
