#pragma once
#include <stacking_core/cuda/packed.hpp>

namespace stacking_core {
struct grasp_problem_t;
struct grasp_generation_config_t;
} // namespace stacking_core

namespace stacking_core::cuda_detail {
inline constexpr int grasp_max_target_slots = 32;
inline constexpr int grasp_max_target_pairs = 128;
inline constexpr int grasp_max_planes = 16;

enum class grasp_role_e : int { none, pad, tooth };

// One closed-hand geometry against the target. Its pairs are consecutive
// target queries in target geometry order; assembly keeps the first
// smallest gap. Hand geometries without a supported pair have no slot.
struct grasp_target_slot_t {
  int body = 0, pair_offset = 0, pair_count = 0;
  grasp_role_e role = grasp_role_e::none;
  int left = 0, order = 0, enforce = 0, force = 0;
};

struct grasp_cost_t {
  float antipodal_normal = 0, antipodal_position = 0, align = 0, enclosure = 0,
        radial_distance = 0, center_distance = 0, contact = 0, teeth_fit = 0,
        teeth_align = 0, flatness = 0;
};

struct grasp_score_t {
  float center_distance = 0, align = 0, enclosure = 0, radial_distance = 0,
        teeth_gap = 0, teeth_fit = 0, teeth_align = 0;
};

// The problem constants of assemble_grasp_evaluation, in the frame of the
// first phase.
struct grasp_assembly_t {
  int slot_count = 0, pair_count = 0, plane_count = 0;
  grasp_target_slot_t slots[grasp_max_target_slots];
  // Position of each pair's target geometry.
  float pair_center[grasp_max_target_pairs][3] = {};
  float target_position[3] = {};
  // Plane normals of every phase, rotated into the first phase as the
  // target moves between them.
  float plane_normal[grasp_max_planes][3] = {};
  grasp_cost_t cost;
  grasp_score_t score;
  float separate_margin = 0, contact_margin = 0, opening_lower = 0, opening_upper = 0;
  // The cone_admm force term; the solver itself takes grasp_force_params_t.
  int force_enabled = 0;
  float force_weight[6] = {};
  float wrench[5][6] = {};
  float rho = 0, complementarity = 0;
};

// Throws std::invalid_argument when the target or planes exceed the fixed
// sizes, or when the force term is enabled with a solver other than
// cone_admm.
[[nodiscard]] grasp_assembly_t pack_grasp_assembly(grasp_problem_t const& problem,
                                                   grasp_generation_config_t const& config);

} // namespace stacking_core::cuda_detail
