#pragma once
#include "../../cuda/math.cuh"
#include "assembly.hpp"
#include "grasp_force.cuh"
#include "hand.cuh"
#include <stacking_core/cuda/queries.hpp>

namespace stacking_core::cuda_detail {
// One inequality row: its value and gradient in the grasp variables.
struct grasp_row_t {
  float value = 0;
  mat_t<7> jac;
};

// A force contact on the target with its derivatives in the grasp variables.
struct grasp_force_feature_t {
  vec_t point, normal;
  float gap = 0;
  mat_t<3, 7> d_point, d_normal;
  mat_t<7> d_gap;
};

struct grasp_terms_t {
  float objective = 0, score = 0;
  mat_t<7> grad;
  int force_count = 0;
};

// The first-body columns of a row-major R x 12 query derivative, mapped to
// the grasp variables through the first body's hand Jacobian.
template <int R>
__device__ mat_t<R, 7> grasp_derivative(float const* d, mat_t<6, 7> const& jac) {
  mat_t<R, 7> out;
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < 7; ++c)
      for (int k = 0; k < 6; ++k)
        out(r, c) += d[12 * r + k] * jac(k, c);
  return out;
}

// margin - gap for a query whose first body is the hand body with jac.
__device__ inline grasp_row_t clearance_row(float margin, cuda_query_result_t const& result,
                                            mat_t<6, 7> const& jac) {
  return {margin - result.gap, -trans(grasp_derivative<1>(result.d_gap, jac))};
}

__device__ inline vec_t column(matrix_t const& m, int c) {
  return vec(m(0, c), m(1, c), m(2, c));
}

__device__ inline vec_t load(float const* v) {
  return vec(v[0], v[1], v[2]);
}

struct grasp_pad_t {
  vec_t point_sum, normal_sum;
  mat_t<3, 7> d_point_sum, d_normal_sum;
  int count = 0;
};

// The FP32 counterpart of assemble_grasp_evaluation without the force term,
// from the closed hand at the grasp and the target queries of the slots'
// pairs. rows receives one row per slot, then the left and right contact
// rows and the upper and lower opening rows; a slot without a finite gap
// gets a NaN row. force receives the force contacts in slot order.
__device__ inline grasp_terms_t assemble_grasp(grasp_assembly_t const& a,
                                               cuda_pose_t const& frame_from_grasp,
                                               float opening, grasp_hand_body_t const* hand,
                                               cuda_query_result_t const* pairs,
                                               grasp_row_t* rows,
                                               grasp_force_feature_t* force) {
  grasp_terms_t out;
  matrix_t const R = rotation(frame_from_grasp);
  grasp_pad_t pads[2];
  // Teeth per side as slot indices, and each tooth's contact by slot.
  int teeth[2][grasp_max_target_slots];
  int tooth_count[2] = {};
  vec_t tooth_point[grasp_max_target_slots], tooth_normal[grasp_max_target_slots];
  mat_t<3, 7> tooth_d_point[grasp_max_target_slots], tooth_d_normal[grasp_max_target_slots];
  float min_gap[2] = {INFINITY, INFINITY};
  mat_t<7> d_min_gap[2];
  float cost_contact = 0, cost_flatness = 0;
  mat_t<7> d_contact, d_flatness;

  for (int s = 0; s < a.slot_count; ++s) {
    grasp_target_slot_t const& slot = a.slots[s];
    int best = slot.pair_offset;
    for (int k = best + 1; k < slot.pair_offset + slot.pair_count; ++k)
      if (pairs[k].gap < pairs[best].gap)
        best = k;
    cuda_query_result_t const& pair = pairs[best];
    float const gap = pair.gap;
    if (!isfinite(gap)) {
      rows[s] = {NAN, {}};
      continue;
    }
    mat_t<6, 7> const& J = hand[slot.body].jac;
    rows[s] = clearance_row(a.separate_margin, pair, J);
    if (slot.role == grasp_role_e::none)
      continue;
    mat_t<7> const d_gap = -rows[s].jac;
    vec_t const point = load(pair.point_second), normal = load(pair.normal);
    mat_t<3, 7> const d_point = grasp_derivative<3>(pair.d_point_second, J);
    mat_t<3, 7> const d_normal = grasp_derivative<3>(pair.d_normal, J);
    cost_contact += 0.5f * gap * gap;
    d_contact = d_contact + d_gap * gap;
    if (slot.force)
      force[out.force_count++] = {point, normal, gap, d_point, d_normal, d_gap};

    vec_t const r = point - load(a.pair_center[best]);
    cost_flatness -= dot(r, normal);
    d_flatness = d_flatness - (trans(d_point) * normal + trans(d_normal) * r);

    int const side = slot.left ? 0 : 1;
    if (slot.role == grasp_role_e::pad) {
      out.score -= gap * fabsf(dot(column(R, 0), normal));
      grasp_pad_t& pad = pads[side];
      pad.point_sum = pad.point_sum + point;
      pad.normal_sum = pad.normal_sum + normal;
      pad.d_point_sum = pad.d_point_sum + d_point;
      pad.d_normal_sum = pad.d_normal_sum + d_normal;
      ++pad.count;
    } else {
      teeth[side][tooth_count[side]++] = s;
      tooth_point[s] = point;
      tooth_normal[s] = normal;
      tooth_d_point[s] = d_point;
      tooth_d_normal[s] = d_normal;
      out.score -= a.score.teeth_gap * gap;
    }
    if (slot.enforce && gap < min_gap[side]) {
      min_gap[side] = gap;
      d_min_gap[side] = d_gap;
    }
  }

  // Pad representatives: the mean point and the normalized mean normal.
  vec_t pad_point[2], pad_normal[2];
  mat_t<3, 7> pad_d_point[2], pad_d_normal[2];
  bool pads_valid = true;
  for (int side = 0; side < 2; ++side) {
    grasp_pad_t const& pad = pads[side];
    if (pad.count == 0) {
      pads_valid = false;
      continue;
    }
    float const inv = 1.f / static_cast<float>(pad.count);
    pad_point[side] = pad.point_sum * inv;
    pad_d_point[side] = pad.d_point_sum * inv;
    vec_t const mean = pad.normal_sum * inv;
    float const length = norm(mean);
    if (length <= 1e-12f) {
      pads_valid = false;
      continue;
    }
    pad_normal[side] = mean * (1.f / length);
    pad_d_normal[side] =
        (identity() - pad_normal[side] * trans(pad_normal[side])) *
        (pad.d_normal_sum * (inv / length));
  }
  float cost_antipodal_normal = 0, cost_antipodal_position = 0;
  mat_t<7> d_antipodal_normal, d_antipodal_position;
  if (pads_valid) {
    vec_t const delta = pad_point[0] - pad_point[1];
    float const length = norm(delta);
    if (length > 1e-12f) {
      vec_t const dir = delta * (1.f / length);
      mat_t<3, 7> const d_dir = (identity() - dir * trans(dir)) *
                                ((pad_d_point[0] - pad_d_point[1]) * (1.f / length));
      vec_t const u = pad_normal[0] - pad_normal[1];
      cost_antipodal_normal = dot(pad_normal[0], pad_normal[1]);
      cost_antipodal_position = dot(u, dir);
      d_antipodal_normal =
          trans(pad_d_normal[1]) * pad_normal[0] + trans(pad_d_normal[0]) * pad_normal[1];
      d_antipodal_position =
          trans(d_dir) * u + trans(pad_d_normal[0] - pad_d_normal[1]) * dir;
    }
  }

  // Teeth by order; equal orders keep slot order.
  for (int side = 0; side < 2; ++side)
    for (int i = 1; i < tooth_count[side]; ++i)
      for (int j = i; j > 0 && a.slots[teeth[side][j]].order <
                                   a.slots[teeth[side][j - 1]].order;
           --j) {
        int const t = teeth[side][j];
        teeth[side][j] = teeth[side][j - 1];
        teeth[side][j - 1] = t;
      }
  float cost_teeth_fit = 0;
  mat_t<7> d_teeth_fit;
  int const teeth_pairs = min(tooth_count[0], tooth_count[1]);
  for (int i = 1; i < teeth_pairs; ++i)
    for (int side = 0; side < 2; ++side) {
      int const prev = teeth[side][i - 1], next = teeth[side][i];
      vec_t const dp = tooth_point[next] - tooth_point[prev];
      vec_t const dn = tooth_normal[next] - tooth_normal[prev];
      cost_teeth_fit += dot(dp, dn);
      d_teeth_fit = d_teeth_fit + trans(tooth_d_point[next] - tooth_d_point[prev]) * dn +
                    trans(tooth_d_normal[next] - tooth_d_normal[prev]) * dp;
    }

  vec_t const r = position(frame_from_grasp) - load(a.target_position);
  mat_t<3, 7> d_r;
  for (int k = 0; k < 3; ++k)
    d_r(k, k) = 1.f;
  vec_t const approach = column(R, 1);
  mat_t<3, 7> d_approach;
  for (int k = 0; k < 3; ++k) {
    d_approach(k, 3) = R(k, 2);
    d_approach(k, 5) = -R(k, 0);
  }
  float const cost_enclosure = dot(r, approach);
  mat_t<7> const d_enclosure = trans(d_r) * approach + trans(d_approach) * r;
  vec_t const radial = cross(r, approach);
  float const cost_radial = norm(radial);
  mat_t<7> d_radial;
  if (cost_radial > 1e-12f)
    d_radial = trans(skew(r) * d_approach - skew(approach) * d_r) * radial *
               (1.f / cost_radial);
  float const cost_center = dot(r, r);
  mat_t<7> d_center;
  for (int k = 0; k < 3; ++k)
    d_center(k) = 2.f * r(k);

  float cost_align = 0, cost_teeth_align = 0;
  mat_t<7> d_align, d_teeth_align;
  for (int p = 0; p < a.plane_count; ++p) {
    vec_t const normal = load(a.plane_normal[p]);
    cost_align += dot(approach, normal);
    d_align = d_align + trans(d_approach) * normal;
    for (int side = 0; side < 2; ++side)
      for (int i = 0; i < tooth_count[side]; ++i) {
        int const t = teeth[side][i];
        cost_teeth_align -= dot(tooth_normal[t], normal);
        d_teeth_align = d_teeth_align - trans(tooth_d_normal[t]) * normal;
      }
  }

  grasp_cost_t const& w = a.cost;
  out.objective = w.antipodal_normal * cost_antipodal_normal +
                  w.antipodal_position * cost_antipodal_position + w.align * cost_align +
                  w.enclosure * cost_enclosure + w.radial_distance * cost_radial +
                  w.center_distance * cost_center + w.contact * cost_contact +
                  w.teeth_fit * cost_teeth_fit + w.teeth_align * cost_teeth_align +
                  w.flatness * cost_flatness;
  out.grad = d_antipodal_normal * w.antipodal_normal +
             d_antipodal_position * w.antipodal_position + d_align * w.align +
             d_enclosure * w.enclosure + d_radial * w.radial_distance +
             d_center * w.center_distance + d_contact * w.contact +
             d_teeth_fit * w.teeth_fit + d_teeth_align * w.teeth_align +
             d_flatness * w.flatness;
  grasp_score_t const& v = a.score;
  out.score += -v.center_distance * cost_center - v.align * cost_align -
               v.enclosure * cost_enclosure - v.radial_distance * cost_radial -
               v.teeth_fit * cost_teeth_fit - v.teeth_align * cost_teeth_align;

  int const n = a.slot_count;
  rows[n] = {min_gap[0] - a.contact_margin, d_min_gap[0]};
  rows[n + 1] = {min_gap[1] - a.contact_margin, d_min_gap[1]};
  rows[n + 2] = {opening - a.opening_upper, {}};
  rows[n + 2].jac(6) = 1.f;
  rows[n + 3] = {a.opening_lower - opening, {}};
  rows[n + 3].jac(6) = -1.f;
  return out;
}

// grasp_detail::contact_frame: [tangent, normal x tangent, normal].
__device__ inline matrix_t grasp_contact_frame(vec_t normal) {
  mat_t<3, 2> const t = tangent(normal, false);
  matrix_t out;
  for (int r = 0; r < 3; ++r) {
    out(r, 0) = t(r, 0);
    out(r, 1) = t(r, 1);
    out(r, 2) = normal(r);
  }
  return out;
}

// The force solver input of one contact: grasp_detail::contact_jacobian
// about the target position, and rho + k_comp gap^2.
__device__ inline grasp_force_contact_t grasp_force_contact(grasp_assembly_t const& a,
                                                            grasp_force_feature_t const& f) {
  matrix_t const frame_t = trans(grasp_contact_frame(f.normal));
  matrix_t const moment = frame_t * trans(skew(f.point - load(a.target_position)));
  grasp_force_contact_t out;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      out.jac[6 * r + c] = frame_t(r, c);
      out.jac[6 * r + 3 + c] = moment(r, c);
    }
  out.diag = a.rho + a.complementarity * f.gap * f.gap;
  return out;
}

// The cone_admm force value over the five wrenches, as refine_admm, at the
// ADMM states of the force kernel: wrench-major, one 8-float row per contact.
// Adds the envelope gradient to grad.
__device__ inline float grasp_force_envelope(grasp_assembly_t const& a,
                                             grasp_force_feature_t const* contacts,
                                             int count, float const* state, mat_t<7>& grad) {
  vec_t const center = load(a.target_position);
  float cost = 0;
  for (int w = 0; w < 5; ++w) {
    mat_t<6> residual;
    for (int c = 0; c < 6; ++c)
      residual(c) = a.wrench[w][c];
    mat_t<6, 7> d_residual;
    for (int i = 0; i < count; ++i) {
      grasp_force_feature_t const& f = contacts[i];
      float const* row = state + 8 * (w * count + i);
      vec_t const F = grasp_contact_frame(f.normal) * vec(row[0], row[1], row[3]);
      vec_t const arm = f.point - center;
      vec_t const moment = cross(arm, F);
      mat_t<3, 7> const d_force =
          (identity() * dot(F, f.normal) - f.normal * trans(F)) * f.d_normal;
      mat_t<3, 7> const d_moment = skew(arm) * d_force - skew(F) * f.d_point;
      for (int r = 0; r < 3; ++r) {
        residual(r) += F(r);
        residual(3 + r) += moment(r);
        for (int c = 0; c < 7; ++c) {
          d_residual(r, c) += d_force(r, c);
          d_residual(3 + r, c) += d_moment(r, c);
        }
      }
      float const squared = dot(F, F);
      cost += 0.5f * (a.rho + a.complementarity * f.gap * f.gap) * squared;
      grad = grad + f.d_gap * (a.complementarity * f.gap * squared);
    }
    mat_t<6> weighted;
    for (int c = 0; c < 6; ++c)
      weighted(c) = a.force_weight[c] * residual(c);
    cost += 0.5f * dot(residual, weighted);
    grad = grad + trans(d_residual) * weighted;
  }
  return cost;
}
} // namespace stacking_core::cuda_detail
