#pragma once

#include <stacking_core/sceneid/types.hpp>

#include <chrono>
#include <iostream>
#include <sstream>
#include <string_view>

namespace stacking_core::sceneid_detail {

inline char const* status_name(sceneid_status_e status) {
  switch (status) {
  case sceneid_status_e::identified: return "identified";
  case sceneid_status_e::icp_ready: return "icp_ready";
  case sceneid_status_e::physical_ready: return "physical_ready";
  case sceneid_status_e::invalid_problem: return "invalid_problem";
  case sceneid_status_e::insufficient_observation: return "insufficient_observation";
  case sceneid_status_e::physically_infeasible: return "physically_infeasible";
  case sceneid_status_e::poor_fit: return "poor_fit";
  case sceneid_status_e::icp_stagnated: return "icp_stagnated";
  case sceneid_status_e::physical_stagnated: return "physical_stagnated";
  case sceneid_status_e::iteration_limit: return "iteration_limit";
  case sceneid_status_e::numerical_failure: return "numerical_failure";
  }
  return "unknown";
}

inline char const* status_name(sceneid_icp_status_e status) {
  switch (status) {
  case sceneid_icp_status_e::converged: return "converged";
  case sceneid_icp_status_e::stagnated: return "stagnated";
  case sceneid_icp_status_e::iteration_limit: return "iteration_limit";
  case sceneid_icp_status_e::numerical_failure: return "numerical_failure";
  }
  return "unknown";
}

inline char const* status_name(sceneid_physical_status_e status) {
  switch (status) {
  case sceneid_physical_status_e::converged: return "converged";
  case sceneid_physical_status_e::infeasible: return "infeasible";
  case sceneid_physical_status_e::stagnated: return "stagnated";
  case sceneid_physical_status_e::force_failure: return "force_failure";
  case sceneid_physical_status_e::iteration_limit: return "iteration_limit";
  case sceneid_physical_status_e::numerical_failure: return "numerical_failure";
  }
  return "unknown";
}

template <class... Args>
void progress_log(sceneid_config_t const& config, std::string_view phase,
                  Args const&... args) {
  if (!config.verbose) return;
  std::ostringstream line;
  line << "[sceneid][" << phase << "] ";
  (line << ... << args);
  std::cerr << line.str() << std::endl;
}

// All return paths, including failures, report their status. Logging observes
// existing diagnostics only; it never reevaluates the objective or forces.
template <class Result>
struct progress_scope_t {
  sceneid_config_t const& config;
  std::string_view phase;
  Result const& result;
  std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();

  progress_scope_t(sceneid_config_t const& config_value,
                   std::string_view phase_value, Result const& result_value)
    : config(config_value), phase(phase_value), result(result_value) {
    progress_log(config, phase, "begin");
  }

  ~progress_scope_t() {
    if (!config.verbose) return;
    auto const seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
    progress_log(config, phase, "end status=", status_name(result.status),
                 " elapsed_s=", seconds);
  }
};

} // namespace stacking_core::sceneid_detail
