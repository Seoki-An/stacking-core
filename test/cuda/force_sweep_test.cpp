#include "../../src/cuda/runtime.hpp"
#include "../../src/posegen/cuda/force.cuh"
#include <cstring>
#include <stdexcept>

using namespace stacking_core::cuda_detail;
namespace {
template <typename T> void same(Buffer<T> const &a, Buffer<T> const &b) {
  auto x = a.download(nullptr), y = b.download(nullptr);
  if (x.size() != y.size() ||
      std::memcmp(x.data(), y.data(), x.size() * sizeof(T)))
    throw std::runtime_error("fused force state differs from separate sweeps");
}
} // namespace
// Exercise contact/body striding and phase barriers without depending on a
// particular collision graph. Compare every stored bit after each sweep group.
void force_sweep_tests() {
  constexpr int batch = 8, nb = 11, nc = 269, ni = 539;
  std::vector<force_job_t> jobs(batch);
  std::vector<force_body_t> bodies(batch * nb);
  std::vector<force_contact_block_t> contact_data(force_blocks(batch * nc));
  force_contacts_t contacts{contact_data.data()};
  std::vector<force_incidence_block_t> packed(force_blocks(batch * ni));
  force_incidences_t incidences{packed.data()};
  int limits[] = {0, 1, 0, 31, 32, 33, 64, 97};
  for (int j = 0; j < batch; ++j) {
    if (!limits[j])
      continue;
    auto &job = jobs[j];
    job.status = 0;
    job.bodies = nb;
    job.contacts = nc;
    job.beta_contact = .1f;
    job.beta_consensus = .2f;
    job.config.gravity = 9.81f;
    job.config.eps = .001f;
    job.config.rho = .1f;
    job.config.tol_abs = 1e-12f;
    job.config.interval = 20;
    job.config.max_iters = limits[j];
    for (int k = 0; k < 6; ++k)
      job.config.wrench[6 * k + k] = 1;
    auto *b = bodies.data() + j * nb;
    auto e = contacts + j * nc;
    for (int c = 0; c < nc; ++c) {
      ++b[c % 9].count;
      if (c % 4)
        ++b[(c + 1) % 9].count;
    }
    int offset = 0;
    for (int n = 0; n < nb; ++n) {
      b[n].offset = offset;
      offset += b[n].count;
      b[n].count = 0;
      b[n].mass = 1 + .01f * n;
      b[n].boundary = n == 0;
    }
    for (int c = 0; c < nc; ++c) {
      e[c].friction = .6f;
      for (int side = 0; side < (c % 4 ? 2 : 1); ++side) {
        int n = (c + side) % 9, i = b[n].offset + b[n].count++;
        (side ? e[c].second : e[c].first) = i;
        auto a = incidences[j * ni + i];
        a.body = n;
        a.pair = c % 4 != 0;
        a.base = (a.pair ? .5f : 1.f) * job.config.rho;
        for (int k = 0; k < 3; ++k) {
          a.jac[6 * k + k] = side ? -1.f : 1.f;
          a.jac[6 * k + k + 3] = .01f * (c % 7);
        }
      }
    }
  }
  struct state_t {
    Buffer<force_job_t> jobs{batch};
    Buffer<force_body_t> bodies{batch * nb};
    Buffer<force_contact_block_t> contacts{force_blocks(batch * nc)};
    Buffer<force_incidence_block_t> incidences{force_blocks(batch * ni)};
    force_view_t view() {
      return {jobs.get(),
              bodies.get(),
              {contacts.get()},
              {incidences.get()},
              batch,
              nb,
              nc,
              ni};
    }
  } direct, fused;
  for (auto *state : {&direct, &fused}) {
    state->jobs.upload(jobs, nullptr);
    state->bodies.upload(bodies, nullptr);
    state->contacts.upload(contact_data, nullptr);
    state->incidences.upload(packed, nullptr);
  }
  Buffer<unsigned> indices(batch), count(1);
  auto view = fused.view();
  view.active_jobs = indices.get();
  view.active_count = count.get();
  for (int sweeps : {1, 31, 32, 1, 32}) {
    std::vector<unsigned> active;
    for (int j = batch - 1; j >= 0; --j)
      if (!jobs[j].status)
        active.push_back(j);
    if (active.empty())
      break;
    unsigned size = active.size();
    indices.upload(active, nullptr);
    count.upload(std::span(&size, 1), nullptr);
    for (int iter = 0; iter < sweeps; ++iter)
      force_sweep(direct.view(), nullptr);
    force_tail(view, nullptr, batch, sweeps);
    check(cudaGetLastError(), "force sweep comparison");
    same(direct.jobs, fused.jobs);
    same(direct.bodies, fused.bodies);
    same(direct.contacts, fused.contacts);
    same(direct.incidences, fused.incidences);
    jobs = fused.jobs.download(nullptr);
  }
  force_finish(direct.view(), nullptr);
  force_finish(fused.view(), nullptr);
  check(cudaGetLastError(), "force finish comparison");
  same(direct.jobs, fused.jobs);
  same(direct.bodies, fused.bodies);
  same(direct.contacts, fused.contacts);
}
