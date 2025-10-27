#pragma once

#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"

#include <RQuick/RQuick.hpp>
#include <kamping/collectives/allgather.hpp>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/collectives/bcast.hpp>
#include <kamping/collectives/exscan.hpp>
#include <kamping/mpi_datatype.hpp>

#include <cmath>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
#endif
#include <parlay/primitives.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <random>

namespace kamsta {

template <typename T>
std::vector<T> draw_samples(std::span<T const> elements,
                            std::size_t num_samples, std::size_t seed) {
  if (elements.empty()) {
    return {};
  }
  std::mt19937 gen(seed);
  std::uniform_int_distribution<std::size_t> dist(0, elements.size() - 1);
  std::vector<T> samples(num_samples);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    samples[i] = elements[dist(gen)];
  }
  return samples;
}

template <typename T, typename Comm>
std::vector<T> draw_samples(std::span<T const> elements, Comm const &comm) {
  std::size_t const oversampling_ratio = 32;
  std::size_t const num_samples =
      1u + static_cast<std::size_t>((static_cast<double>(oversampling_ratio) *
                                     std::log2(comm.size())));
  std::size_t const seed = comm.rank() + 42;
  return draw_samples(elements, num_samples, seed);
}

template <typename T, typename Comp, typename Comm>
Weight select_pivot_weight(std::vector<T> &local_samples, Comp &&comp,
                           Comm const &comm) {
  using namespace kamping;
  int tag = 999;
  MPI_Datatype mpi_type_t = kamping::mpi_datatype<T>();
  std::mt19937_64 gen(comm.rank());
  RQuick::sort(mpi_type_t, local_samples, tag, gen, comm.mpi_communicator(),
               comp);

  const std::size_t num_global_samples =
      comm.allreduce_single(send_buf(local_samples.size()), op(std::plus<>{}));
  const std::size_t global_start_idx =
      comm.exscan_single(send_buf(local_samples.size()), op(std::plus<>{}),
                         values_on_rank_0(0ull));

  auto is_local_element = [&](std::size_t idx) {
    return global_start_idx <= idx &&
           idx < global_start_idx + local_samples.size();
  };

  const std::size_t pivot_index = num_global_samples / 2;
  Weight pivot_weight = WEIGHT_INF;
  if (is_local_element(pivot_index)) {
    const std::size_t local_pivot_idx = pivot_index - global_start_idx;
    pivot_weight = local_samples[local_pivot_idx].get_weight();
  }
  pivot_weight =
      comm.allreduce_single(send_buf(pivot_weight), op(ops::min<>{}));
  return pivot_weight;
}

template <typename EdgeType, typename Comm>
std::pair<default_init_vector<EdgeType>, default_init_vector<EdgeType>>
partition_edges(default_init_vector<EdgeType> edges, Comm const &comm) {

  auto local_samples = draw_samples<EdgeType>(edges, comm);
  const auto comp = WeightOrder<EdgeType>{};
  const Weight pivot = select_pivot_weight<EdgeType>(local_samples, comp, comm);
  const auto is_light = [&](const auto &edge) {
    return edge.get_weight() <= pivot;
  };
  const auto is_heavy = [&](const auto &edge) {
    return edge.get_weight() > pivot;
  };

  const std::size_t num_light_edges = parlay::count_if(edges, is_light);
  default_init_vector<EdgeType> light_edges(num_light_edges);
  default_init_vector<EdgeType> heavy_edges(edges.size() - num_light_edges);
  parlay::filter_into_uninitialized(edges, light_edges, is_light);
  parlay::filter_into_uninitialized(edges, heavy_edges, is_heavy);
  return std::make_pair(std::move(light_edges), std::move(heavy_edges));
}
} // namespace kamsta
