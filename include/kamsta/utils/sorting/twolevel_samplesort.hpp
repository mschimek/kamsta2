#pragma once

#include <algorithm>
#include <kamping/measurements/timer.hpp>
#include <random>
#include <span>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/fmt/ostr.h>
#include <spdlog/spdlog.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include "RQuick/RQuick.hpp"
#include "kamping/collectives/allreduce.hpp"
#include "kamping/collectives/exscan.hpp"
#include "kamping/mpi_datatype.hpp"
#include "kamping/spdlog_adapter/logging.hpp"

#include "kamsta/definitions.hpp"
#include "kamsta/utils/memory_monitoring.hpp"
#include "kamsta/utils/mpi/grid_communicators.hpp"
#include "kamsta/utils/mpi_utils.hpp"

namespace kamsta {

template <typename T>
std::vector<T> sample(std::span<T const> elements, std::size_t sample_size,
                      std::size_t seed) {
  std::mt19937 gen(seed);
  std::vector<T> samples(sample_size);
  auto end = std::sample(elements.begin(), elements.end(), samples.begin(),
                         sample_size, gen);
  samples.erase(end, samples.end());
  return samples;
}

struct SplitterDistribution {
  std::size_t global_sample_size;
  std::size_t global_sample_prefix;
  std::size_t next_level_num_groups;
  std::size_t next_level_group_size;
  std::size_t next_level_last_group_size;
  std::size_t global_index_last_splitter;

  friend std::ostream &operator<<(std::ostream &out,
                                  SplitterDistribution const &elem) {
    out << "(size: " << elem.global_sample_size
        << ", prefix: " << elem.global_sample_prefix
        << ", next_num_groups: " << elem.next_level_num_groups
        << ", next_group_size: " << elem.next_level_group_size << ", "
        << elem.next_level_last_group_size
        << ", last splitter index: " << elem.global_index_last_splitter << ")";
    return out;
  }
};

template <typename Communicator>
SplitterDistribution
compute_splitter_distribution(std::size_t local_sample_size,
                              Communicator const &comm,
                              std::size_t next_level_group_size) {
  using namespace kamping::params;

  SplitterDistribution res;
  res.global_sample_size =
      comm.allreduce_single(send_buf(local_sample_size), op(std::plus<>{}));
  res.global_sample_prefix = comm.exscan_single(
      send_buf(local_sample_size), op(std::plus<>{}), values_on_rank_0(0ull));

  std::size_t remainder = comm.size() % next_level_group_size;
  bool is_last_group_incomplete = remainder != 0;
  res.next_level_num_groups =
      (comm.size() / next_level_group_size) + is_last_group_incomplete;
  res.next_level_group_size = next_level_group_size;
  res.next_level_last_group_size =
      is_last_group_incomplete ? remainder : res.next_level_group_size;
  double splitter_ratio_last_group =
      static_cast<double>(res.next_level_last_group_size) /
      static_cast<double>(comm.size());
  res.global_index_last_splitter = static_cast<std::size_t>(
      std::ceil((1. - splitter_ratio_last_group) *
                static_cast<double>(res.global_sample_size)));
  res.global_index_last_splitter =
      std::min(res.global_index_last_splitter, res.global_sample_size - 1);
  return res;
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<T>
compute_splitters(std::vector<T> &local_samples, Communicator const &comm,
                  std::size_t next_level_group_size, Comp &&comp) {
  using namespace kamping::params;
  MPI_Datatype mpi_type_t = kamping::mpi_datatype<T>();
  int tag = 10'000;
  std::mt19937_64 gen(comm.rank());
  auto before = local_samples;

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "local sample before sort: {}",
                      local_samples);
  RQuick::sort(mpi_type_t, local_samples, tag, gen, comm.mpi_communicator(),
               comp);
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "local sample after sort: {}",
                      local_samples);

  auto dist = compute_splitter_distribution(local_samples.size(), comm,
                                            next_level_group_size);
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "splitter dist: {}", dist);

  spdlog::get("gather")->critical("splitter dist: {}", dist);
  // no splitters are needed if there is only one communication group of size
  // MPI_COMM_WORLD at the second level
  if (dist.next_level_num_groups <= 1) {
    return {};
  }

  std::size_t remaining_sample_size = dist.global_index_last_splitter;
  std::size_t reaming_level_two_comm_groups = dist.next_level_num_groups - 1;
  std::size_t chunk_size =
      remaining_sample_size / (reaming_level_two_comm_groups);
  std::size_t chunk_remainder =
      remaining_sample_size % (reaming_level_two_comm_groups);

  std::vector<T> splitters;
  auto is_local_sample = [&](std::size_t index) {
    return dist.global_sample_prefix <= index &&
           index < dist.global_sample_prefix + local_samples.size();
  };

  // std::size_t global_sample_index = 0;
  // for (std::size_t i = 1; i < reaming_level_two_comm_groups; ++i) {
  //   global_sample_index += chunk_size;
  //   if (i < chunk_remainder + 1) {
  //     global_sample_index += 1;
  //   }
  //   if (is_local_sample(global_sample_index)) {
  //     std::size_t local_index = global_sample_index -
  //     dist.global_sample_prefix;
  //     splitters.push_back(local_samples[local_index]);
  //   }
  // }
  std::size_t global_sample_index = 0;
  std::vector<std::size_t> split;
  for (std::size_t i = 1; i < dist.next_level_num_groups; ++i) {
    global_sample_index =
        std::ceil(i * dist.next_level_group_size * dist.global_sample_size /
                  static_cast<double>(comm.size())) -
        1;
    split.push_back(global_sample_index);
    if (is_local_sample(global_sample_index)) {
      std::size_t local_index = global_sample_index - dist.global_sample_prefix;
      splitters.push_back(local_samples[local_index]);
    }
  }
  spdlog::get("root")->critical("size {}, {}", dist.global_sample_size, split);

  // if (is_local_sample(remaining_sample_size)) {
  //   std::size_t local_index = remaining_sample_size -
  //   dist.global_sample_prefix;
  //   splitters.push_back(local_samples[local_index]);
  // }
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "local splitters: {}", splitters);

  return comm.allgatherv(send_buf(splitters));
}

/// @check for elements for which no direct link to a proxy of second level
/// exists
template <typename T, typename Communicator>
default_init_vector<T> intra_node_proxy_exchange(
    std::span<T const> elements, std::span<int> destinations,
    mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm) {
  using namespace kamping;
  auto generate = [&](std::size_t index) { return elements[index]; };
  auto destination = [&,
                      round_robin_counter = 0ull](std::size_t index) mutable {
    if (destinations[index] >= grid_comm.inter_node_comm().size_signed()) {
      destinations[index] = -1;
      // send element to ranks [0, last-intra-node-communicator-size) in own
      // intra-node-communicator
      return static_cast<int>(
          (grid_comm.intra_node_rank() + round_robin_counter++) %
          grid_comm.last_intra_node_comm_size());
    } else {
      return -1;
    }
  };

  auto [sbuf, scounts, sdispls] = mpi::prepare_send_buf(
      elements.size(), generate, destination,
      grid_comm.global_comm().thread_size(), grid_comm.intra_node_comm());
  return grid_comm.intra_node_comm().alltoallv(
      send_buf(sbuf), send_counts(scounts), send_displs(sdispls));
}

template <typename T, typename Communicator, typename ReleaseCb>
default_init_vector<T> exchange_level_one_impl(
    std::span<T const> elements, default_init_vector<int> &&destinations,
    mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
    ReleaseCb &&release_cb) {
  using namespace kamping::params;
  auto rerouted_elements = intra_node_proxy_exchange(
      elements, destinations,
      grid_comm); // also sets destinations to -1 for elements rerouted in proxy
                  // exchange
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "additional elements: {}",
                      rerouted_elements);

  auto generate = [&](std::size_t index) {
    if (index < elements.size()) {
      return elements[index];
    } else {
      std::size_t const local_index = index - elements.size();
      KASSERT(local_index < rerouted_elements.size());
      return rerouted_elements[local_index];
    }
  };

  auto destination = [&](std::size_t index) {
    if (index < elements.size()) {
      return destinations[index];
    } else {
      // additional elements have last intra-node group as destination
      PEID const target_rank =
          static_cast<int>(grid_comm.inter_node_comm().size()) - 1;
      SPDLOG_DEBUG("index: {}, target rank {}", index, target_rank);
      return target_rank;
    }
  };

  auto [sbuf, scounts, sdispls] = mpi::prepare_send_buf(
      elements.size() + rerouted_elements.size(), generate, destination,
      grid_comm.global_comm().thread_size(), grid_comm.inter_node_comm());
  dump(std::move(destinations));
  dump(std::move(rerouted_elements));
  release_cb();
  auto res = grid_comm.inter_node_comm().alltoallv(
      send_buf(sbuf), send_counts(scounts), send_displs(sdispls));
  return res;
}

template <typename T, typename Communicator>
default_init_vector<T> exchange_level_one(
    std::span<T const> elements, default_init_vector<int> &&destinations,
    mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm) {
  auto no_op = []() {};
  return exchange_level_one_impl(elements, std::move(destinations), grid_comm,
                                 no_op);
}

template <typename T, typename Communicator>
default_init_vector<T> exchange_level_one(
    default_init_vector<T> &&elements, default_init_vector<int> &&destinations,
    mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm) {
  auto release_elements = [&]() {
    elements.clear();
    dump(std::move(elements));
  };
  return exchange_level_one_impl(std::span<T const>(elements),
                                 std::move(destinations), grid_comm,
                                 release_elements);
}

template <typename T, typename Communicator>
default_init_vector<T> exchange_level_two(
    default_init_vector<T> &&elements, default_init_vector<int> &&destinations,
    mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm) {
  using namespace kamping::params;
  auto generate = [&](std::size_t index) { return elements[index]; };

  auto destination = [&](std::size_t index) { return destinations[index]; };

  auto [sbuf, scounts, sdispls] = mpi::prepare_send_buf(
      elements.size(), generate, destination,
      grid_comm.global_comm().thread_size(), grid_comm.intra_node_comm());
  dump(std::move(elements));
  dump(std::move(destinations));
  return grid_comm.intra_node_comm().alltoallv(
      send_buf(sbuf), send_counts(scounts), send_displs(sdispls));
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<int> partition_first_level(
    std::span<T const> elements,
    mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
    Comp &&comp) {
  auto num_elems_in_group = grid_comm.global_comm().allreduce_single(
      kamping::send_buf(elements.size()), kamping::op(std::plus<>{}));

  std::size_t total_sample_size =
      64 * grid_comm.global_comm().size() *
      static_cast<size_t>(std::log2(num_elems_in_group) + 1.0);
  double ratio = double(elements.size()) / double(num_elems_in_group);
  std::size_t sample_size = static_cast<std::size_t>(ratio * total_sample_size);
  auto local_samples =
      sample(elements, sample_size, grid_comm.global_comm().rank() + 100);
  auto splitters = compute_splitters(local_samples, grid_comm.global_comm(),
                                     grid_comm.ranks_per_compute_node(), comp);

  default_init_vector<int> destinations(elements.size());
  auto compute_destination = [&](std::size_t index) {
    auto const it = std::upper_bound(splitters.begin(), splitters.end(),
                                     elements[index], comp);
    destinations[index] =
        static_cast<int>(std::distance(splitters.begin(), it));
  };
  parallel_for(0, elements.size(), compute_destination);
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "splitters level one {}",
                      splitters);
  return destinations;
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<int> partition_level_two(
    std::span<T const> elements,
    mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
    Comp &&comp) {

  auto num_elems_in_group = grid_comm.intra_node_comm().allreduce_single(
      kamping::send_buf(elements.size()), kamping::op(std::plus<>{}));

  std::size_t total_sample_size =
      64 * grid_comm.intra_node_comm().size() *
      static_cast<size_t>(std::log2(num_elems_in_group) + 1.0);
  double ratio = double(elements.size()) / double(num_elems_in_group);
  std::size_t sample_size = static_cast<std::size_t>(ratio * total_sample_size);

  // spdlog::get("gather-root")
  //     ->info("intra node size {}, elems: {}",
  //     grid_comm.intra_node_comm().size(), elements.size());
  auto local_samples =
      sample(elements, sample_size, grid_comm.global_comm().rank() + 100);
  // spdlog::get("gather-root")->info("local samples: {}", local_samples);
  auto splitters =
      compute_splitters(local_samples, grid_comm.intra_node_comm(), 1, comp);
  SPDLOG_LOGGER_INFO(spdlog::get("gather"), "splitters: {}", splitters);
  // std::vector<std::size_t> histogram(grid_comm.intra_node_comm().size(), 0u);

  default_init_vector<int> destinations(elements.size());
  auto compute_destination = [&](std::size_t index) {
    auto const it = std::upper_bound(splitters.begin(), splitters.end(),
                                     elements[index], comp);
    auto const target_rank =
        static_cast<int>(std::distance(splitters.begin(), it));
    destinations[index] = target_rank;
    //   histogram[static_cast<std::size_t>(target_rank)]++;
  };
  parallel_for(0, elements.size(), compute_destination);
  // grid_comm.intra_node_comm().allreduce(kamping::send_recv_buf(histogram),
  // kamping::op(std::plus<>{}));
  // spdlog::get("gather-root")->info(fmt::runtime("histo counts {}"),
  // histogram);
  return destinations;
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<T>
sort(std::span<T const> elements,
     mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
     Comp &&comp) {

  kamping::measurements::timer().synchronize_and_start("partition-level-one");
  auto partitions = partition_first_level(elements, grid_comm, comp);
  kamping::measurements::timer().stop_and_append();
  kamping::measurements::timer().synchronize_and_start("exchange-level-one");
  auto recv_elements =
      exchange_level_one(elements, std::move(partitions), grid_comm);
  kamping::measurements::timer().stop_and_append();
  // auto tmp           = recv_elements;
  // std::sort(tmp.begin(), tmp.end(), comp);
  // spdlog::get("gather-root")->debug("recv_elements {}", tmp);
  kamping::comm_world().barrier();
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "exchange level one");

  kamping::measurements::timer().synchronize_and_start("partition-level-two");
  partitions =
      partition_level_two(std::span<T const>(recv_elements), grid_comm, comp);
  kamping::measurements::timer().stop_and_append();
  kamping::measurements::timer().synchronize_and_start("exchange-level-two");
  recv_elements = exchange_level_two(std::move(recv_elements),
                                     std::move(partitions), grid_comm);
  kamping::measurements::timer().stop_and_append();
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      "exchange level two num recv elems {}",
                      recv_elements.size());
  kamping::measurements::timer().synchronize_and_start("local-sorting");
  ips4o::parallel::sort(recv_elements.begin(), recv_elements.end(), comp);
  kamping::measurements::timer().stop_and_append();
  return recv_elements;
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<T>
sort(default_init_vector<T> &&elements,
     mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
     Comp &&comp) {

  kamping::measurements::timer().synchronize_and_start("partition-level-one");
  auto partitions =
      partition_first_level(std::span<T const>(elements), grid_comm, comp);
  spdlog::get("gather")->critical("memory after partition level 1: {}",
                                  get_max_memory_mb());
  kamping::measurements::timer().stop_and_append();
  kamping::measurements::timer().synchronize_and_start("exchange-level-one");
  auto recv_elements =
      exchange_level_one(std::move(elements), std::move(partitions), grid_comm);
  spdlog::get("gather")->critical("recv_elements level 1 {}",
                                  recv_elements.size());

  spdlog::get("gather")->critical("memory after exchange level 1: {}",
                                  get_max_memory_mb());
  kamping::measurements::timer().stop_and_append();
  kamping::comm_world().barrier();
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "exchange level one");

  kamping::measurements::timer().synchronize_and_start("partition-level-two");
  partitions =
      partition_level_two(std::span<T const>(recv_elements), grid_comm, comp);

  spdlog::get("gather")->critical("memory after partition level 2: {}",
                                  get_max_memory_mb());
  kamping::measurements::timer().stop_and_append();
  kamping::measurements::timer().synchronize_and_start("exchange-level-two");
  recv_elements = exchange_level_two(std::move(recv_elements),
                                     std::move(partitions), grid_comm);
  spdlog::get("gather")->critical("memory after exchange level 2: {}",
                                  get_max_memory_mb());
  kamping::measurements::timer().stop_and_append();
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      "exchange level two num recv elems {}",
                      recv_elements.size());

  spdlog::get("gather")->critical("recv_elements level 2 {}",
                                  recv_elements.size());
  kamping::measurements::timer().synchronize_and_start("local-sorting");
  ips4o::parallel::sort(recv_elements.begin(), recv_elements.end(), comp);
  kamping::measurements::timer().stop_and_append();
  return recv_elements;
}

} // namespace kamsta
//
template <>
struct fmt::formatter<kamsta::SplitterDistribution> : fmt::ostream_formatter {};
