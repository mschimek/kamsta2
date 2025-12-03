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

#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi/grid_communicators.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/sorting/utils.hpp"

namespace kamsta {

namespace sorting::twolevel {
template <typename T, typename Communicator, typename ReleaseCb>
default_init_vector<T> exchange_level_one_impl(
    std::span<T const> elements, default_init_vector<int> &&destinations,
    mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
    ReleaseCb &&release_cb) {
  using namespace kamping::params;

  kamping::measurements::timer().synchronize_and_start("prox-exchange");
  auto rerouted_elements = sorting::intra_node_proxy_exchange(
      elements, destinations,
      grid_comm); // also sets destinations to -1 for elements rerouted in proxy
                  // exchange
                  //
  kamping::measurements::timer().stop_and_append();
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

  kamping::measurements::timer().synchronize_and_start("prepare-send");
  auto [sbuf, scounts, sdispls] = mpi::prepare_send_buf(
      elements.size() + rerouted_elements.size(), generate, destination,
      grid_comm.global_comm().thread_size(), grid_comm.inter_node_comm());
  kamping::measurements::timer().stop_and_append();
  kamping::measurements::timer().synchronize_and_start("dump");
  dump(std::move(destinations));
  dump(std::move(rerouted_elements));
  release_cb();
  kamping::measurements::timer().stop_and_append();
  kamping::measurements::timer().synchronize_and_start("do-alltoallv");
  auto res = grid_comm.inter_node_comm().alltoallv(
      send_buf(sbuf), send_counts(scounts), send_displs(sdispls));
  kamping::measurements::timer().stop_and_append();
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
default_init_vector<int> partition_level_one(
    std::span<T const> elements,
    mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
    Comp &&comp) {
  return sorting::partition(elements, grid_comm.global_comm(),
                            grid_comm.ranks_per_compute_node(),
                            std::forward<Comp>(comp));
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<int> partition_level_two(
    std::span<T const> elements,
    mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
    Comp &&comp) {
  return sorting::partition(elements, grid_comm.intra_node_comm(), 1u,
                            std::forward<Comp>(comp));
}

template <typename Container, typename Communicator, typename Comp>
auto sort_impl(Container &&elements,
               mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
               Comp &&comp) {

  using T = typename std::remove_cvref_t<Container>::value_type;
  std::span<T const> elements_view(elements.data(), elements.size());
  kamping::measurements::timer().synchronize_and_start("partition-level-one");
  auto partitions = partition_level_one(elements_view, grid_comm, comp);
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      "memory after partition level 1: {}",
                      get_max_memory_mb());
  kamping::measurements::timer().stop_and_append();
  kamping::measurements::timer().synchronize_and_start("exchange-level-one");
  auto recv_elements = exchange_level_one(std::forward<Container>(elements),
                                          std::move(partitions), grid_comm);
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "recv_elements level 1 {}",
                      recv_elements.size());

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      "memory after exchange level 1: {}", get_max_memory_mb());
  kamping::measurements::timer().stop_and_append();
  kamping::comm_world().barrier();
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "exchange level one");

  bool const nontrivial_second_level = grid_comm.intra_node_comm().size() > 1u;
  kamping::measurements::timer().synchronize_and_start("partition-level-two");
  if (nontrivial_second_level) {
    partitions =
        partition_level_two(std::span<T const>(recv_elements), grid_comm, comp);
  }
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      "memory after partition level 2: {}",
                      get_max_memory_mb());
  kamping::measurements::timer().stop_and_append();
  kamping::measurements::timer().synchronize_and_start("exchange-level-two");
  if (nontrivial_second_level) {
    recv_elements = exchange_level_two(std::move(recv_elements),
                                       std::move(partitions), grid_comm);
  }
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      "memory after exchange level 2: {}", get_max_memory_mb());
  kamping::measurements::timer().stop_and_append();
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      "exchange level two num recv elems {}",
                      recv_elements.size());

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "recv_elements level 2 {}",
                      recv_elements.size());
  kamping::measurements::timer().synchronize_and_start("local-sorting");
  ips4o::parallel::sort(recv_elements.begin(), recv_elements.end(), comp);
  kamping::measurements::timer().stop_and_append();
  return recv_elements;
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<T>
sort(std::span<T const> elements,
     mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
     Comp &&comp) {
  return sort_impl(elements, grid_comm, std::forward<Comp>(comp));
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<T>
sort(default_init_vector<T> &&elements,
     mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
     Comp &&comp) {
  return sort_impl(std::move(elements), grid_comm, std::forward<Comp>(comp));
}
} // namespace sorting::twolevel
template <typename T, typename Communicator, typename Comp>
default_init_vector<T>
sort(std::span<T const> elements,
     mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
     Comp &&comp) {
  return sorting::twolevel::sort_impl(elements, grid_comm, std::forward<Comp>(comp));
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<T>
sort(default_init_vector<T> &&elements,
     mpi::MemoryAwareGridCommmunicator<Communicator> const &grid_comm,
     Comp &&comp) {
  return sorting::twolevel::sort_impl(std::move(elements), grid_comm, std::forward<Comp>(comp));
}

} // namespace kamsta
//
