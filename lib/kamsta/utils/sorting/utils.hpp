#pragma once

#include <algorithm>
#include <random>
#include <span>
#include <vector>

#include <kamping/measurements/timer.hpp>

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
#include "kamsta/definitions.hpp"
#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/memory_monitoring.hpp"
#include "kamsta/utils/mpi/grid_communicators.hpp"
#include "kamsta/utils/mpi_utils.hpp"

namespace kamsta {
namespace sorting {
template <typename T>
std::vector<T> sample(std::span<T const> elements, std::size_t sample_size, std::size_t seed) {
    std::mt19937   gen(seed);
    std::vector<T> samples(sample_size);
    auto           end = std::sample(elements.begin(), elements.end(), samples.begin(), sample_size, gen);
    samples.erase(end, samples.end());
    return samples;
}

struct SplitterDistribution {
    std::size_t global_sample_size;
    std::size_t global_sample_prefix;
    std::size_t next_level_num_groups;
    std::size_t next_level_group_size;

    friend std::ostream& operator<<(std::ostream& out, SplitterDistribution const& elem) {
        out << "(size: " << elem.global_sample_size << ", prefix: " << elem.global_sample_prefix
            << ", next_num_groups: " << elem.next_level_num_groups
            << ", next_group_size: " << elem.next_level_group_size << ")";
        return out;
    }
};

template <typename Communicator>
SplitterDistribution compute_splitter_distribution(
    std::size_t local_sample_size, Communicator const& comm, std::size_t next_level_group_size
) {
    using namespace kamping::params;

    SplitterDistribution res;
    res.global_sample_size = comm.allreduce_single(send_buf(local_sample_size), op(std::plus<>{}));
    res.global_sample_prefix =
        comm.exscan_single(send_buf(local_sample_size), op(std::plus<>{}), values_on_rank_0(0ull));

    std::size_t remainder                = comm.size() % next_level_group_size;
    bool        is_last_group_incomplete = remainder != 0;
    res.next_level_num_groups            = (comm.size() / next_level_group_size) + is_last_group_incomplete;
    res.next_level_group_size            = next_level_group_size;
    return res;
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<T> compute_splitters(
    std::vector<T>& local_samples, Communicator const& comm, std::size_t next_level_group_size, Comp&& comp
) {
    using namespace kamping::params;
    MPI_Datatype    mpi_type_t = kamping::mpi_datatype<T>();
    int             tag        = 10'000;
    std::mt19937_64 gen(comm.rank());

    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "local sample before sort: {}", local_samples);
    RQuick::sort(mpi_type_t, local_samples, tag, gen, comm.mpi_communicator(), comp);
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "local sample after sort: {}", local_samples);

    auto dist = compute_splitter_distribution(local_samples.size(), comm, next_level_group_size);
    // no splitters are needed if there is only one communication group of size
    // MPI_COMM_WORLD at the second level
    if (dist.next_level_num_groups <= 1) {
        return {};
    }

    std::vector<T> splitters;
    auto           is_local_sample = [&](std::size_t index) {
        return dist.global_sample_prefix <= index && index < dist.global_sample_prefix + local_samples.size();
    };
    std::size_t global_sample_index = 0;
    for (std::size_t i = 1; i < dist.next_level_num_groups; ++i) {
        global_sample_index = static_cast<std::size_t>(std::ceil(
                                  static_cast<double>(i * dist.next_level_group_size * dist.global_sample_size)
                                  / static_cast<double>(comm.size())
                              ))
                              - 1;
        if (is_local_sample(global_sample_index)) {
            std::size_t local_index = global_sample_index - dist.global_sample_prefix;
            splitters.push_back(local_samples[local_index]);
        }
    }
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "local splitters: {}", splitters);
    return comm.allgatherv(send_buf(splitters));
}

/// @check for elements for which no direct link to a proxy of second level
/// exists
template <typename T, typename Communicator>
default_init_vector<T> intra_node_proxy_exchange(
    std::span<T const>                         elements,
    std::span<int>                             destinations,
    mpi::GridCommunicator<Communicator> const& grid_comm,
    AlltoallConfig const&                      alltoall_config
) {
    using namespace kamping;
    auto generate = [&](std::size_t index) {
        return elements[index];
    };
    auto destination = [&](std::size_t index) mutable {
        if (destinations[index] >= grid_comm.inter_node_comm().size_signed()) {
            destinations[index] = -1;
            // send element to ranks [0, last-intra-node-communicator-size) in own
            // intra-node-communicator
            return static_cast<int>((grid_comm.intra_node_rank() + index) % grid_comm.last_intra_node_comm_size());
        } else {
            return -1;
        }
    };

    auto [sbuf, scounts, sdispls] = mpi::prepare_send_buf(
        elements.size(),
        generate,
        destination,
        grid_comm.global_comm().thread_size(),
        grid_comm.intra_node_comm()
    );
    return dispatch_alltoallv(
        alltoall_config,
        grid_comm.intra_node_comm(),
        send_buf(sbuf),
        send_counts(scounts),
        send_displs(sdispls)
    );
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<int>
partition(std::span<T const> elements, Communicator const& comm, std::size_t next_level_group_size, Comp&& comp) {
    auto num_elems_in_group = comm.allreduce_single(kamping::send_buf(elements.size()), kamping::op(std::plus<>{}));

    if (num_elems_in_group == 0) {
        return default_init_vector<int>(elements.size(), 0);
    }

    std::size_t total_sample_size = 64 * comm.size() * static_cast<size_t>(std::log2(num_elems_in_group) + 1.0);
    double      ratio             = static_cast<double>(elements.size()) / static_cast<double>(num_elems_in_group);
    std::size_t sample_size       = static_cast<std::size_t>(ratio * static_cast<double>(total_sample_size));
    auto        local_samples     = sorting::sample(elements, sample_size, comm.rank() + 100u);
    auto        splitters         = sorting::compute_splitters(local_samples, comm, next_level_group_size, comp);

    default_init_vector<int> destinations(elements.size());
    auto                     compute_destination = [&](std::size_t index) {
        auto const it       = std::upper_bound(splitters.begin(), splitters.end(), elements[index], comp);
        destinations[index] = static_cast<int>(std::distance(splitters.begin(), it));
    };
    parallel_for(0, elements.size(), compute_destination);
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "splitters level one {}", splitters);
    return destinations;
}
} // namespace sorting
} // namespace kamsta
template <>
struct fmt::formatter<kamsta::sorting::SplitterDistribution> : fmt::ostream_formatter {};
