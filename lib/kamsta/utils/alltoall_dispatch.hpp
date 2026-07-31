#pragma once

#include <cstdint>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>

#include <kamping/assertion_levels.hpp>
#include <kamping/checking_casts.hpp>
#include <kamping/collectives/alltoall.hpp>
#include <kamping/collectives/collectives_helpers.hpp>
#include <kamping/communicator.hpp>
#include <kamping/named_parameter_check.hpp>
#include <kamping/named_parameter_selection.hpp>
#include <kamping/named_parameter_types.hpp>
#include <kamping/named_parameters.hpp>
#include <kamping/result.hpp>
#include <kassert/kassert.hpp>
#include <mlx/collectives/pairwise_alltoallv.hpp>
#include <mpi.h>

namespace kamsta {

enum class AlltoallAlgorithm : std::uint8_t { builtin, pairwise };
enum class AlltoallMode : std::uint8_t { direct, grid };
struct AlltoallConfig {
    AlltoallAlgorithm algorithm = AlltoallAlgorithm::builtin;
    AlltoallMode      mode      = AlltoallMode::direct;
};

namespace internal {

/// @brief Drop-in replacement for `kamping::Communicator::alltoallv` which performs the actual data exchange with
/// `mlx::pairwise_alltoallv` instead of `MPI_Alltoallv`.
///
/// Named parameters, defaults (obtaining the recv counts via an alltoall of the send counts, computing the
/// displacements as exclusive prefix sums, resizing the recv buffer) and the returned result object are the same as
/// for `kamping::Communicator::alltoallv`, i.e. \ref kamping::send_buf() and \ref kamping::send_counts() are required
/// and \ref kamping::recv_counts(), \ref kamping::recv_buf(), \ref kamping::send_displs(), \ref kamping::recv_displs(),
/// \ref kamping::send_type() and \ref kamping::recv_type() are optional.
///
/// Note that we do not pull `kamping` into this scope via a using-directive, as this would make the `kassert`
/// namespace used by \c KASSERT ambiguous (KaMPIng ships its own copy of KAssert in `kamping::kassert`).
template <typename Communicator, typename... Args>
auto alltoallv_pairwise(Communicator const& comm, Args... args) {
    namespace kmpi = kamping::internal;
    using kmpi::ParameterType;
    // container type in which KaMPIng allocates the buffers it owns
    using DefaultIntContainer = typename Communicator::template default_container_type<int>;

    KAMPING_CHECK_PARAMETERS(
        Args,
        KAMPING_REQUIRED_PARAMETERS(send_buf, send_counts),
        KAMPING_OPTIONAL_PARAMETERS(recv_counts, recv_buf, send_displs, recv_displs, send_type, recv_type)
    );

    // Get send_buf
    auto const& send_buf  = kmpi::select_parameter_type<ParameterType::send_buf>(args...).construct_buffer_or_rebind();
    using send_value_type = typename std::remove_reference_t<decltype(send_buf)>::value_type;
    using default_recv_value_type = std::remove_const_t<send_value_type>;

    // Get recv_buf
    using DefaultRecvContainer  = typename Communicator::template default_container_type<default_recv_value_type>;
    using default_recv_buf_type = decltype(kamping::recv_buf(kamping::alloc_new<DefaultRecvContainer>));
    auto recv_buf =
        kmpi::select_parameter_type_or_default<ParameterType::recv_buf, default_recv_buf_type>(std::tuple<>(), args...)
            .template construct_buffer_or_rebind<Communicator::template default_container_type>();
    using recv_value_type = typename std::remove_reference_t<decltype(recv_buf)>::value_type;
    static_assert(!std::is_const_v<recv_value_type>, "The receive buffer must not have a const value_type.");

    // Get send/recv types
    auto [send_type, recv_type] =
        kmpi::determine_mpi_datatypes<send_value_type, recv_value_type, decltype(recv_buf)>(args...);
    [[maybe_unused]] constexpr bool send_type_has_to_be_deduced = kmpi::has_to_be_computed<decltype(send_type)>;
    [[maybe_unused]] constexpr bool recv_type_has_to_be_deduced = kmpi::has_to_be_computed<decltype(recv_type)>;

    // Get send_counts
    auto const& send_counts = kmpi::select_parameter_type<ParameterType::send_counts>(args...)
                                  .template construct_buffer_or_rebind<Communicator::template default_container_type>();
    using send_counts_type  = typename std::remove_reference_t<decltype(send_counts)>::value_type;
    static_assert(std::is_same_v<std::remove_const_t<send_counts_type>, int>, "Send counts must be of type int");
    static_assert(!kmpi::has_to_be_computed<decltype(send_counts)>, "Send counts must be given as an input parameter");
    KASSERT(send_counts.size() >= comm.size(), "Send counts buffer is not large enough.", kamping::assert::light);

    // Get recv_counts
    using default_recv_counts_type = decltype(kamping::recv_counts_out(kamping::alloc_new<DefaultIntContainer>));
    auto recv_counts = kmpi::select_parameter_type_or_default<ParameterType::recv_counts, default_recv_counts_type>(
                           std::tuple<>(),
                           args...
    )
                           .template construct_buffer_or_rebind<Communicator::template default_container_type>();
    using recv_counts_type = typename std::remove_reference_t<decltype(recv_counts)>::value_type;
    static_assert(std::is_same_v<std::remove_const_t<recv_counts_type>, int>, "Recv counts must be of type int");

    // Get send_displs
    using default_send_displs_type = decltype(kamping::send_displs_out(kamping::alloc_new<DefaultIntContainer>));
    auto send_displs = kmpi::select_parameter_type_or_default<ParameterType::send_displs, default_send_displs_type>(
                           std::tuple<>(),
                           args...
    )
                           .template construct_buffer_or_rebind<Communicator::template default_container_type>();
    using send_displs_type = typename std::remove_reference_t<decltype(send_displs)>::value_type;
    static_assert(std::is_same_v<std::remove_const_t<send_displs_type>, int>, "Send displs must be of type int");

    // Get recv_displs
    using default_recv_displs_type = decltype(kamping::recv_displs_out(kamping::alloc_new<DefaultIntContainer>));
    auto recv_displs = kmpi::select_parameter_type_or_default<ParameterType::recv_displs, default_recv_displs_type>(
                           std::tuple<>(),
                           args...
    )
                           .template construct_buffer_or_rebind<Communicator::template default_container_type>();
    using recv_displs_type = typename std::remove_reference_t<decltype(recv_displs)>::value_type;
    static_assert(std::is_same_v<std::remove_const_t<recv_displs_type>, int>, "Recv displs must be of type int");

    // Calculate recv_counts if necessary
    constexpr bool do_calculate_recv_counts = kmpi::has_to_be_computed<decltype(recv_counts)>;
    KASSERT(
        comm.is_same_on_all_ranks(do_calculate_recv_counts),
        "Receive counts are given on some ranks and have to be computed on others",
        kamping::assert::light_communication
    );
    if constexpr (do_calculate_recv_counts) {
        recv_counts.resize_if_requested([&]() { return comm.size(); });
        KASSERT(recv_counts.size() >= comm.size(), "Recv counts buffer is not large enough.", kamping::assert::light);
        comm.alltoall(kamping::send_buf(send_counts.get()), kamping::recv_buf(recv_counts.get()));
    } else {
        KASSERT(recv_counts.size() >= comm.size(), "Recv counts buffer is not large enough.", kamping::assert::light);
    }

    // Calculate send_displs if necessary
    constexpr bool do_calculate_send_displs = kmpi::has_to_be_computed<decltype(send_displs)>;
    KASSERT(
        comm.is_same_on_all_ranks(do_calculate_send_displs),
        "Send displacements are given on some ranks and have to be computed on others",
        kamping::assert::light_communication
    );
    if constexpr (do_calculate_send_displs) {
        send_displs.resize_if_requested([&]() { return comm.size(); });
        KASSERT(send_displs.size() >= comm.size(), "Send displs buffer is not large enough.", kamping::assert::light);
        std::exclusive_scan(send_counts.data(), send_counts.data() + comm.size(), send_displs.data(), 0);
    } else {
        KASSERT(send_displs.size() >= comm.size(), "Send displs buffer is not large enough.", kamping::assert::light);
    }

    // Check that send displs and send counts are large enough
    KASSERT(
        // if the send type is user provided, we cannot make any assumptions about the size of the send buffer
        !send_type_has_to_be_deduced
            || *(send_counts.data() + comm.size() - 1) +       // Last element of send_counts
                       *(send_displs.data() + comm.size() - 1) // Last element of send_displs
                   <= kamping::asserting_cast<int>(send_buf.size()),
        kamping::assert::light
    );

    // Calculate recv_displs if necessary
    constexpr bool do_calculate_recv_displs = kmpi::has_to_be_computed<decltype(recv_displs)>;
    KASSERT(
        comm.is_same_on_all_ranks(do_calculate_recv_displs),
        "Receive displacements are given on some ranks and have to be computed on others",
        kamping::assert::light_communication
    );
    if constexpr (do_calculate_recv_displs) {
        recv_displs.resize_if_requested([&]() { return comm.size(); });
        KASSERT(recv_displs.size() >= comm.size(), "Recv displs buffer is not large enough.", kamping::assert::light);
        std::exclusive_scan(recv_counts.data(), recv_counts.data() + comm.size(), recv_displs.data(), 0);
    } else {
        KASSERT(recv_displs.size() >= comm.size(), "Recv displs buffer is not large enough.", kamping::assert::light);
    }

    // Make the recv buffer large enough to hold all received elements
    auto compute_required_recv_buf_size = [&]() {
        return kmpi::compute_required_recv_buf_size_in_vectorized_communication(recv_counts, recv_displs, comm.size());
    };
    recv_buf.resize_if_requested(compute_required_recv_buf_size);
    KASSERT(
        // if the recv type is user provided, we cannot make any assumptions about the required size of the recv buffer
        !recv_type_has_to_be_deduced || recv_buf.size() >= compute_required_recv_buf_size(),
        "Recv buffer is not large enough to hold all received elements.",
        kamping::assert::light
    );

    // Do the actual alltoallv
    [[maybe_unused]] int err = mlx::pairwise_alltoallv(
        send_buf.data(),                // send_buf
        send_counts.data(),             // send_counts
        send_displs.data(),             // send_displs
        send_type.get_single_element(), // send_type
        recv_buf.data(),                // recv_buf
        recv_counts.data(),             // recv_counts
        recv_displs.data(),             // recv_displs
        recv_type.get_single_element(), // recv_type
        comm.mpi_communicator()         // comm
    );
    comm.mpi_error_hook(err, "mlx::pairwise_alltoallv");

    return kmpi::make_mpi_result<std::tuple<Args...>>(
        std::move(recv_buf),    // recv_buf
        std::move(recv_counts), // recv_counts
        std::move(recv_displs), // recv_displs
        std::move(send_displs), // send_displs
        std::move(send_type),   // send_type
        std::move(recv_type)    // recv_type
    );
}

} // namespace internal

/// @brief Performs an alltoallv exchange using the algorithm selected by \p config.
///
/// Takes the same named parameters as `kamping::Communicator::alltoallv` and returns the same result object,
/// independently of the selected algorithm.
///
/// Note that `AlltoallConfig::mode` is not interpreted here: whether the exchange is direct or routed over a grid
/// depends on the communicator (and the number of hops) the caller uses, see `kamsta::mpi::GridCommunicator`.
template <typename Communicator, typename... Args>
auto dispatch_alltoallv(AlltoallConfig const& config, Communicator const& comm, Args... args) {
    switch (config.algorithm) {
        case AlltoallAlgorithm::builtin: {
            return comm.alltoallv(std::move(args)...);
        }
        case AlltoallAlgorithm::pairwise: {
            return internal::alltoallv_pairwise(comm, std::move(args)...);
        }
    }
    std::unreachable();
}

} // namespace kamsta
