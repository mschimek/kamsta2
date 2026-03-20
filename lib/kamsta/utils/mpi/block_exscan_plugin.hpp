#pragma once

#include <kamping/collectives/alltoall.hpp>
#include <kamping/collectives/barrier.hpp>
#include <kamping/collectives/ibarrier.hpp>
#include <kamping/communicator.hpp>
#include <kamping/environment.hpp>
#include <kamping/named_parameter_filtering.hpp>
#include <kamping/named_parameter_selection.hpp>
#include <kamping/named_parameter_types.hpp>
#include <kamping/p2p/iprobe.hpp>
#include <kamping/p2p/isend.hpp>
#include <kamping/p2p/recv.hpp>
#include <kamping/plugin/plugin_helpers.hpp>
#include <kamping/request_pool.hpp>
#include <kamping/result.hpp>

namespace kamsta::mpi {

template <typename Comm, template <typename...> typename DefaultContainerType>
class BlockExscan : public kamping::plugin::PluginBase<Comm, DefaultContainerType, BlockExscan> {
public:
    template <typename... Args>
    void block_exscan(Args... args) const;
};

template <typename Comm, template <typename...> typename DefaultContainerType>
template <typename... Args>
void BlockExscan<Comm, DefaultContainerType>::block_exscan(Args... args) const {
    using namespace kamping;
    using namespace kamping::internal;
    auto& self = this->to_communicator();

    KAMPING_CHECK_PARAMETERS(
        Args,
        KAMPING_REQUIRED_PARAMETERS(send_buf, op),
        KAMPING_OPTIONAL_PARAMETERS(recv_buf, send_recv_type, values_on_rank_0)
    );
    // Get the send buffer and deduce the send and recv value types.
    auto const send_buf =
        internal::select_parameter_type<ParameterType::send_buf>(args...).construct_buffer_or_rebind();
    using send_value_type = typename std::remove_reference_t<decltype(send_buf)>::value_type;
    KASSERT(
        is_same_on_all_ranks(send_buf.size()),
        "The send buffer has to be the same size on all ranks.",
        assert::light_communication
    );

    // Deduce the recv buffer type and get (if provided) the recv buffer or allocate one (if not provided).
    using default_recv_value_type = std::remove_const_t<send_value_type>;
    using default_recv_buf_type   = decltype(recv_buf(alloc_new<DefaultContainerType<default_recv_value_type>>));
    auto recv_buf =
        select_parameter_type_or_default<ParameterType::recv_buf, default_recv_buf_type>(std::tuple(), args...)
            .template construct_buffer_or_rebind<DefaultContainerType>();

    // Get the send_recv_type.
    auto send_recv_type = determine_mpi_send_recv_datatype<send_value_type, decltype(recv_buf)>(args...);
    [[maybe_unused]] constexpr bool send_recv_type_is_in_param = !has_to_be_computed<decltype(send_recv_type)>;

    // Get the operation used for the reduction. The signature of the provided function is checked while building.
    auto& operation_param = select_parameter_type<ParameterType::op>(args...);
    auto  operation       = operation_param.template build_operation<send_value_type>();

    

    // Resize the recv buffer to the same size as the send buffer; get the pointer needed for the MPI call.
    auto compute_required_recv_buf_size = [&]() {
        return asserting_cast<size_t>(send_buf.size());
    };
    recv_buf.resize_if_requested(compute_required_recv_buf_size);
    KASSERT(
        // if the send_recv type is user provided, kamping cannot make any assumptions about the required size of
        // the recv buffer
        send_recv_type_is_in_param || recv_buf.size() >= compute_required_recv_buf_size(),
        "Recv buffer is not large enough to hold all received elements.",
        assert::light
    );

    for(std::size_t i = 0; i < send_buf.size(); ++i) {
    }

    // Perform the MPI_Allreduce call and return.
    [[maybe_unused]] int err = MPI_Exscan(
        send_buf.data(),                      // sendbuf
        recv_buf.data(),                      // recvbuf,
        send_recv_count.get_single_element(), // count
        send_recv_type.get_single_element(),  // datatype,
        operation.op(),                       // op
        self.mpi_communicator()               // communicator
    );
    this->mpi_error_hook(err, "MPI_Exscan");

    // MPI_Exscan leaves the recv_buf on rank 0 in an undefined state. We set it to the value provided via
    //  values_on_rank_0() if given. If values_on_rank_0() is not given and the operation is a built-in operation on
    //  a
    // built-in data-type, we set the value on rank 0 to the identity of that operation on that datatype (e.g. 0 for
    // addition on integers).
    if (self.rank() == 0) {
        constexpr bool has_values_on_rank_0_param = has_parameter_type<ParameterType::values_on_rank_0, Args...>();
        // We decided not to enforce having to provide values_on_rank_0() for a operation for which we cannot
        // auto-deduce the identity, as this would introduce a parameter which is required in some situtations in
        // KaMPIng, but never in MPI.
        if constexpr (has_values_on_rank_0_param) {
            auto values_on_rank_0_param =
                select_parameter_type<ParameterType::values_on_rank_0>(args...).construct_buffer_or_rebind();
            KASSERT(
                // if the send_recv type is user provided, kamping cannot make any assumptions about the required
                // size of the recv buffer
                (send_recv_type_is_in_param || values_on_rank_0_param.size() == 1
                 || values_on_rank_0_param.size() == asserting_cast<size_t>(send_recv_count.get_single_element())),
                "on_rank_0 has to either be of size 1 or of the same size as the recv_buf.",
                assert::light
            );
            if (values_on_rank_0_param.size() == 1) {
                std::fill_n(
                    recv_buf.data(),
                    asserting_cast<size_t>(send_recv_count.get_single_element()),
                    *values_on_rank_0_param.data()
                );
            } else {
                std::copy_n(values_on_rank_0_param.data(), values_on_rank_0_param.size(), recv_buf.data());
            }
        } else if constexpr (operation.is_builtin) {
            std::fill_n(
                recv_buf.data(),
                asserting_cast<size_t>(send_recv_count.get_single_element()),
                operation.identity()
            );
        }
    }

    return make_mpi_result<std::tuple<Args...>>(
        std::move(recv_buf),
        std::move(send_recv_count),
        std::move(send_recv_type)
    );
}

} // namespace kamsta::mpi
