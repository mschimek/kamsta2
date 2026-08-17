#pragma once

#include "kamsta/utils/sorting/multilevel_samplesort.hpp"
#include "kamsta/utils/sorting/onelevel_samplesort.hpp"

namespace kamsta {
namespace sorting {

template <typename T, typename Comp>
auto sort_dispatch(
    default_init_vector<T>&&  elements,
    mpi::CommCtxView          ctx,
    Comp&&                    comp,
    bool                      enable_multilevel_sorting,
    std::size_t               avg_message_size_threshold,
    AlltoallConfig const&     alltoall_config,
    MemoryConsumptionLogLevel memory_log_level = MemoryConsumptionLogLevel::none
) -> default_init_vector<T> {
    std::size_t const total_bytes =
        ctx.comm().allreduce_single(kamping::send_buf(elements.size() * sizeof(T)), kamping::op(std::plus<>{}));
    // The average point-to-point message of the exchange: multilevel sorting only pays off below it.
    std::size_t const avg_message_size = total_bytes / (ctx.comm().size() * ctx.comm().size());
    if (!enable_multilevel_sorting || avg_message_size >= avg_message_size_threshold) {
        return sorting::onelevel::sort(
            std::move(elements),
            ctx,
            std::forward<Comp>(comp),
            alltoall_config,
            memory_log_level
        );
    }
    return sorting::multilevel::sort(
        std::move(elements),
        ctx,
        std::forward<Comp>(comp),
        alltoall_config,
        memory_log_level
    );
}
} // namespace sorting
} // namespace kamsta
