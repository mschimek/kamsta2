#include "detail/algorithm_factory.hpp"

namespace mst::benchmark {

auto get_algorithm(KamstaConfig const& config) -> std::unique_ptr<KamstaAbstractAlgorithm> {
    switch (config.algorithm) {
        case Algorithm::boruvka:
            return std::make_unique<Boruvka>(config);
        case Algorithm::boruvka_debug:
            return std::make_unique<BoruvkaDebug>(config);
        case Algorithm::filter_boruvka:
            return std::make_unique<FilterBoruvka>(config);
        case Algorithm::filter_boruvka_debug:
            return std::make_unique<FilterBoruvkaDebug>(config);
        case Algorithm::boruvka_allreduce:
            return std::make_unique<BoruvkaAllreduce>(config);
        case Algorithm::repeated_merging:
            return std::make_unique<RepeatedMerging>(config);
        case Algorithm::gather_kruskal:
            return std::make_unique<GatheringKruskal>(config);
    }
    return std::make_unique<Boruvka>(config);
}

} // namespace mst::benchmark
