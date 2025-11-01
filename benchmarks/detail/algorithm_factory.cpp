#include "detail/algorithm.hpp"

std::unique_ptr<AbstractAlgorithm>
get_algorithm(mst::benchmark::Parameters const &params) {
  switch (params.algorithm) {
  case mst::benchmark::Algorithm::boruvka:
    return std::make_unique<Boruvka>(params);
  case mst::benchmark::Algorithm::boruvka_debug:
    return std::make_unique<BoruvkaDebug>(params);
  case mst::benchmark::Algorithm::filter_boruvka:
    return std::make_unique<FilterBoruvka>(params);
  case mst::benchmark::Algorithm::filter_boruvka_debug:
    return std::make_unique<FilterBoruvkaDebug>(params);
  case mst::benchmark::Algorithm::boruvka_allreduce:
    return std::make_unique<BoruvkaAllreduce>(params);
  case mst::benchmark::Algorithm::gather_kruskal:
    return std::make_unique<GatheringKruskal>(params);
  }
  return std::make_unique<Boruvka>(params);
}
