#include "kamsta/algorithms/local_preprocessing/local_edge_reduction.hpp"

namespace kamsta {

template void discard_local_non_mst_edges(std::span<WEdge>&, VertexRange, VertexRange, bool);
}
