#include "kamsta/algorithms/local_preprocessing/local_edge_reduction.hpp"

namespace kamsta {

template default_init_vector<WEdgeId>
    discard_local_non_mst_edges(EdgeView<WEdgeId>);

template default_init_vector<SmallWEdgeId>
    discard_local_non_mst_edges(EdgeView<SmallWEdgeId>);
}
