#include "kamsta/algorithms/filter_substeps/rename_edges.hpp"
#include "kamsta/algorithms/filter_substeps/detail/edge_renaming.hpp"

namespace kamsta {
template default_init_vector<WEdgeId>
rename_edges(default_init_vector<WEdgeId> edges,
             ParentArray const &parent_array, mpi::CommCtxView ctx,
             AlltoallConfig const &alltoall_config);

template default_init_vector<SmallWEdgeId>
rename_edges(default_init_vector<SmallWEdgeId> edges,
             ParentArray const &parent_array, mpi::CommCtxView ctx,
             AlltoallConfig const &alltoall_config);
}
