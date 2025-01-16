#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {
inline std::vector<WEdge> boruvka(std::vector<WEdge>&& edges) {
    DistributedGraph<WEdge> graph(parallel_init(edges));
    std::cout << graph << std::endl;
    return std::vector<WEdge>{};
}
} // namespace kamsta
