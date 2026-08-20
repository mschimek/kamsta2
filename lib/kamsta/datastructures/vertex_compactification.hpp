#pragma once

#include <atomic>
#include <span>

#include <kassert/kassert.hpp>

#include "kamsta/datastructures/growt.hpp"
#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/parlay/warnings_guard/primitives.hpp"
#include "kamsta/utils/parallelism.hpp"

namespace kamsta {

/// @brief Flags every vertex of \param vertex_range that is not the source of one of \param edges,
/// indexed by local id.
template <typename EdgeType>
auto get_isolated_lookup_table(std::span<EdgeType const> edges, VertexRange vertex_range)
    -> default_init_vector<std::uint8_t> {
    default_init_vector<std::uint8_t> is_isolated(vertex_range.size());
    parallel_for(0U, is_isolated.size(), [&](std::size_t idx) { is_isolated[idx] = 1U; });
    parallel_for(0U, edges.size(), [&](std::size_t idx) {
        auto src       = edges[idx].get_src();
        auto local_src = vertex_range.to_local_index(src);
        std::atomic_ref<std::uint8_t>{is_isolated[local_src]}.store(0U, std::memory_order_relaxed);
    });
    return is_isolated;
}

class TrivialVertexStorage {
public:
    template <typename EdgeType>
    TrivialVertexStorage(std::span<EdgeType const> edges) : vertex_range_{edges} {}

    explicit TrivialVertexStorage(VertexRange vertex_range) : vertex_range_{vertex_range} {}

    LocalVId get_local_id(VId v) const {
        return static_cast<LocalVId>(v - vertex_range_.begin());
    }

    VId get_global_id(LocalVId v) const {
        return v + vertex_range_.begin();
    }

    std::size_t local_n() const {
        return vertex_range_.size();
    }

    VertexRange get_vertex_range() const {
        return vertex_range_;
    }

private:
    VertexRange vertex_range_;
};

class CompactedLocalVertexStorage {
public:
    template <typename EdgeType>
    CompactedLocalVertexStorage(std::span<EdgeType const> sorted_edges)
        : vertex_range_{sorted_edges, true},
          local_to_global_mapping_{compute_compact_local_to_global_mapping(sorted_edges)},
          num_compacted_vertices_{local_to_global_mapping_.size()},
          global_to_local_mapping_{static_cast<std::size_t>(static_cast<double>(num_compacted_vertices_) * 1.25)} {
        parallel_for(0, local_to_global_mapping_.size(), [&](std::size_t index) {
            auto const& global_name = local_to_global_mapping_[index];
            auto [it, is_inserted]  = global_to_local_mapping_.insert(global_name + 1, index);
            if (it == global_to_local_mapping_.end()) {
                std::abort(); // do check recommened by growt author
            }
        });
    }

    LocalVId get_local_id(VId v) const {
        auto it = global_to_local_mapping_.find(v + 1);
        KASSERT(it != global_to_local_mapping_.end());
        return static_cast<LocalVId>((*it).second);
    }

    VId get_global_id(LocalVId v) const {
        KASSERT(v < num_compacted_vertices_);
        return local_to_global_mapping_[v];
    }

    std::size_t local_n() const {
        return num_compacted_vertices_;
    }

    VertexRange const& get_vertex_range() const {
        return vertex_range_;
    }

private:
    template <typename EdgeType>
    default_init_vector<LocalVId> mark_first_source_occurrence(std::span<EdgeType const> sorted_edges) {
        KASSERT(std::is_sorted(sorted_edges.begin(), sorted_edges.end(), SrcDstOrder<EdgeType>{}));
        if (sorted_edges.empty()) {
            return {};
        }
        default_init_vector<LocalVId> marks(sorted_edges.size());
        marks[0u] = 1;
        parallel_for(1, sorted_edges.size(), [&](std::size_t index) {
            auto const& prev_source = sorted_edges[index - 1].get_src();
            auto const& curr_source = sorted_edges[index].get_src();
            marks[index]            = static_cast<LocalVId>(prev_source != curr_source);
        });
        return marks;
    }

    template <typename EdgeType>
    default_init_vector<LocalVId> compute_compact_names(std::span<EdgeType const> sorted_edges) {
        if (sorted_edges.empty()) {
            return {};
        }
        auto marks = mark_first_source_occurrence(sorted_edges);
        marks[0u]  = 0u; // compact vertex names should start with 0
        parlay::scan_inclusive_inplace(marks);
        return marks;
    }

    template <typename EdgeType>
    default_init_vector<VId> compute_compact_local_to_global_mapping(std::span<EdgeType const> sorted_edges) {
        KASSERT(std::is_sorted(sorted_edges.begin(), sorted_edges.end(), SrcDstOrder<EdgeType>{}));
        if (sorted_edges.empty()) {
            return {};
        }
        auto prefix_sum = compute_compact_names(sorted_edges);
        KASSERT(prefix_sum.size() == sorted_edges.size());
        std::size_t const num_unique_source_vertices = prefix_sum.back() + 1u; // compact names are zero-indexed

        // Iterate over all (src,dst)-sorted edges (and the corresponding prefix sum based on the marked vertices).
        // For each first occurenece of a src write the corresponding compact index into the local_to_global_mapping
        KASSERT(num_unique_source_vertices > 0);
        default_init_vector<VId> local_to_global_mapping(num_unique_source_vertices);
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wnull-dereference"
#endif
        local_to_global_mapping.front() = sorted_edges.front().get_src();
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif
        parallel_for(1, sorted_edges.size(), [&](std::size_t index) {
            auto const& prev_source = sorted_edges[index - 1].get_src();
            auto const& curr_source = sorted_edges[index].get_src();
            if (prev_source != curr_source) {
                LocalVId compact_name                 = prefix_sum[index];
                local_to_global_mapping[compact_name] = curr_source;
            }
        });
        return local_to_global_mapping;
    }

private:
    VertexRange              vertex_range_;
    default_init_vector<VId> local_to_global_mapping_;
    std::size_t              num_compacted_vertices_;
    growt::GlobalVIdMap<VId> global_to_local_mapping_;
};
} // namespace kamsta

template <>
struct fmt::formatter<kamsta::VertexRange> : fmt::ostream_formatter {};
