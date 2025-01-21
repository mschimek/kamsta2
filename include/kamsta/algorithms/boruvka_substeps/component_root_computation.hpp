#pragma once

#include <parlay/primitives.h>
#include <parlay/sequence.h>

#include "kamsta/definitions.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

/**
 * @brief For each local vertex this class contains either the root of the component to which it belongs or its
 * predecessor in the tree spanned by the components root.
 *
 * root
 * |      \
 * pred(v) prev(u)
 * |       |
 * v       u
 * */
class VertexRepresentative {
public:
    VertexRepresentative(std::size_t n) : predecessors_(n), predecessors_owning_ranks_(n) {
        // zero first two bits in predecessors
        parallel_init(predecessors_, [](std::size_t) {
            VId value = VID_UNDEFINED;
            reset_marks(value);
            return value;
        });
        parallel_init(predecessors_owning_ranks_, [](std::size_t) { return PEID_UNDEFINED; });
    }

    void reset_marks() {
        parallel_for(0, predecessors_.size(), [&](std::size_t i) { reset_marks(predecessors_[i]); });
    }

    auto compute_vertices_with_nonfinal_representatives() const {
        auto nonfinal_representatives =
            parlay::sequence<std::uint8_t>::from_function(predecessors_.size(), [&](std::size_t const& i) {
                return !is_root(predecessors_[i]);
            });
        return parlay::pack_index(nonfinal_representatives);
    }

    bool is_representative_final(std::size_t i) const {
        return is_root(predecessors_[i]);
    }

    void set_as_final_representative(std::size_t i, VId representative, PEID owning_pe) {
        predecessors_[i] = representative;
        predecessors_owning_ranks_[i] = owning_pe; // not required?
        mark_as_root(predecessors_[i]);
    }

    void set_as_nonfinal_representative(std::size_t i, VId representative, PEID owning_pe) {
        predecessors_[i] = representative;
        predecessors_owning_ranks_[i] = owning_pe;
    }

    auto& predecessors() {
        return predecessors_;
    }

    auto& predecessors_home_pe() {
        return predecessors_owning_ranks_;
    }

private:
    static constexpr void reset_marks(VId& v) {
        v = clear_bit(v, 0);
        v = clear_bit(v, 1);
    }
    static constexpr void mark_as_root(VId& v) {
        v = set_bit(v, 0);
        v = set_bit(v, 1);
    }
    static constexpr bool is_root(VId v) {
        return is_bit_set(v, 0);
    }

private:
    default_init_vector<VId> predecessors_;
    default_init_vector<VId> predecessors_owning_ranks_;
};
} // namespace kamsta
