#pragma once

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
//class VertexRepresentative {
//public:
//    VertexRepresentative(std::size_t n) : predecessors_(n), predecessors_home_pe_(n) {
//        parallel_init(p
//    }
//    auto& predecessors() {
//        return predecessors_;
//    }
//    auto& predecessors_home_pe() {
//        return predecessors_home_pe_;
//    }
//
//private:
//    constexpr void reset_marks(VId& v) {
//        v = clear_bit(v, 0);
//        v = clear_bit(v, 1);
//    }
//    constexpr void mark_as_root(VId& v) {
//        v = set_bit(v, 0);
//        v = set_bit(v, 1);
//    }
//
//private:
//    default_init_vector<VId> predecessors_;
//    default_init_vector<VId> predecessors_home_pe_;
//};
} // namespace kamsta
