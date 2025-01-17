#pragma once

#include <unordered_map>
#include <vector>

#include "kamsta/definitions.hpp"

namespace kamsta {
class UnionFind {
public:
    UnionFind(std::size_t n) : data(n, -1) {}
    void unite(VId a, VId b) {
        VId root_a = find(a);
        VId root_b = find(b);
        if (root_a == root_b)
            return;
        if (data[root_b] < data[root_a])
            std::swap(root_b, root_a); // sizes are encoded as negative integers
        data[root_a] += data[root_b];
        data[root_b] = static_cast<std::int64_t>(root_a);
    }
    VId find(VId a) {
        if (data[a] < 0)
            return a;
        VId parent = static_cast<VId>(data[a]);
        data[a]    = static_cast<std::int64_t>(find(parent));
        return static_cast<VId>(data[a]);
    }

private:
    std::vector<std::int64_t> data;
};
} // namespace kamsta
