// new algorithm based on the MND-MST algorithm and a dense algorithm proposed by Dehne et al.
// Idea:
// 1. First each PE runs local preprocessing (e.g. local boruvka preprocessing) on its local subgraph + renaming
// 2. We build groups of group_size, with the first processor in each groups acts a leader. All data is gathered there (and removed from the other ranks, these become inactive)
// We repeat the above steps, aber log_(group_size) rounds, all remaining data is on a single pe and we can stop after running the final local processing there.
// Variants: only remove edges not belonging to the local msts, but do not contract vertices. This prevents global renaming (global communication) however, that way we do not shrink the number of vertices, which can easily lead to too much memory consumption.
// Variants: Create new communicators for the leaders -> maybe faster communication, but one has also to pay for the communicator split.
// Variants: instead of doing a local boruvka and then move all data to the leader, one could also run a group-local boruvka algorithm (with simillar contraction constraints as in the local boruvka only case, but involving group-intra communication)
// All of this however, will not be performant on "random graphs", here most edges are cut edges, and running a local boruvka does not really contract a substantial amount of vertices, nor edges. But this is a general problem of the approach which is also a major problem of the MND-MST approach.
