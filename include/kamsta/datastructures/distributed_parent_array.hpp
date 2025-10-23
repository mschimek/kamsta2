#pragma once

#include "kamsta/utils/indexed_data.hpp"
#include "kamsta/utils/mpi/grid_communicators.hpp"
#include "kamsta/utils/mpi_utils.hpp"

#include <memory>

namespace kamsta {

template <typename T, typename Communicator> class DistributedArray;

class ParentArray {
  using Communicator = mpi::MemoryAwareGridCommmunicator<mpi::MultithreadComm>;

public:
  using IndexedVId = IndexValue<VId>;
  ParentArray(Communicator const &comm, std::size_t n);
  ~ParentArray();
  ParentArray(ParentArray &&) noexcept;
  ParentArray &operator=(ParentArray &&) noexcept;

  default_init_vector<VId> &get_local_array();
  default_init_vector<IndexedVId> get_parents(std::span<VId const> vertices) const;
  void update(std::span<IndexedVId const> new_parents);
  void shortcut();

private:
  Communicator const *comm_;
  std::unique_ptr<
      DistributedArray<VId, typename Communicator::GlobalCommunicator>>
      parents_;
};
} // namespace kamsta
