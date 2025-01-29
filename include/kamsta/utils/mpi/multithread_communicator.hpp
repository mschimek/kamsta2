#pragma once

#include <cstddef>

#include <kamping/communicator.hpp>
#include <kamping/plugin/plugin_helpers.hpp>

namespace kamsta::mpi {
template <typename Comm, template <typename...> typename DefaultContainerType>
class MultithreadSupport
    : public kamping::plugin::PluginBase<Comm, DefaultContainerType, MultithreadSupport> {
public:
    void set_thread_size(std::size_t num_threads) {
        num_threads_ = num_threads;
    }

    std::size_t thread_size() const {
        return num_threads_;
    }
    int thread_size_signed() const {
        return static_cast<int>(num_threads_);
    }

private:
    std::size_t num_threads_;
};

} // namespace kamsta::mpi
