#pragma once

#include <kamping/mpi_datatype.hpp>
#include <kassert/kassert.hpp>
#include <mpi.h>

#include "kamsta/definitions.hpp"

namespace kamsta::mpi {

template <typename T, typename Communicator>
std::pair<default_init_vector<T>, default_init_vector<T>>
one_dimensional_neighbor_exchange(default_init_vector<T> const &send_left_data,
                                  default_init_vector<T> const &send_right_data,
                                  Communicator const &comm) {
  auto exchange = [&comm](int destination, int source,
                          auto const &send_buffer) {
    int send_count = static_cast<int>(send_buffer.size());
    int recv_count = -1;
    MPI_Sendrecv(&send_count, 1, MPI_INT, destination, 0, &recv_count, 1,
                 MPI_INT, source, MPI_ANY_TAG, comm.mpi_communicator(),
                 MPI_STATUS_IGNORE);
    KASSERT(recv_count >= 0);
    default_init_vector<T> recv_buffer(static_cast<std::size_t>(recv_count));
    MPI_Sendrecv(send_buffer.data(), send_count, kamping::mpi_datatype<T>(),
                 destination, 0, recv_buffer.data(), recv_count,
                 kamping::mpi_datatype<T>(), source, MPI_ANY_TAG,
                 comm.mpi_communicator(), MPI_STATUS_IGNORE);
    return recv_buffer;
  };

  int const left_neighbor =
      (comm.rank_signed() + comm.size_signed() - 1) % comm.size_signed();
  int const right_neighbor = (comm.rank_signed() + 1) % comm.size_signed();
  // send left/recv right
  auto recv_buffer_right =
      exchange(left_neighbor, right_neighbor, send_left_data);
  // send right/recv left
  auto recv_buffer_left =
      exchange(right_neighbor, left_neighbor, send_right_data);
  return std::make_pair(std::move(recv_buffer_left),
                        std::move(recv_buffer_right));
}

template <typename T, typename Communicator>
auto one_dimensional_neighbor_exchange(std::optional<T> const &send_left_data,
                                       std::optional<T> const &send_right_data,
                                       Communicator const &comm)
    -> std::pair<std::optional<T>, std::optional<T>> {
  auto exchange =
      [&comm](int destination, int source,
              std::optional<T> const &send_buffer) -> std::optional<T> {
    int send_count = send_buffer ? 1 : 0;
    int recv_count = -1;
    MPI_Sendrecv(&send_count, 1, MPI_INT, destination, 0, &recv_count, 1,
                 MPI_INT, source, MPI_ANY_TAG, comm.mpi_communicator(),
                 MPI_STATUS_IGNORE);
    KASSERT(recv_count >= 0);
    KASSERT(recv_count <= 1);
    const T *send_ptr =
        send_buffer ? std::addressof(send_buffer.value()) : nullptr;
    if (recv_count == 1) {
      std::optional<T> recv_elem(std::in_place);
      MPI_Sendrecv(send_ptr, send_count, kamping::mpi_datatype<T>(),
                   destination, 0, std::addressof(recv_elem.value()),
                   recv_count, kamping::mpi_datatype<T>(), source, MPI_ANY_TAG,
                   comm.mpi_communicator(), MPI_STATUS_IGNORE);
      return recv_elem;
    } else {
      MPI_Sendrecv(send_ptr, send_count, kamping::mpi_datatype<T>(),
                   destination, 0, nullptr, 0, kamping::mpi_datatype<T>(),
                   source, MPI_ANY_TAG, comm.mpi_communicator(),
                   MPI_STATUS_IGNORE);
      return std::nullopt;
    }
  };

  int const left_neighbor =
      (comm.rank_signed() + comm.size_signed() - 1) % comm.size_signed();
  int const right_neighbor = (comm.rank_signed() + 1) % comm.size_signed();
  // send left/recv right
  auto recv_elem_right =
      exchange(left_neighbor, right_neighbor, send_left_data);
  // send right/recv left
  auto recv_elem_left =
      exchange(right_neighbor, left_neighbor, send_right_data);
  return std::make_pair(std::move(recv_elem_left), std::move(recv_elem_right));
}
} // namespace kamsta::mpi
