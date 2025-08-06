#include "RQuick/RQuick.hpp"
#include "kamping/mpi_datatype.hpp"
#include <vector>

int main(int argc, char **argv) {

  int tag = 10'000;
  std::mt19937_64 gen(0);
  std::vector<int> vec{1, 2, 3};
  RQuick::sort(MPI_INT, vec, tag, gen, MPI_COMM_WORLD, std::less<int>{});
}
