#pragma once

#include "detail/configuration.hpp"
#include "kamsta/definitions.hpp"
#include <vector>

class AbstractAlgorithm {
public:
  AbstractAlgorithm() = default;
  AbstractAlgorithm(const AbstractAlgorithm &) = default;
  AbstractAlgorithm(AbstractAlgorithm &&) = delete;
  auto operator=(const AbstractAlgorithm &) -> AbstractAlgorithm & = default;
  auto operator=(AbstractAlgorithm &&) -> AbstractAlgorithm & = delete;

  virtual void process_input(std::vector<kamsta::WEdge>) = 0;
  virtual void run() = 0;
  virtual std::vector<kamsta::WEdge> &get_mst_edges() = 0;
  virtual ~AbstractAlgorithm() = default;
};

class KamstaAlgorithm : public AbstractAlgorithm {
public:
  KamstaAlgorithm(mst::benchmark::Parameters const &params) : params_{params} {}
  void process_input(std::vector<kamsta::WEdge> edges) override {
    input_edges_ = std::move(edges);
  }
  std::vector<kamsta::WEdge> &get_mst_edges() override { return mst_edges_; }

protected:
  mst::benchmark::Parameters params_;
  std::vector<kamsta::WEdge> input_edges_;
  std::vector<kamsta::WEdge> mst_edges_;
};

class Boruvka : public KamstaAlgorithm {
public:
  using KamstaAlgorithm::KamstaAlgorithm;
  void run() override;
};

class FilterBoruvka : public KamstaAlgorithm {
public:
  using KamstaAlgorithm::KamstaAlgorithm;
  void run() override;
};

class BoruvkaAllreduce : public KamstaAlgorithm {
public:
  using KamstaAlgorithm::KamstaAlgorithm;
  void run() override;
};

class GatheringKruskal : public KamstaAlgorithm {
public:
  using KamstaAlgorithm::KamstaAlgorithm;
  void run() override;
};
