#pragma once

#include "detail/configuration.hpp"
#include "kamsta/definitions.hpp"
#include <optional>
#include <utility>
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
  virtual auto get_mst_edges() -> std::vector<kamsta::WEdge> & = 0;
  virtual auto
  get_mst_edge_ids() -> std::optional<kamsta::default_init_vector<kamsta::GlobalEdgeId>> = 0;
  virtual ~AbstractAlgorithm() = default;
};

class KamstaAlgorithm : public AbstractAlgorithm {
public:
  KamstaAlgorithm(mst::benchmark::Parameters params) : params_{std::move(params)} {}
  void process_input(std::vector<kamsta::WEdge> edges) override;
  auto get_mst_edges() -> std::vector<kamsta::WEdge> & override { return mst_edges_; }
  auto get_mst_edge_ids() -> std::optional<
      kamsta::default_init_vector<kamsta::GlobalEdgeId>> override {
    return std::nullopt;
  }

protected:
  mst::benchmark::Parameters params_;
  std::vector<kamsta::WEdge> input_edges_;
  std::vector<kamsta::WEdge> mst_edges_;
  kamsta::default_init_vector<kamsta::GlobalEdgeId> mst_edge_ids_;
};

class Boruvka : public KamstaAlgorithm {
public:
  using KamstaAlgorithm::KamstaAlgorithm;
  void run() override;
};

class BoruvkaDebug : public KamstaAlgorithm {
public:
  using KamstaAlgorithm::KamstaAlgorithm;
  void run() override;
  auto get_mst_edge_ids() -> std::optional<
      kamsta::default_init_vector<kamsta::GlobalEdgeId>> override {
    return std::make_optional(mst_edge_ids_);
  }

private:
};

class FilterBoruvka : public KamstaAlgorithm {
public:
  using KamstaAlgorithm::KamstaAlgorithm;
  void run() override;
};

class FilterBoruvkaDebug : public KamstaAlgorithm {
public:
  using KamstaAlgorithm::KamstaAlgorithm;
  void run() override;
  auto get_mst_edge_ids() -> std::optional<
      kamsta::default_init_vector<kamsta::GlobalEdgeId>> override {
    return std::make_optional(mst_edge_ids_);
  }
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
