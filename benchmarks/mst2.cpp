#include "kagen/context.h"
#include <string>

#include <CLI/App.hpp>
#include <CLI/Config.hpp>
#include <CLI/Formatter.hpp>
#include <backward.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/printer.hpp>
#include <kamping/measurements/timer.hpp>

#include "CLI_mpi.hpp"
#include "kamsta/definitions.hpp"

namespace mst {

namespace benchmark {

enum class Graphtype { gnm, rgg2d, rgg3d, rhg, rmat, grid2d };
enum class CheckLevel { no_checks, check_result };
enum class Algorithm { boruvka, filter_boruvka, sequential_kruskal };

template <typename Value>
std::string get_first_key(std::map<std::string, Value> const& string_value_map, Value const& value) {
    for (auto const& [cur_key, cur_value]: string_value_map) {
        if (value == cur_value) {
            return cur_key;
        }
    }
    return "NOT_FOUND";
}

std::map<std::string, Algorithm> string_algorithm{
    {"boruvka", Algorithm::boruvka},
    {"filter-boruvka", Algorithm::filter_boruvka},
    {"sequential-kruskal", Algorithm::sequential_kruskal}
};

std::map<std::string, CheckLevel> string_check_level{
    {"no_checks", CheckLevel::no_checks}, {"check_result", CheckLevel::check_result}
};

struct Parameters {
    // general setup parameter like input config, check level etc.
    std::string kagen_option_string = "";
    Graphtype   graphtype           = Graphtype::gnm;
    std::size_t num_vertices        = 1'000;
    std::size_t num_edges           = 10'000;
    std::size_t num_iterations      = 1;
    std::size_t maximum_weight      = 1u << 15;
    std::size_t num_pe              = 1;
    std::size_t num_threads         = 1;
    std::string infile_directory    = "";
    std::string output_file         = "stdcout";
    std::string json_output_path    = "";
    CheckLevel  check_level         = CheckLevel::no_checks;
    Algorithm   algorithm           = Algorithm::boruvka;

    std::vector<std::pair<std::string, std::string>> config() const {
        std::vector<std::pair<std::string, std::string>> config_vector;
        if (kagen_option_string.empty()) {
            config_vector.emplace_back("num_vertices", std::to_string(num_vertices));
            config_vector.emplace_back("num_edges", std::to_string(num_edges));
            // config_vector.emplace_back("graphtype", get_first_key(string_graphtype, graphtype));
        } else {
            kagen::PGeneratorConfig kagen_config;
            kagen_config = kagen::CreateConfigFromString(kagen_option_string, kagen_config);
            if (kagen_config.generator == kagen::GeneratorType::FILE) {
                // kagen option string has no information about number vertices/edges for graphs read from a
                // file
                config_vector.emplace_back("num_vertices", std::to_string(num_vertices));
                config_vector.emplace_back("num_edges", std::to_string(num_edges));
            } else {
                config_vector.emplace_back("num_vertices", std::to_string(kagen_config.n));
                config_vector.emplace_back("num_edges", std::to_string(kagen_config.m));
            }

            std::stringstream sstream;
            sstream << kagen_config.generator;
            config_vector.emplace_back("graphtype", sstream.str());
        }
        config_vector.emplace_back("num_iterations", std::to_string(num_iterations));
        config_vector.emplace_back("num_pe", std::to_string(num_pe));
        config_vector.emplace_back("kagen_option_string", kagen_option_string);
        config_vector.emplace_back("check_level", get_first_key(string_check_level, check_level));
        config_vector.emplace_back("algorithm", get_first_key(string_algorithm, algorithm));
        config_vector.emplace_back("max_weight", std::to_string(maximum_weight));
        return config_vector;
    }

    friend std::ostream& operator<<(std::ostream& out, Parameters const& params) {
        for (auto const& config_entry: params.config()) {
            out << config_entry.first << "=" << config_entry.second << " ";
        }
        return out;
    }
};

auto generate_graph(Parameters& params) {
    kamping::Communicator comm;
    kagen::KaGen          gen(comm.mpi_communicator());
    gen.UseEdgeListRepresentation();
    gen.EnableBasicStatistics();
    kagen::Graph graph;

    auto postprocess_kagen_graphs = [&](auto&& g) {
        params.num_edges    = g.NumberOfGlobalEdges();
        params.num_vertices = g.NumberOfGlobalVertices();
        std::vector<kamsta::WEdge> wedges;
        wedges.reserve(g.NumberOfLocalEdges());
        for (std::size_t i = 0; i < g.NumberOfLocalEdges(); ++i) {
            wedges.emplace_back(g.edges[i].first, g.edges[i].second, g.edge_weights[i]);
        }
        return wedges;
    };

    if (!params.kagen_option_string.empty()) {
        gen.ConfigureEdgeWeightGeneration(
            kagen::EdgeWeightGeneratorType::UNIFORM_RANDOM,
            1u,
            static_cast<kagen::SInt>(params.maximum_weight)
        ); // use this setting as default if not specified otherwise in
           // the option string
        graph = gen.GenerateFromOptionString(params.kagen_option_string);
        return postprocess_kagen_graphs(std::move(graph));
    } else {
        return std::vector<kamsta::WEdge>{};
    }
}

void run_experiments(Parameters params) {
    auto edgelist = generate_graph(params);
}

} // namespace benchmark

} // namespace mst
//
int main(int argc, char** argv) {
    using namespace mst::benchmark;
    kamping::Environment env;

    // enable the custom MPI error handler
    // the handler will be freed upon destruction of this object
    backward::MPIErrorHandler mpi_error_handler(MPI_COMM_WORLD);
    // enable backward for non-MPI failures
    backward::SignalHandling sh;

    kamping::Communicator comm;

    mst::benchmark::Parameters params;
    CLI::App                   app{"MST Benchmark"};
    app.add_option("--kagen-option-string", params.kagen_option_string, "Options passed verbatim to KaGen.");
    app.add_option("--algorithm", params.algorithm, "algorithm to use for mst computation")
        ->transform(CLI::CheckedTransformer(string_algorithm, CLI::ignore_case));
    app.add_option("--num-iterations", params.num_iterations, "number of iterations to execute");
    app.add_option("--checks-level", params.check_level, "level of checks to perform")
        ->transform(CLI::CheckedTransformer(string_check_level, CLI::ignore_case));
    app.add_option("--output-file", params.output_file, "path to output file");
    app.add_option("--json-output-path", params.json_output_path, "path to json output");
    app.add_option("--json_output_path", params.json_output_path, "path to json output");
    app.add_option("--max-weight", params.maximum_weight, "maximum weight of an edge");
    app.add_option("--max_weight", params.maximum_weight, "maximum weight of an edge");

    CLI11_PARSE_MPI(app, argc, argv);
    params.num_pe = comm.size();

    run_experiments(params);
}
