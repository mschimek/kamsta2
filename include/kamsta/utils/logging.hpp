#pragma once

#include <kamping/collectives/gather.hpp>
#include <kamping/communicator.hpp>
#include <spdlog/fmt/ranges.h>
#include <spdlog/pattern_formatter.h>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/sinks/dist_sink.h>
#include <spdlog/sinks/sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

namespace kamsta::logging {

// Taken from kamping/examples (and written by Tim Niklas Uhl)
class rank_formatter : public spdlog::custom_flag_formatter {
public:
    void format(spdlog::details::log_msg const&, std::tm const&, spdlog::memory_buf_t& dest) override {
        auto rank_string = std::to_string(kamping::comm_world().rank());
        dest.append(rank_string);
    }
    std::unique_ptr<custom_flag_formatter> clone() const override {
        return spdlog::details::make_unique<rank_formatter>();
    }
};
class size_formatter : public spdlog::custom_flag_formatter {
public:
    void format(spdlog::details::log_msg const&, std::tm const&, spdlog::memory_buf_t& dest) override {
        auto size_string = std::to_string(kamping::comm_world().size());
        dest.append(size_string);
    }
    std::unique_ptr<custom_flag_formatter> clone() const override {
        return spdlog::details::make_unique<size_formatter>();
    }
};

template <typename Mutex>
class mpi_gather_on_root_sink : public spdlog::sinks::dist_sink<Mutex> {
public:
    mpi_gather_on_root_sink() = default;
    explicit mpi_gather_on_root_sink(std::vector<std::shared_ptr<spdlog::sinks::sink>> sinks)
        : spdlog::sinks::dist_sink<Mutex>(std::move(sinks)){};

protected:
    void sink_it_(spdlog::details::log_msg const& msg) override {
        // log_msg is a struct containing the log entry info like level, timestamp, thread id etc.
        // msg.payload (before v1.3.0: msg.raw) contains pre formatted log

        // If needed (very likely but not mandatory), the sink formats the message before sending it to its final
        // destination:

        using namespace kamping;
        auto [gathered_msg, recv_counts] =
            comm_world().gatherv(send_buf(msg.payload), recv_buf_out(alloc_new<std::string>), recv_counts_out());
        std::string rank_msg;
        std::size_t curr_offset = 0;
        for (std::size_t rank = 0; rank < recv_counts.size(); ++rank) {
            auto str_view =
                std::string_view(gathered_msg).substr(curr_offset, static_cast<std::size_t>(recv_counts[rank]));
            curr_offset += static_cast<std::size_t>(recv_counts[rank]);

            rank_msg.append("\n\t");
            rank_msg.append("[" + std::to_string(rank) + "/" + std::to_string(world_size()) + "] ");
            rank_msg.append(str_view);
            // std::cout << rank_msg << std::endl;
        }
        if (comm_world().rank() == 0) {
            auto msg_tmp    = msg;
            msg_tmp.payload = std::string_view(rank_msg);
            spdlog::sinks::dist_sink<Mutex>::sink_it_(msg_tmp);
        }
    }

private:
    // std::unique_ptr < spdlog::pattern_formatter = std::make_unique<spdlog::pattern_formatter>();
    // formatter->add_flag<rank_formatter>('r');
    // formatter->add_flag<size_formatter>('s');
    // formatter->set_pattern("[%r/%s] [%^%l%$] %v");
};

using mpi_gather_on_root_sink_mt = mpi_gather_on_root_sink<std::mutex>;
using mpi_gather_on_root_sink_st = mpi_gather_on_root_sink<spdlog::details::null_mutex>;

template <typename Factory>
auto stdout_mpi_gather_on_root(std::string const& logger_name) -> std::shared_ptr<spdlog::logger> {
    return Factory::template create<mpi_gather_on_root_sink_mt>(
        logger_name,
        spdlog::sinks_init_list({std::make_shared<spdlog::sinks::stdout_color_sink_mt>()})
    );
}

inline void setup_spd_logging() {
    auto formatter = std::make_unique<spdlog::pattern_formatter>();
    formatter->add_flag<rank_formatter>('r');
    formatter->add_flag<size_formatter>('s');
    formatter->set_pattern("[%^%l%$][R%r/%s] [%^%l%$] %v");
    spdlog::default_logger()->set_formatter(std::move(formatter));
    kamsta::logging::stdout_mpi_gather_on_root<spdlog::synchronous_factory>("gather-root");
}
} // namespace kamsta::logging
