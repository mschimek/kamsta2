#pragma once

#include <kamping/communicator.hpp>
#include <spdlog/fmt/ranges.h>
#include <spdlog/pattern_formatter.h>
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

inline void setup_spd_logging() {
    auto formatter = std::make_unique<spdlog::pattern_formatter>();
    formatter->add_flag<rank_formatter>('r');
    formatter->add_flag<size_formatter>('s');
    formatter->set_pattern("[%r/%s] [%^%l%$] %v");
    spdlog::set_formatter(std::move(formatter));
    spdlog::default_logger()->set_level(spdlog::level::debug);
}
} // namespace kamsta::logging
