#include "simulator.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

[[nodiscard]] uint64_t parse_u64(std::string_view text, const char* name) {
    try {
        return std::stoull(std::string(text));
    } catch (...) {
        throw std::invalid_argument(std::string("invalid value for ") + name);
    }
}

[[nodiscard]] double parse_double(std::string_view text, const char* name) {
    try {
        return std::stod(std::string(text));
    } catch (...) {
        throw std::invalid_argument(std::string("invalid value for ") + name);
    }
}

void print_help() {
    std::cout
        << "Adaptive hard-particle simulator\n\n"
        << "Usage:\n"
        << "  particle_sim [options]\n"
        << "  particle_sim --validate [options]\n\n"
        << "Options:\n"
        << "  --scheduler allpairs|fixed|adaptive\n"
        << "  --workload uniform|clustered|two-temperature|jet|expansion\n"
        << "  --n N\n"
        << "  --events N\n"
        << "  --phi VALUE\n"
        << "  --horizon VALUE\n"
        << "  --cell-factor VALUE\n"
        << "  --heap-arity 2|4|8\n"
        << "  --seed N\n"
        << "  --adaptive-min-horizon VALUE\n"
        << "  --adaptive-max-horizon VALUE\n"
        << "  --adaptive-levels N\n"
        << "  --adaptive-explore-period N\n"
        << "  --csv\n"
        << "  --validate\n"
        << "  --help\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        aps::RunConfig config;
        bool csv = false;
        bool validate = false;

        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            auto require_value = [&](const char* option) -> std::string_view {
                if (i + 1 >= argc) {
                    throw std::invalid_argument(std::string("missing value for ") + option);
                }
                return argv[++i];
            };

            if (arg == "--help") {
                print_help();
                return 0;
            }
            if (arg == "--csv") {
                csv = true;
            } else if (arg == "--validate") {
                validate = true;
            } else if (arg == "--scheduler") {
                const auto parsed = aps::parse_scheduler(require_value("--scheduler"));
                if (!parsed) throw std::invalid_argument("unknown scheduler");
                config.scheduler = *parsed;
            } else if (arg == "--workload") {
                const auto parsed = aps::parse_workload(require_value("--workload"));
                if (!parsed) throw std::invalid_argument("unknown workload");
                config.workload = *parsed;
            } else if (arg == "--n") {
                config.particle_count = static_cast<uint32_t>(parse_u64(require_value("--n"), "--n"));
            } else if (arg == "--events") {
                config.target_physical_events = parse_u64(require_value("--events"), "--events");
            } else if (arg == "--phi") {
                config.packing_fraction = parse_double(require_value("--phi"), "--phi");
            } else if (arg == "--horizon") {
                config.horizon = parse_double(require_value("--horizon"), "--horizon");
            } else if (arg == "--cell-factor") {
                config.cell_factor = parse_double(require_value("--cell-factor"), "--cell-factor");
            } else if (arg == "--heap-arity") {
                config.heap_arity = static_cast<uint32_t>(parse_u64(require_value("--heap-arity"), "--heap-arity"));
            } else if (arg == "--seed") {
                config.seed = parse_u64(require_value("--seed"), "--seed");
            } else if (arg == "--adaptive-min-horizon") {
                config.adaptive_min_horizon = parse_double(require_value("--adaptive-min-horizon"), "--adaptive-min-horizon");
            } else if (arg == "--adaptive-max-horizon") {
                config.adaptive_max_horizon = parse_double(require_value("--adaptive-max-horizon"), "--adaptive-max-horizon");
            } else if (arg == "--adaptive-levels") {
                config.adaptive_levels = static_cast<uint32_t>(parse_u64(require_value("--adaptive-levels"), "--adaptive-levels"));
            } else if (arg == "--adaptive-explore-period") {
                config.adaptive_explore_period = static_cast<uint32_t>(parse_u64(require_value("--adaptive-explore-period"), "--adaptive-explore-period"));
            } else {
                throw std::invalid_argument(std::string("unknown option: ") + std::string(arg));
            }
        }

        if (validate) {
            const aps::ValidationResult result = aps::validate_against_reference(config);
            std::cout << (result.ok ? "PASS: " : "FAIL: ") << result.message
                      << " (events compared: " << result.compared_events << ")\n";
            return result.ok ? 0 : 2;
        }

        const aps::ParticleState initial = aps::make_initial_state(config);
        const aps::RunStats stats = aps::run_simulation(config, initial);
        if (csv) {
            std::cout << aps::csv_header() << '\n' << aps::csv_row(stats) << '\n';
        } else {
            std::cout
                << "scheduler: " << stats.scheduler << '\n'
                << "workload: " << stats.workload << '\n'
                << "particles: " << stats.particle_count << '\n'
                << "physical events: " << stats.physical_events << '\n'
                << "particle collisions: " << stats.particle_collisions << '\n'
                << "wall collisions: " << stats.wall_collisions << '\n'
                << "runtime ns: " << stats.runtime_ns << '\n'
                << "ns / physical event: " << stats.ns_per_physical_event << '\n'
                << "ns / particle collision: " << stats.ns_per_particle_collision << '\n'
                << "pair tests / collision: " << stats.pair_tests_per_collision << '\n'
                << "stale event ratio: " << stats.stale_ratio << '\n'
                << "mean horizon: " << stats.mean_horizon << '\n'
                << "relative energy error: " << stats.relative_energy_error << '\n'
                << "checksum: " << stats.checksum << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
