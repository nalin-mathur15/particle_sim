#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace aps {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr uint32_t kNoParticle = std::numeric_limits<uint32_t>::max();

enum class WorkloadKind : uint8_t {
    Uniform,
    Clustered,
    TwoTemperature,
    Jet,
    Expansion,
};

enum class SchedulerKind : uint8_t {
    AllPairs,
    FixedWindow,
    AdaptiveWindow,
};

enum class EventKind : uint8_t {
    Pair = 0,
    WallX = 1,
    WallY = 2,
};

struct Event {
    double time{kInfinity};
    uint32_t first{kNoParticle};
    uint32_t second{kNoParticle};
    uint32_t first_generation{0};
    uint32_t second_generation{0};
    EventKind kind{EventKind::Pair};
};

[[nodiscard]] bool event_less(const Event& lhs, const Event& rhs) noexcept;

struct TraceEvent {
    double time{};
    uint32_t first{};
    uint32_t second{};
    EventKind kind{};
};

struct ParticleState {
    double box_width{1.0};
    double box_height{1.0};
    double radius{0.005};
    double now{0.0};

    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> vx;
    std::vector<double> vy;
    std::vector<double> last_update;
    std::vector<uint32_t> generation;

    [[nodiscard]] std::size_t size() const noexcept { return x.size(); }
    void resize(std::size_t n);
    void advance(uint32_t i, double time) noexcept;
    void advance_all(double time) noexcept;
    [[nodiscard]] std::pair<double, double> position_at(uint32_t i, double time) const noexcept;
    [[nodiscard]] double kinetic_energy() const noexcept;
    [[nodiscard]] std::pair<double, double> momentum() const noexcept;
    [[nodiscard]] double max_speed() const noexcept;
};

struct RunConfig {
    SchedulerKind scheduler{SchedulerKind::AdaptiveWindow};
    WorkloadKind workload{WorkloadKind::Uniform};
    uint32_t particle_count{1024};
    uint64_t target_physical_events{100000};
    double packing_fraction{0.08};
    double horizon{0.002};
    double cell_factor{1.0};
    uint32_t heap_arity{4};
    uint64_t seed{1};
    bool record_trace{false};
    bool shadow_validate{false};
    uint64_t trace_limit{1000};

    double adaptive_min_horizon{0.000125};
    double adaptive_max_horizon{0.016};
    uint32_t adaptive_levels{8};
    uint32_t adaptive_explore_period{8};
};

struct RunStats {
    std::string scheduler;
    std::string workload;
    uint32_t particle_count{};
    uint64_t target_events{};
    uint64_t physical_events{};
    uint64_t particle_collisions{};
    uint64_t wall_collisions{};
    uint64_t windows{};
    uint64_t candidate_pairs{};
    uint64_t exact_pair_tests{};
    uint64_t pushed_events{};
    uint64_t popped_events{};
    uint64_t stale_events{};
    uint64_t speed_guard_rebuilds{};
    uint64_t grid_build_ns{};
    uint64_t candidate_build_ns{};
    uint64_t runtime_ns{};
    double initial_energy{};
    double final_energy{};
    double relative_energy_error{};
    double initial_momentum_x{};
    double initial_momentum_y{};
    double final_momentum_x{};
    double final_momentum_y{};
    double mean_horizon{};
    double final_horizon{};
    double ns_per_physical_event{};
    double ns_per_particle_collision{};
    double pair_tests_per_collision{};
    double stale_ratio{};
    uint32_t heap_arity{};
    double cell_factor{};
    uint64_t checksum{};
    std::vector<TraceEvent> trace;
};

struct ValidationResult {
    bool ok{false};
    std::string message;
    std::size_t compared_events{};
};

[[nodiscard]] ParticleState make_initial_state(const RunConfig& config);
[[nodiscard]] RunStats run_simulation(const RunConfig& config, const ParticleState& initial);
[[nodiscard]] ValidationResult validate_against_reference(const RunConfig& config);

[[nodiscard]] std::string to_string(WorkloadKind kind);
[[nodiscard]] std::string to_string(SchedulerKind kind);
[[nodiscard]] std::optional<WorkloadKind> parse_workload(std::string_view text);
[[nodiscard]] std::optional<SchedulerKind> parse_scheduler(std::string_view text);

[[nodiscard]] std::string csv_header();
[[nodiscard]] std::string csv_row(const RunStats& stats);

} // namespace aps
