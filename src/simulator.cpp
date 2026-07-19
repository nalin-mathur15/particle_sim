#include "simulator.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <charconv>
#include <deque>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace aps {
namespace {

using Clock = std::chrono::steady_clock;

constexpr double kTimeEpsilon = 1.0e-12;
constexpr double kGeometryEpsilon = 1.0e-10;
constexpr double kPi = 3.141592653589793238462643383279502884;

[[nodiscard]] uint64_t elapsed_ns(const Clock::time_point start, const Clock::time_point end) noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
}

class XorShift64Star {
public:
    explicit XorShift64Star(uint64_t seed) : state_(seed == 0 ? 0x9e3779b97f4a7c15ULL : seed) {}

    [[nodiscard]] uint64_t next_u64() noexcept {
        uint64_t x = state_;
        x ^= x >> 12U;
        x ^= x << 25U;
        x ^= x >> 27U;
        state_ = x;
        return x * 0x2545F4914F6CDD1DULL;
    }

    [[nodiscard]] double uniform01() noexcept {
        constexpr double inv = 1.0 / static_cast<double>(uint64_t{1} << 53U);
        return static_cast<double>(next_u64() >> 11U) * inv;
    }

    [[nodiscard]] double normal() noexcept {
        const double u1 = std::max(uniform01(), 1.0e-15);
        const double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }

private:
    uint64_t state_;
};

template<std::size_t Arity>
class DaryMinHeap {
    static_assert(Arity >= 2);

public:
    void clear() noexcept { data_.clear(); }
    void reserve(std::size_t capacity) { data_.reserve(capacity); }
    [[nodiscard]] bool empty() const noexcept { return data_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return data_.size(); }
    [[nodiscard]] std::size_t capacity() const noexcept { return data_.capacity(); }

    void push(const Event& event) {
        data_.push_back(event);
        sift_up(data_.size() - 1U);
    }

    [[nodiscard]] const Event& minimum() const {
        if (data_.empty()) {
            throw std::runtime_error("minimum() called on empty heap");
        }
        return data_.front();
    }

    Event pop_min() {
        if (data_.empty()) {
            throw std::runtime_error("pop_min() called on empty heap");
        }
        Event result = data_.front();
        if (data_.size() == 1U) {
            data_.pop_back();
            return result;
        }
        data_.front() = data_.back();
        data_.pop_back();
        sift_down(0U);
        return result;
    }

private:
    std::vector<Event> data_;

    static constexpr std::size_t parent(std::size_t index) noexcept {
        return (index - 1U) / Arity;
    }

    static constexpr std::size_t first_child(std::size_t index) noexcept {
        return index * Arity + 1U;
    }

    void sift_up(std::size_t index) noexcept {
        while (index > 0U) {
            const std::size_t p = parent(index);
            if (!event_less(data_[index], data_[p])) {
                break;
            }
            std::swap(data_[index], data_[p]);
            index = p;
        }
    }

    void sift_down(std::size_t index) noexcept {
        while (true) {
            const std::size_t first = first_child(index);
            if (first >= data_.size()) {
                return;
            }
            std::size_t best = first;
            const std::size_t last = std::min(first + Arity, data_.size());
            for (std::size_t child = first + 1U; child < last; ++child) {
                if (event_less(data_[child], data_[best])) {
                    best = child;
                }
            }
            if (!event_less(data_[best], data_[index])) {
                return;
            }
            std::swap(data_[index], data_[best]);
            index = best;
        }
    }
};

struct CompactGrid {
    uint32_t nx{1};
    uint32_t ny{1};
    double cell_width_x{1.0};
    double cell_width_y{1.0};
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> particles;
    std::vector<uint32_t> counts;
    std::vector<uint32_t> cursor;

    [[nodiscard]] uint32_t cell_x(double x) const noexcept {
        const auto value = static_cast<uint32_t>(std::max(0.0, std::floor(x / cell_width_x)));
        return std::min(value, nx - 1U);
    }

    [[nodiscard]] uint32_t cell_y(double y) const noexcept {
        const auto value = static_cast<uint32_t>(std::max(0.0, std::floor(y / cell_width_y)));
        return std::min(value, ny - 1U);
    }

    [[nodiscard]] uint32_t cell_id(uint32_t cx, uint32_t cy) const noexcept {
        return cy * nx + cx;
    }

    void build(const ParticleState& state, double requested_cell_width) {
        const double safe_width = std::max(requested_cell_width, 2.0 * state.radius);
        nx = std::max(1U, static_cast<uint32_t>(std::floor(state.box_width / safe_width)));
        ny = std::max(1U, static_cast<uint32_t>(std::floor(state.box_height / safe_width)));
        cell_width_x = state.box_width / static_cast<double>(nx);
        cell_width_y = state.box_height / static_cast<double>(ny);

        const std::size_t cell_count = static_cast<std::size_t>(nx) * ny;
        counts.assign(cell_count, 0U);
        offsets.assign(cell_count + 1U, 0U);
        cursor.assign(cell_count, 0U);
        particles.resize(state.size());

        for (uint32_t i = 0; i < state.size(); ++i) {
            const uint32_t cell = cell_id(cell_x(state.x[i]), cell_y(state.y[i]));
            ++counts[cell];
        }
        for (std::size_t c = 0; c < cell_count; ++c) {
            offsets[c + 1U] = offsets[c] + counts[c];
        }
        cursor = offsets;
        cursor.pop_back();
        for (uint32_t i = 0; i < state.size(); ++i) {
            const uint32_t cell = cell_id(cell_x(state.x[i]), cell_y(state.y[i]));
            particles[cursor[cell]++] = i;
        }
    }
};

struct CandidateGraph {
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> neighbors;
    std::vector<std::pair<uint32_t, uint32_t>> pairs;

    void clear() {
        offsets.clear();
        neighbors.clear();
        pairs.clear();
    }
};

[[nodiscard]] Event make_wall_event(
    const ParticleState& state,
    uint32_t i,
    double now,
    double max_time) noexcept {

    const auto [px, py] = state.position_at(i, now);
    Event best;
    best.first = i;
    best.first_generation = state.generation[i];

    if (state.vx[i] > 0.0) {
        const double dt = (state.box_width - state.radius - px) / state.vx[i];
        if (dt > kTimeEpsilon && now + dt <= max_time + kTimeEpsilon) {
            best.time = now + dt;
            best.kind = EventKind::WallX;
        }
    } else if (state.vx[i] < 0.0) {
        const double dt = (state.radius - px) / state.vx[i];
        if (dt > kTimeEpsilon && now + dt <= max_time + kTimeEpsilon) {
            best.time = now + dt;
            best.kind = EventKind::WallX;
        }
    }

    if (state.vy[i] > 0.0) {
        const double dt = (state.box_height - state.radius - py) / state.vy[i];
        if (dt > kTimeEpsilon && now + dt <= max_time + kTimeEpsilon) {
            Event y_event;
            y_event.time = now + dt;
            y_event.first = i;
            y_event.first_generation = state.generation[i];
            y_event.kind = EventKind::WallY;
            if (event_less(y_event, best)) {
                best = y_event;
            }
        }
    } else if (state.vy[i] < 0.0) {
        const double dt = (state.radius - py) / state.vy[i];
        if (dt > kTimeEpsilon && now + dt <= max_time + kTimeEpsilon) {
            Event y_event;
            y_event.time = now + dt;
            y_event.first = i;
            y_event.first_generation = state.generation[i];
            y_event.kind = EventKind::WallY;
            if (event_less(y_event, best)) {
                best = y_event;
            }
        }
    }
    return best;
}

[[nodiscard]] Event make_pair_event(
    const ParticleState& state,
    uint32_t i,
    uint32_t j,
    double now,
    double max_time) noexcept {

    const auto [ix, iy] = state.position_at(i, now);
    const auto [jx, jy] = state.position_at(j, now);
    const double px = jx - ix;
    const double py = jy - iy;
    const double ux = state.vx[j] - state.vx[i];
    const double uy = state.vy[j] - state.vy[i];
    const double a = ux * ux + uy * uy;
    const double b = px * ux + py * uy;
    const double diameter = 2.0 * state.radius;
    const double c = px * px + py * py - diameter * diameter;

    Event event;
    event.first = std::min(i, j);
    event.second = std::max(i, j);
    event.first_generation = state.generation[event.first];
    event.second_generation = state.generation[event.second];
    event.kind = EventKind::Pair;

    if (a <= 1.0e-30 || b >= 0.0) {
        return event;
    }

    double discriminant = b * b - a * c;
    if (discriminant < 0.0) {
        if (discriminant > -1.0e-13) {
            discriminant = 0.0;
        } else {
            return event;
        }
    }

    const double dt = (-b - std::sqrt(discriminant)) / a;
    if (dt <= kTimeEpsilon) {
        return event;
    }
    const double event_time = now + dt;
    if (event_time <= max_time + kTimeEpsilon) {
        event.time = event_time;
    }
    return event;
}

void resolve_pair_collision(ParticleState& state, uint32_t i, uint32_t j, double time) {
    state.advance(i, time);
    state.advance(j, time);

    double dx = state.x[j] - state.x[i];
    double dy = state.y[j] - state.y[i];
    double distance_sq = dx * dx + dy * dy;
    if (distance_sq <= 1.0e-30) {
        throw std::runtime_error("degenerate particle collision");
    }
    const double distance = std::sqrt(distance_sq);
    const double nx = dx / distance;
    const double ny = dy / distance;

    const double overlap = 2.0 * state.radius - distance;
    if (std::abs(overlap) > 1.0e-7) {
        throw std::runtime_error("collision event failed contact check");
    }
    if (std::abs(overlap) > 0.0) {
        state.x[i] -= 0.5 * overlap * nx;
        state.y[i] -= 0.5 * overlap * ny;
        state.x[j] += 0.5 * overlap * nx;
        state.y[j] += 0.5 * overlap * ny;
    }

    const double relative_normal =
        (state.vx[i] - state.vx[j]) * nx +
        (state.vy[i] - state.vy[j]) * ny;
    if (relative_normal < -1.0e-9) {
        throw std::runtime_error("pair collision is separating");
    }

    state.vx[i] -= relative_normal * nx;
    state.vy[i] -= relative_normal * ny;
    state.vx[j] += relative_normal * nx;
    state.vy[j] += relative_normal * ny;

    ++state.generation[i];
    ++state.generation[j];
}

void resolve_wall_collision(ParticleState& state, const Event& event) {
    const uint32_t i = event.first;
    state.advance(i, event.time);
    if (event.kind == EventKind::WallX) {
        state.x[i] = std::clamp(state.x[i], state.radius, state.box_width - state.radius);
        state.vx[i] = -state.vx[i];
    } else {
        state.y[i] = std::clamp(state.y[i], state.radius, state.box_height - state.radius);
        state.vy[i] = -state.vy[i];
    }
    ++state.generation[i];
}

[[nodiscard]] bool event_is_valid(const ParticleState& state, const Event& event, double now) noexcept {
    if (!std::isfinite(event.time) || event.time + kTimeEpsilon < now) {
        return false;
    }
    if (event.first >= state.size() || event.first_generation != state.generation[event.first]) {
        return false;
    }
    if (event.kind == EventKind::Pair) {
        return event.second < state.size() &&
               event.second_generation == state.generation[event.second];
    }
    return true;
}

[[nodiscard]] Event find_all_pairs_next_event(const ParticleState& state, double now) noexcept {
    Event best;
    for (uint32_t i = 0; i < state.size(); ++i) {
        const Event wall = make_wall_event(state, i, now, kInfinity);
        if (event_less(wall, best)) {
            best = wall;
        }
    }
    for (uint32_t i = 0; i < state.size(); ++i) {
        for (uint32_t j = i + 1U; j < state.size(); ++j) {
            const Event pair = make_pair_event(state, i, j, now, kInfinity);
            if (event_less(pair, best)) {
                best = pair;
            }
        }
    }
    return best;
}

[[nodiscard]] bool same_physical_event(const Event& lhs, const Event& rhs, double tolerance) noexcept {
    if (lhs.kind != rhs.kind || lhs.first != rhs.first || lhs.second != rhs.second) {
        return false;
    }
    return std::abs(lhs.time - rhs.time) <=
           tolerance * std::max({1.0, std::abs(lhs.time), std::abs(rhs.time)});
}

void update_checksum(uint64_t& checksum, const Event& event) noexcept {
    const uint64_t time_bits = std::bit_cast<uint64_t>(event.time);
    checksum ^= time_bits + 0x9e3779b97f4a7c15ULL + (checksum << 6U) + (checksum >> 2U);
    checksum ^= static_cast<uint64_t>(event.first) * 0xbf58476d1ce4e5b9ULL;
    checksum ^= static_cast<uint64_t>(event.second) * 0x94d049bb133111ebULL;
    checksum ^= static_cast<uint64_t>(event.kind) << 56U;
}

void maybe_record_trace(RunStats& stats, const RunConfig& config, const Event& event) {
    if (!config.record_trace || stats.trace.size() >= config.trace_limit) {
        return;
    }
    stats.trace.push_back(TraceEvent{event.time, event.first, event.second, event.kind});
}

void place_lattice_region(
    ParticleState& state,
    uint32_t begin,
    uint32_t count,
    double x0,
    double x1,
    double y0,
    double y1,
    XorShift64Star& rng) {

    if (count == 0U) {
        return;
    }
    const double width = x1 - x0;
    const double height = y1 - y0;
    const uint32_t cols = std::max(1U, static_cast<uint32_t>(
        std::ceil(std::sqrt(static_cast<double>(count) * width / height))));
    const uint32_t rows = static_cast<uint32_t>(
        std::ceil(static_cast<double>(count) / static_cast<double>(cols)));
    const double sx = width / static_cast<double>(cols);
    const double sy = height / static_cast<double>(rows);
    if (std::min(sx, sy) <= 2.05 * state.radius) {
        throw std::runtime_error("requested packing fraction is too high for deterministic placement");
    }
    const double jitter_x = 0.25 * (sx - 2.0 * state.radius);
    const double jitter_y = 0.25 * (sy - 2.0 * state.radius);

    for (uint32_t local = 0; local < count; ++local) {
        const uint32_t row = local / cols;
        const uint32_t col = local % cols;
        const uint32_t i = begin + local;
        state.x[i] = x0 + (static_cast<double>(col) + 0.5) * sx +
                     (rng.uniform01() - 0.5) * 2.0 * jitter_x;
        state.y[i] = y0 + (static_cast<double>(row) + 0.5) * sy +
                     (rng.uniform01() - 0.5) * 2.0 * jitter_y;
    }
}

void initialize_velocities(ParticleState& state, WorkloadKind workload, XorShift64Star& rng) {
    const uint32_t n = static_cast<uint32_t>(state.size());
    const double cx = 0.5 * state.box_width;
    const double cy = 0.5 * state.box_height;

    for (uint32_t i = 0; i < n; ++i) {
        double sx = 1.0;
        double sy = 1.0;
        if (workload == WorkloadKind::TwoTemperature) {
            const double scale = i < n / 2U ? 0.25 : 2.0;
            sx = scale;
            sy = scale;
        }
        state.vx[i] = sx * rng.normal();
        state.vy[i] = sy * rng.normal();

        if (workload == WorkloadKind::Jet) {
            if (i < n / 5U) {
                state.vx[i] = 4.0 + 0.25 * rng.normal();
                state.vy[i] = 0.25 * rng.normal();
            } else {
                state.vx[i] = 0.35 * rng.normal();
                state.vy[i] = 0.35 * rng.normal();
            }
        } else if (workload == WorkloadKind::Expansion) {
            state.vx[i] = 3.0 * (state.x[i] - cx) + 0.2 * rng.normal();
            state.vy[i] = 3.0 * (state.y[i] - cy) + 0.2 * rng.normal();
        }
    }

    double mean_vx = std::accumulate(state.vx.begin(), state.vx.end(), 0.0) /
                     static_cast<double>(n);
    double mean_vy = std::accumulate(state.vy.begin(), state.vy.end(), 0.0) /
                     static_cast<double>(n);
    double mean_speed_sq = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        state.vx[i] -= mean_vx;
        state.vy[i] -= mean_vy;
        mean_speed_sq += state.vx[i] * state.vx[i] + state.vy[i] * state.vy[i];
    }
    mean_speed_sq /= static_cast<double>(n);
    const double scale = mean_speed_sq > 0.0 ? 1.0 / std::sqrt(mean_speed_sq) : 1.0;
    for (uint32_t i = 0; i < n; ++i) {
        state.vx[i] *= scale;
        state.vy[i] *= scale;
    }
}

void build_candidate_graph(
    const ParticleState& state,
    CompactGrid& grid,
    CandidateGraph& graph,
    double search_radius,
    double cell_factor,
    RunStats& stats) {

    const auto grid_start = Clock::now();
    grid.build(state, std::max(2.0 * state.radius, cell_factor * search_radius));
    const auto grid_end = Clock::now();
    stats.grid_build_ns += elapsed_ns(grid_start, grid_end);

    const auto candidate_start = Clock::now();
    graph.pairs.clear();
    const std::size_t estimated = std::max<std::size_t>(state.size() * 16U, 1024U);
    if (graph.pairs.capacity() < estimated) {
        graph.pairs.reserve(estimated);
    }

    const int rx = static_cast<int>(std::ceil(search_radius / grid.cell_width_x));
    const int ry = static_cast<int>(std::ceil(search_radius / grid.cell_width_y));
    const double search_radius_sq = search_radius * search_radius;

    for (uint32_t i = 0; i < state.size(); ++i) {
        const int cx = static_cast<int>(grid.cell_x(state.x[i]));
        const int cy = static_cast<int>(grid.cell_y(state.y[i]));
        const int min_x = std::max(0, cx - rx);
        const int max_x = std::min(static_cast<int>(grid.nx) - 1, cx + rx);
        const int min_y = std::max(0, cy - ry);
        const int max_y = std::min(static_cast<int>(grid.ny) - 1, cy + ry);

        for (int gy = min_y; gy <= max_y; ++gy) {
            for (int gx = min_x; gx <= max_x; ++gx) {
                const uint32_t cell = grid.cell_id(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy));
                for (uint32_t pos = grid.offsets[cell]; pos < grid.offsets[cell + 1U]; ++pos) {
                    const uint32_t j = grid.particles[pos];
                    if (j <= i) {
                        continue;
                    }
                    const double dx = state.x[j] - state.x[i];
                    const double dy = state.y[j] - state.y[i];
                    if (dx * dx + dy * dy <= search_radius_sq + kGeometryEpsilon) {
                        graph.pairs.emplace_back(i, j);
                    }
                }
            }
        }
    }

    graph.offsets.assign(state.size() + 1U, 0U);
    for (const auto& [i, j] : graph.pairs) {
        ++graph.offsets[i + 1U];
        ++graph.offsets[j + 1U];
    }
    for (std::size_t i = 0; i < state.size(); ++i) {
        graph.offsets[i + 1U] += graph.offsets[i];
    }
    graph.neighbors.resize(graph.offsets.back());
    std::vector<uint32_t> cursor = graph.offsets;
    cursor.pop_back();
    for (const auto& [i, j] : graph.pairs) {
        graph.neighbors[cursor[i]++] = j;
        graph.neighbors[cursor[j]++] = i;
    }

    stats.candidate_pairs += graph.pairs.size();
    const auto candidate_end = Clock::now();
    stats.candidate_build_ns += elapsed_ns(candidate_start, candidate_end);
}

struct AdaptiveHorizonController {
    std::vector<double> horizons;
    std::vector<double> ewma_cost;
    std::vector<uint32_t> samples;
    uint32_t current{0};
    uint32_t explore_period{8};
    uint64_t completed_trials{0};
    uint64_t trial_elapsed_ns{0};
    uint64_t trial_collisions{0};
    uint32_t trial_windows{0};
    uint64_t minimum_trial_collisions{128};

    explicit AdaptiveHorizonController(const RunConfig& config) {
        const uint32_t levels = std::max(2U, config.adaptive_levels);
        const double min_h = std::max(1.0e-8, config.adaptive_min_horizon);
        const double max_h = std::max(min_h, config.adaptive_max_horizon);
        horizons.resize(levels);
        const double ratio = std::pow(
            max_h / min_h,
            1.0 / static_cast<double>(levels - 1U));
        horizons[0] = min_h;
        for (uint32_t i = 1; i < levels; ++i) {
            horizons[i] = horizons[i - 1U] * ratio;
        }
        ewma_cost.assign(levels, kInfinity);
        samples.assign(levels, 0U);
        explore_period = std::max(2U, config.adaptive_explore_period);
        current = levels / 2U;
    }

    [[nodiscard]] double value() const noexcept { return horizons[current]; }

    void observe(uint64_t elapsed, uint64_t particle_collisions) {
        trial_elapsed_ns += elapsed;
        trial_collisions += particle_collisions;
        ++trial_windows;

        if (trial_collisions < minimum_trial_collisions && trial_windows < 64U) {
            return;
        }

        const double cost = static_cast<double>(trial_elapsed_ns) /
                            static_cast<double>(std::max<uint64_t>(1U, trial_collisions));
        if (samples[current] == 0U) {
            ewma_cost[current] = cost;
        } else {
            ewma_cost[current] = 0.85 * ewma_cost[current] + 0.15 * cost;
        }
        ++samples[current];
        ++completed_trials;
        trial_elapsed_ns = 0U;
        trial_collisions = 0U;
        trial_windows = 0U;

        for (uint32_t i = 0; i < samples.size(); ++i) {
            if (samples[i] == 0U) {
                current = i;
                return;
            }
        }

        uint32_t best = 0U;
        for (uint32_t i = 1; i < ewma_cost.size(); ++i) {
            if (ewma_cost[i] < ewma_cost[best]) {
                best = i;
            }
        }

        if (completed_trials % explore_period == 0U) {
            const bool explore_left = (completed_trials / explore_period) % 2U == 0U;
            if (explore_left && best > 0U) {
                current = best - 1U;
            } else if (!explore_left && best + 1U < horizons.size()) {
                current = best + 1U;
            } else {
                current = best;
            }
        } else {
            current = best;
        }
    }
};

template<std::size_t Arity>
RunStats run_windowed_impl(const RunConfig& config, ParticleState state, bool adaptive) {
    RunStats stats;
    stats.scheduler = to_string(config.scheduler);
    stats.workload = to_string(config.workload);
    stats.particle_count = static_cast<uint32_t>(state.size());
    stats.target_events = config.target_physical_events;
    stats.heap_arity = config.heap_arity;
    stats.cell_factor = config.cell_factor;
    stats.initial_energy = state.kinetic_energy();
    const auto initial_momentum = state.momentum();
    stats.initial_momentum_x = initial_momentum.first;
    stats.initial_momentum_y = initial_momentum.second;

    DaryMinHeap<Arity> heap;
    CompactGrid grid;
    CandidateGraph graph;
    AdaptiveHorizonController controller(config);

    uint64_t horizon_samples = 0U;
    double horizon_sum = 0.0;

    const auto run_start = Clock::now();
    while (stats.physical_events < config.target_physical_events) {
        const auto window_clock_start = Clock::now();
        const double horizon = adaptive ? controller.value() : config.horizon;
        const double window_start_time = state.now;
        const double window_end = window_start_time + horizon;
        state.advance_all(window_start_time);
        const double speed_guard = std::max(1.0e-12, state.max_speed() * (1.0 + 1.0e-12));
        const double search_radius = 2.0 * state.radius + 2.0 * speed_guard * horizon;

        ++stats.windows;
        ++horizon_samples;
        horizon_sum += horizon;
        stats.final_horizon = horizon;

        build_candidate_graph(state, grid, graph, search_radius, config.cell_factor, stats);
        const std::size_t expected_events =
            std::max<std::size_t>(4096U, graph.pairs.size() * 4U + state.size() * 8U);
        if (heap.capacity() < expected_events) {
            heap.reserve(expected_events);
        }
        heap.clear();

        for (uint32_t i = 0; i < state.size(); ++i) {
            const Event wall = make_wall_event(state, i, state.now, window_end);
            if (std::isfinite(wall.time)) {
                heap.push(wall);
                ++stats.pushed_events;
            }
        }
        for (const auto& [i, j] : graph.pairs) {
            ++stats.exact_pair_tests;
            const Event pair = make_pair_event(state, i, j, state.now, window_end);
            if (std::isfinite(pair.time)) {
                heap.push(pair);
                ++stats.pushed_events;
            }
        }

        const uint64_t window_collision_start = stats.particle_collisions;
        bool force_rebuild = false;

        auto schedule_particle = [&](uint32_t i) {
            const Event wall = make_wall_event(state, i, state.now, window_end);
            if (std::isfinite(wall.time)) {
                heap.push(wall);
                ++stats.pushed_events;
            }
            for (uint32_t pos = graph.offsets[i]; pos < graph.offsets[i + 1U]; ++pos) {
                const uint32_t j = graph.neighbors[pos];
                ++stats.exact_pair_tests;
                const Event pair = make_pair_event(state, i, j, state.now, window_end);
                if (std::isfinite(pair.time)) {
                    heap.push(pair);
                    ++stats.pushed_events;
                }
            }
        };

        while (!heap.empty() && stats.physical_events < config.target_physical_events) {
            Event event = heap.pop_min();
            ++stats.popped_events;
            if (event.time > window_end + kTimeEpsilon) {
                break;
            }
            if (!event_is_valid(state, event, state.now)) {
                ++stats.stale_events;
                continue;
            }

            if (config.shadow_validate) {
                const Event reference = find_all_pairs_next_event(state, state.now);
                if (!same_physical_event(event, reference, 1.0e-9)) {
                    std::ostringstream stream;
                    stream << std::setprecision(17)
                           << "shadow validation mismatch at physical event " << stats.physical_events
                           << ": scheduled(time=" << event.time
                           << ", kind=" << static_cast<int>(event.kind)
                           << ", first=" << event.first
                           << ", second=" << event.second
                           << ") reference(time=" << reference.time
                           << ", kind=" << static_cast<int>(reference.kind)
                           << ", first=" << reference.first
                           << ", second=" << reference.second << ")";
                    throw std::runtime_error(stream.str());
                }
            }

            state.now = event.time;
            maybe_record_trace(stats, config, event);
            update_checksum(stats.checksum, event);

            if (event.kind == EventKind::Pair) {
                resolve_pair_collision(state, event.first, event.second, event.time);
                ++stats.particle_collisions;
                ++stats.physical_events;
                schedule_particle(event.first);
                schedule_particle(event.second);
                const double new_speed_i = std::hypot(state.vx[event.first], state.vy[event.first]);
                const double new_speed_j = std::hypot(state.vx[event.second], state.vy[event.second]);
                if (std::max(new_speed_i, new_speed_j) > speed_guard * (1.0 + 1.0e-10)) {
                    ++stats.speed_guard_rebuilds;
                    force_rebuild = true;
                    break;
                }
            } else {
                resolve_wall_collision(state, event);
                ++stats.wall_collisions;
                ++stats.physical_events;
                schedule_particle(event.first);
            }
        }

        if (!force_rebuild && stats.physical_events < config.target_physical_events) {
            state.advance_all(window_end);
            state.now = window_end;
        } else {
            state.advance_all(state.now);
        }

        const auto window_clock_end = Clock::now();
        if (adaptive) {
            controller.observe(
                elapsed_ns(window_clock_start, window_clock_end),
                stats.particle_collisions - window_collision_start);
        }
    }
    const auto run_end = Clock::now();

    state.advance_all(state.now);
    stats.runtime_ns = elapsed_ns(run_start, run_end);
    stats.final_energy = state.kinetic_energy();
    stats.relative_energy_error =
        std::abs(stats.final_energy - stats.initial_energy) /
        std::max(1.0, std::abs(stats.initial_energy));
    const auto final_momentum = state.momentum();
    stats.final_momentum_x = final_momentum.first;
    stats.final_momentum_y = final_momentum.second;
    stats.mean_horizon = horizon_sum / static_cast<double>(std::max<uint64_t>(1U, horizon_samples));
    stats.ns_per_physical_event = static_cast<double>(stats.runtime_ns) /
                                  static_cast<double>(std::max<uint64_t>(1U, stats.physical_events));
    stats.ns_per_particle_collision = static_cast<double>(stats.runtime_ns) /
                                      static_cast<double>(std::max<uint64_t>(1U, stats.particle_collisions));
    stats.pair_tests_per_collision = static_cast<double>(stats.exact_pair_tests) /
                                     static_cast<double>(std::max<uint64_t>(1U, stats.particle_collisions));
    stats.stale_ratio = static_cast<double>(stats.stale_events) /
                        static_cast<double>(std::max<uint64_t>(1U, stats.popped_events));
    return stats;
}

RunStats run_all_pairs(const RunConfig& config, ParticleState state) {
    RunStats stats;
    stats.scheduler = to_string(config.scheduler);
    stats.workload = to_string(config.workload);
    stats.particle_count = static_cast<uint32_t>(state.size());
    stats.target_events = config.target_physical_events;
    stats.heap_arity = config.heap_arity;
    stats.cell_factor = config.cell_factor;
    stats.initial_energy = state.kinetic_energy();
    const auto initial_momentum = state.momentum();
    stats.initial_momentum_x = initial_momentum.first;
    stats.initial_momentum_y = initial_momentum.second;

    const auto run_start = Clock::now();
    while (stats.physical_events < config.target_physical_events) {
        Event best;
        for (uint32_t i = 0; i < state.size(); ++i) {
            Event wall = make_wall_event(state, i, state.now, kInfinity);
            if (event_less(wall, best)) {
                best = wall;
            }
        }
        for (uint32_t i = 0; i < state.size(); ++i) {
            for (uint32_t j = i + 1U; j < state.size(); ++j) {
                ++stats.exact_pair_tests;
                Event pair = make_pair_event(state, i, j, state.now, kInfinity);
                if (event_less(pair, best)) {
                    best = pair;
                }
            }
        }
        if (!std::isfinite(best.time)) {
            throw std::runtime_error("reference simulator found no future event");
        }

        state.advance_all(best.time);
        state.now = best.time;
        maybe_record_trace(stats, config, best);
        update_checksum(stats.checksum, best);
        if (best.kind == EventKind::Pair) {
            resolve_pair_collision(state, best.first, best.second, best.time);
            ++stats.particle_collisions;
        } else {
            resolve_wall_collision(state, best);
            ++stats.wall_collisions;
        }
        ++stats.physical_events;
    }
    const auto run_end = Clock::now();

    stats.runtime_ns = elapsed_ns(run_start, run_end);
    stats.final_energy = state.kinetic_energy();
    stats.relative_energy_error =
        std::abs(stats.final_energy - stats.initial_energy) /
        std::max(1.0, std::abs(stats.initial_energy));
    const auto final_momentum = state.momentum();
    stats.final_momentum_x = final_momentum.first;
    stats.final_momentum_y = final_momentum.second;
    stats.ns_per_physical_event = static_cast<double>(stats.runtime_ns) /
                                  static_cast<double>(std::max<uint64_t>(1U, stats.physical_events));
    stats.ns_per_particle_collision = static_cast<double>(stats.runtime_ns) /
                                      static_cast<double>(std::max<uint64_t>(1U, stats.particle_collisions));
    stats.pair_tests_per_collision = static_cast<double>(stats.exact_pair_tests) /
                                     static_cast<double>(std::max<uint64_t>(1U, stats.particle_collisions));
    return stats;
}


} // namespace

bool event_less(const Event& lhs, const Event& rhs) noexcept {
    return std::tie(lhs.time, lhs.kind, lhs.first, lhs.second) <
           std::tie(rhs.time, rhs.kind, rhs.first, rhs.second);
}

void ParticleState::resize(std::size_t n) {
    x.resize(n);
    y.resize(n);
    vx.resize(n);
    vy.resize(n);
    last_update.assign(n, 0.0);
    generation.assign(n, 0U);
}

void ParticleState::advance(uint32_t i, double time) noexcept {
    const double dt = time - last_update[i];
    x[i] += vx[i] * dt;
    y[i] += vy[i] * dt;
    last_update[i] = time;
}

void ParticleState::advance_all(double time) noexcept {
    for (uint32_t i = 0; i < size(); ++i) {
        advance(i, time);
    }
    now = time;
}

std::pair<double, double> ParticleState::position_at(uint32_t i, double time) const noexcept {
    const double dt = time - last_update[i];
    return {x[i] + vx[i] * dt, y[i] + vy[i] * dt};
}

double ParticleState::kinetic_energy() const noexcept {
    double sum = 0.0;
    for (uint32_t i = 0; i < size(); ++i) {
        sum += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i]);
    }
    return sum;
}

std::pair<double, double> ParticleState::momentum() const noexcept {
    return {
        std::accumulate(vx.begin(), vx.end(), 0.0),
        std::accumulate(vy.begin(), vy.end(), 0.0),
    };
}

double ParticleState::max_speed() const noexcept {
    double result = 0.0;
    for (uint32_t i = 0; i < size(); ++i) {
        result = std::max(result, std::hypot(vx[i], vy[i]));
    }
    return result;
}

ParticleState make_initial_state(const RunConfig& config) {
    if (config.particle_count < 2U) {
        throw std::invalid_argument("particle count must be at least 2");
    }
    if (!(config.packing_fraction > 0.0 && config.packing_fraction < 0.65)) {
        throw std::invalid_argument("packing fraction must lie in (0, 0.65)");
    }

    ParticleState state;
    state.resize(config.particle_count);
    state.radius = std::sqrt(
        config.packing_fraction * state.box_width * state.box_height /
        (static_cast<double>(config.particle_count) * kPi));

    XorShift64Star rng(config.seed);
    if (config.workload == WorkloadKind::Clustered) {
        const uint32_t dense = static_cast<uint32_t>(0.7 * static_cast<double>(config.particle_count));
        const uint32_t sparse = config.particle_count - dense;
        const double split = 0.45 * state.box_width;
        const double gap = 2.5 * state.radius;
        place_lattice_region(
            state, 0U, dense,
            state.radius, split - gap,
            state.radius, state.box_height - state.radius,
            rng);
        place_lattice_region(
            state, dense, sparse,
            split + gap, state.box_width - state.radius,
            state.radius, state.box_height - state.radius,
            rng);
    } else {
        place_lattice_region(
            state, 0U, config.particle_count,
            state.radius, state.box_width - state.radius,
            state.radius, state.box_height - state.radius,
            rng);
    }

    initialize_velocities(state, config.workload, rng);
    return state;
}

RunStats run_simulation(const RunConfig& config, const ParticleState& initial) {
    if (config.scheduler == SchedulerKind::AllPairs) {
        return run_all_pairs(config, initial);
    }
    const bool adaptive = config.scheduler == SchedulerKind::AdaptiveWindow;
    switch (config.heap_arity) {
        case 2U:
            return run_windowed_impl<2>(config, initial, adaptive);
        case 4U:
            return run_windowed_impl<4>(config, initial, adaptive);
        case 8U:
            return run_windowed_impl<8>(config, initial, adaptive);
        default:
            throw std::invalid_argument("heap arity must be 2, 4, or 8");
    }
}

ValidationResult validate_against_reference(const RunConfig& config) {
    ValidationResult result;
    try {
        RunConfig candidate_config = config;
        candidate_config.scheduler = SchedulerKind::FixedWindow;
        candidate_config.shadow_validate = true;
        candidate_config.record_trace = false;
        const ParticleState initial = make_initial_state(candidate_config);
        const RunStats candidate = run_simulation(candidate_config, initial);
        result.ok = true;
        result.compared_events = static_cast<std::size_t>(candidate.physical_events);
        result.message = "every scheduled event matched an all-pairs scan of the same state";
    } catch (const std::exception& error) {
        result.ok = false;
        result.message = error.what();
    }
    return result;
}

std::string to_string(WorkloadKind kind) {
    switch (kind) {
        case WorkloadKind::Uniform: return "uniform";
        case WorkloadKind::Clustered: return "clustered";
        case WorkloadKind::TwoTemperature: return "two-temperature";
        case WorkloadKind::Jet: return "jet";
        case WorkloadKind::Expansion: return "expansion";
    }
    return "unknown";
}

std::string to_string(SchedulerKind kind) {
    switch (kind) {
        case SchedulerKind::AllPairs: return "allpairs";
        case SchedulerKind::FixedWindow: return "fixed";
        case SchedulerKind::AdaptiveWindow: return "adaptive";
    }
    return "unknown";
}

std::optional<WorkloadKind> parse_workload(std::string_view text) {
    if (text == "uniform") return WorkloadKind::Uniform;
    if (text == "clustered") return WorkloadKind::Clustered;
    if (text == "two-temperature" || text == "two_temp") return WorkloadKind::TwoTemperature;
    if (text == "jet") return WorkloadKind::Jet;
    if (text == "expansion") return WorkloadKind::Expansion;
    return std::nullopt;
}

std::optional<SchedulerKind> parse_scheduler(std::string_view text) {
    if (text == "allpairs") return SchedulerKind::AllPairs;
    if (text == "fixed") return SchedulerKind::FixedWindow;
    if (text == "adaptive") return SchedulerKind::AdaptiveWindow;
    return std::nullopt;
}

std::string csv_header() {
    return "scheduler,workload,n,target_events,physical_events,particle_collisions,wall_collisions,"
           "windows,horizon_mean,horizon_final,heap_arity,cell_factor,runtime_ns,ns_per_event,"
           "ns_per_collision,candidate_pairs,exact_pair_tests,pair_tests_per_collision,pushed_events,"
           "popped_events,stale_events,stale_ratio,speed_guard_rebuilds,grid_build_ns,candidate_build_ns,"
           "relative_energy_error,checksum";
}

std::string csv_row(const RunStats& stats) {
    std::ostringstream stream;
    stream << std::setprecision(17)
           << stats.scheduler << ','
           << stats.workload << ','
           << stats.particle_count << ','
           << stats.target_events << ','
           << stats.physical_events << ','
           << stats.particle_collisions << ','
           << stats.wall_collisions << ','
           << stats.windows << ','
           << stats.mean_horizon << ','
           << stats.final_horizon << ','
           << stats.heap_arity << ','
           << stats.cell_factor << ','
           << stats.runtime_ns << ','
           << stats.ns_per_physical_event << ','
           << stats.ns_per_particle_collision << ','
           << stats.candidate_pairs << ','
           << stats.exact_pair_tests << ','
           << stats.pair_tests_per_collision << ','
           << stats.pushed_events << ','
           << stats.popped_events << ','
           << stats.stale_events << ','
           << stats.stale_ratio << ','
           << stats.speed_guard_rebuilds << ','
           << stats.grid_build_ns << ','
           << stats.candidate_build_ns << ','
           << stats.relative_energy_error << ','
           << stats.checksum;
    return stream.str();
}

} // namespace aps
