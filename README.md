# Adaptive Event-Driven Hard-Particle Simulator

Simulate equal-radius, equal-mass disks in a two-dimensional reflecting box and compare three schedulers:

1. `allpairs`: scans every pair before every physical event. It is intentionally slow and is used as a reference.
2. `fixed`: uses a compact uniform grid, finite prediction windows, a fixed horizon, lazy event invalidation, and a configurable $d$-ary heap.
3. `adaptive`: uses the same engine but selects its horizon online from a geometric candidate set using measured time per event.

The implementation is designed to answer the question of 
> Does the adaptive scheduler reduce median time per committed particle collision relative to the strongest fixed scheduler in the configuration space?

The benchmark script evaluates
\[
X = \frac{C_{\text{fixed}}-C_{\text{adaptive}}}{C_{\text{fixed}}} \times 100,
\]
where each cost is a median across repeated runs and the fixed baseline is the fastest tested fixed configuration.

## Implemented methods

- Structure-of-arrays particle storage.
- Lazy position updates.
- Compact counting-sort uniform grid rebuilt per prediction window.
- Conservative candidate graph for each window.
- Lazy generation-based invalidation of stale pair and wall events.
- Binary, 4-ary, and 8-ary event heaps.
- Fixed prediction horizons.
- Adaptive geometric horizon search with periodic neighbour exploration.
- Deterministic workload generation.
- Uniform, clustered, two-temperature, jet, and expansion workloads.
- Energy-drift checks and deterministic event checksums.
- Per-event shadow validation against an all-pairs scan from the exact same state.
- CSV benchmark output.
- Python benchmark aggregation using only the standard library.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Disable architecture-specific optimisation for portable binaries:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPARTICLE_SIM_NATIVE=OFF
```

Build with AddressSanitizer and UndefinedBehaviorSanitizer:

```bash
cmake -S . -B build-san \
  -DCMAKE_BUILD_TYPE=Debug \
  -DPARTICLE_SIM_NATIVE=OFF \
  -DPARTICLE_SIM_SANITIZERS=ON
cmake --build build-san -j
ctest --test-dir build-san --output-on-failure
```

## Run one simulation

```bash
./build/particle_sim \
  --scheduler fixed \
  --workload uniform \
  --n 1024 \
  --events 100000 \
  --phi 0.08 \
  --horizon 0.002 \
  --cell-factor 1.0 \
  --heap-arity 4
```

Adaptive scheduler:

```bash
./build/particle_sim \
  --scheduler adaptive \
  --workload jet \
  --n 4096 \
  --events 100000 \
  --phi 0.08 \
  --heap-arity 4 \
  --cell-factor 1.0 \
  --adaptive-min-horizon 0.00025 \
  --adaptive-max-horizon 0.008 \
  --adaptive-levels 8
```

CSV output:

```bash
./build/particle_sim --scheduler fixed --n 1024 --events 20000 --csv
```

## Validate scheduling

```bash
./build/particle_sim \
  --validate \
  --n 32 \
  --events 1000 \
  --phi 0.05 \
  --horizon 0.001 \
  --workload uniform
```

Validation does not compare two independently evolved chaotic trajectories. Before every committed event, it scans all walls and all particle pairs from the exact same current state and checks that the windowed scheduler selected the same next event. This is expensive but avoids false failures caused by exponentially amplified floating-point differences.

## Benchmark and compute X

Quick benchmark:

```bash
./scripts/quick_benchmark.sh
```

Direct invocation:

```bash
python3 scripts/benchmark.py \
  --binary build/particle_sim \
  --output-dir benchmark_results \
  --n 256,1024,4096 \
  --workloads uniform,clustered,two-temperature,jet \
  --horizons 0.00025,0.0005,0.001,0.002,0.004,0.008 \
  --heap-arities 2,4,8 \
  --cell-factors 0.75,1.0,1.5 \
  --events 100000 \
  --repeats 7 \
  --validate
```

The script writes:

- `raw_runs.csv`: every measured run.
- `configuration_medians.csv`: median metrics for each fixed or adaptive configuration.
- `summary.csv`: the strongest fixed configuration, strongest adaptive configuration, and the resulting value of `X` for every workload and particle count.

A positive `X` means the adaptive scheduler won. A negative `X` means the strongest fixed scheduler was faster.

## Algorithm outline

At the beginning of a prediction window of length `H`:

1. Materialise all particle positions.
2. Measure the current maximum speed.
3. Set a conservative search radius
   ```text
   2 * particle_radius + 2 * max_speed * H
   ```
4. Build a compact uniform grid with counting sort.
5. Construct a symmetric compressed candidate graph.
6. Predict pair and wall events inside the window.
7. Process events using a d-ary heap.
8. Invalidate obsolete events with per-particle generation counters.
9. When a collision changes a particle velocity, reschedule that particle against its candidate neighbours.
10. If a collision produces a speed above the current speed guard, rebuild immediately from the current time.

The adaptive scheduler records the measured cost of each horizon and periodically explores neighbouring horizon values.

## Current limitations

This is a first version.

- It is single-threaded.
- It simulates equal-radius, equal-mass disks only.
- It uses d-ary heaps.
- The adaptive policy uses global horizon selection rather than regional horizons.
- Grid and candidate-graph storage use `std::vector` and may allocate when a larger capacity is first encountered. Repeated steady-state windows reuse capacity.
- The candidate graph can become large when the horizon is too long or the particle system is dense.
- The simulator does not resolve exact simultaneous multi-particle contacts.