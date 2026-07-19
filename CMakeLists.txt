cmake_minimum_required(VERSION 3.20)
project(adaptive_particle_sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PARTICLE_SIM_NATIVE "Enable -march=native" ON)
option(PARTICLE_SIM_SANITIZERS "Enable ASan/UBSan" OFF)

add_executable(particle_sim
    src/main.cpp
    src/simulator.cpp
)

target_include_directories(particle_sim PRIVATE src)

target_compile_options(particle_sim PRIVATE
    -Wall -Wextra -Wpedantic -Wconversion -Wshadow
    $<$<CONFIG:Release>:-O3;-DNDEBUG>
)

if(PARTICLE_SIM_NATIVE)
    target_compile_options(particle_sim PRIVATE $<$<CONFIG:Release>:-march=native>)
endif()

if(PARTICLE_SIM_SANITIZERS)
    target_compile_options(particle_sim PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(particle_sim PRIVATE -fsanitize=address,undefined)
endif()

enable_testing()
add_test(
    NAME validate_windowed_against_reference
    COMMAND particle_sim --validate --n 24 --events 250 --phi 0.05 --horizon 0.01 --seed 7 --workload uniform
)
