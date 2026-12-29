# RTB's controller for the Franka Research 3 (control.cpp), against Franka's message definitions (libfranka-common) and
# Pinocchio, the rigid-body library libfranka itself is built on.
cmake_minimum_required(VERSION 3.22)
project(fr3 CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(pinocchio REQUIRED)
add_executable(fr3_control control.cpp)
target_include_directories(fr3_control PRIVATE ${FRANKA_COMMON}/include)
target_compile_options(fr3_control PRIVATE -Wall -Wextra)
target_link_libraries(fr3_control PRIVATE pinocchio::pinocchio_default pinocchio::pinocchio_parsers)
install(TARGETS fr3_control DESTINATION bin)
