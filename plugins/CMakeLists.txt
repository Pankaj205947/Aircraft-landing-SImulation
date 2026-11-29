cmake_minimum_required(VERSION 3.10)
project(aircraft_landing_plugin)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(gazebo REQUIRED)
include_directories(${GAZEBO_INCLUDE_DIRS})
link_directories(${GAZEBO_LIBRARY_DIRS})
list(APPEND CMAKE_CXX_FLAGS "${GAZEBO_CXX_FLAGS}")

add_library(aircraft_landing_plugin SHARED aircraft_landing_plugin.cc)
target_link_libraries(aircraft_landing_plugin ${GAZEBO_LIBRARIES})
