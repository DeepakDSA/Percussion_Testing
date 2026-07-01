cmake_minimum_required(VERSION 3.10)
project(Percussion_Testing_System)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)

include_directories(include)

file(GLOB_RECURSE SOURCES src/*.cpp)

add_executable(percussion_tracker apps/percussion_tracker.cpp ${SOURCES})
target_link_libraries(percussion_tracker ${OpenCV_LIBS})