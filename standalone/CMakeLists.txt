# Compiles standalone/main.cpp. Run through standalone/build.py, which fetches ORT_DIR and STB_DIR and then
# attaches ONNX Runtime and the models to the program.
cmake_minimum_required(VERSION 3.20)
project(latentzip_standalone CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(latentzip main.cpp ../coder/range_coder.cpp)
target_include_directories(latentzip PRIVATE ../coder ${ORT_DIR}/include ${STB_DIR})

# the same floating point results on every machine: no fused multiply-add, no reordering
if(MSVC)
    target_compile_options(latentzip PRIVATE /fp:precise /clang:-ffp-contract=off)  # clang-cl
    set_property(TARGET latentzip PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
else()
    target_compile_options(latentzip PRIVATE -ffp-contract=off)
endif()

find_package(Threads REQUIRED)
target_link_libraries(latentzip PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
