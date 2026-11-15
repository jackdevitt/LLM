cmake_minimum_required(VERSION 3.10)
project(Tokenizer)

add_executable(tokenizer Tokenizer.cpp)

find_package(arrow CONFIG REQUIRED)
target_link_libraries(tokenizer PRIVATE "$<IF:$<BOOL:${ARROW_BUILD_STATIC}>,Arrow::arrow_static,Arrow::arrow_shared>")

find_package(parquet CONFIG REQUIRED)
target_link_libraries(tokenizer PRIVATE "$<IF:$<BOOL:${ARROW_BUILD_STATIC}>,Parquet::parquet_static,Parquet::parquet_shared>")