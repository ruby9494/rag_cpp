cmake_minimum_required(VERSION 3.16)
project(RAGChatCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CURL REQUIRED)

add_executable(rag_chat
    src/main.cpp
    src/http.cpp
    src/embeddings.cpp
    src/retriever.cpp
    src/util.cpp
    src/json.hpp
)

target_include_directories(rag_chat PRIVATE include)
target_link_libraries(rag_chat PRIVATE CURL::libcurl)
