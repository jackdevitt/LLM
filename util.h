#pragma once

#include <cstdint>

size_t generateHash(int a, int b) {
    return (static_cast<size_t>(a) << 32) | static_cast<uint32_t>(b);
}

std::pair<int, int> extractPairFromHash(size_t hash) {
    int a = static_cast<int>(hash >> 32);
    int b = static_cast<int>(hash & 0xFFFFFFFF);
    return {a, b};
}