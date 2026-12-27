// 05b. WL 用完整整数向量判等，散列表只用于索引。换边用不同的每图随机流。
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using Key = std::vector<int32_t>;
struct Hash {
    std::size_t operator()(const Key& v) const noexcept {
        uint64_t h = 1469598103934665603ULL;
        for (auto x : v) h = (h ^ static_cast<uint32_t>(x)) * 1099511628211ULL;
        return static_cast<std::size_t>(h);
    }
};
uint64_t edge(int32_t a, int32_t b) {
    if (a > b) std::swap(a, b);
    return (uint64_t(a) << 32) | uint32_t(b);
}
}  // namespace

extern "C" int refine(int n, int m, const int32_t* u, const int32_t* v,
                      int32_t* colors, int rounds) noexcept {
    try {
        Key ptr(n + 1, 0);
        for (int i = 0; i < m; ++i) {
            ++ptr[u[i]+1]; ++ptr[v[i]+1];
        }
        std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());
        Key links(2*m), next = ptr;
        for (int i = 0; i < m; ++i) {
            links[next[u[i]]++] = v[i]; links[next[v[i]]++] = u[i];
        }
        for (int r = 0; r < rounds; ++r) {
            const int32_t* src = colors + r*n;
            int32_t* dst = colors + (r+1)*n;
            std::unordered_map<Key, int32_t, Hash> dictionary;
            dictionary.reserve(n);
            Key key;
            for (int i = 0; i < n; ++i) {
                key.clear();
                key.push_back(src[i]);
                for (int j = ptr[i]; j < ptr[i+1]; ++j) key.push_back(src[links[j]]);
                std::sort(key.begin()+1, key.end());
                auto entry = dictionary.try_emplace(key, static_cast<int32_t>(dictionary.size()));
                dst[i] = entry.first->second;
            }
        }
        return 0;
    } catch (...) { return 1; }
}

extern "C" int rewire(int graphs, int dataset, const int32_t* offsets,
                      int32_t* u, int32_t* v, int32_t* accepted) noexcept {
    try {
        for (int g = 0; g < graphs; ++g) {
            const int begin = offsets[g], end = offsets[g+1], count = end-begin;
            if (count < 2) continue;
            std::seed_seq seq{5202, dataset, g};
            std::mt19937_64 rng(seq);
            std::uniform_int_distribution<int> first(begin,end-1), second(begin,end-2);
            std::unordered_set<uint64_t> active;
            active.reserve(count*2);
            for (int j=begin; j<end; ++j) active.insert(edge(u[j],v[j]));
            for (int k = 0; k < 10*count; ++k) {
                int p = first(rng), q = second(rng);
                if (q >= p) ++q;
                int a = u[p], b = v[p], c = u[q], d = v[q];
                if (a == c || a == d || b == c || b == d) continue;
                if (rng() & 1) std::swap(c,d);
                auto x = edge(a,c), y = edge(b,d);
                if (active.count(x) || active.count(y)) continue;
                active.erase(edge(a,b)); active.erase(edge(c,d));
                active.insert(x); active.insert(y);
                u[p] = std::min(a,c); v[p] = std::max(a,c);
                u[q] = std::min(b,d); v[q] = std::max(b,d);
                ++accepted[g];
            }
            if (active.size() != static_cast<std::size_t>(count)) return 2;
        }
        return 0;
    } catch (...) { return 1; }
}
