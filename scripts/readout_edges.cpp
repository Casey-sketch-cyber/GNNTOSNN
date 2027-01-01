// 04o 同拍归约。一次只接收一张图。无需训练数据文件、随机数引擎或设备接口。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
constexpr int layers = 4, sets = 3, bins = 36, features = 11;
using Byte = std::uint8_t;
using Key = std::uint64_t;
using Index = std::int64_t;
using Octet = std::array<int, 8>;

struct Group {
    int size = 0;
    int first = -1;
    int last_source = -1;
    Octet hits{};
};

struct Node {
    int n;
    Byte bits;
    double current, last;
    int group[sets], next[sets];
    Byte swapped[sets];
};

// 同组不同端点的点积须逐时刻扣掉把同一个节点抽两次的贡献。
inline double expected(const Group &a, const Group &b) {
    int pairs = 0;
    const int correction = (&a == &b);
    for (int t=0; t<8; ++t)
        pairs += a.hits[t] * (b.hits[t]-correction);
    return static_cast<double>(pairs) / (a.size * (b.size-correction));
}

inline int count(Byte x) {
    return __builtin_popcount(static_cast<unsigned>(x));
}

int calculate(int n, int m, int d, const Index *src, const Index *dst, const Byte *codes,
              const double *current, const Key *ranks, double *out, Index *totals) {
    if (n<1 || n>8192 || m<1 || d<1 || d>146) return 1;
    std::vector<Node> node(n);
    std::vector<int> order(n), degree(n, 0);
    std::vector<Key> priority(n);
    std::iota(order.begin(), order.end(), 0);
    for (int e=0; e<m; ++e) {
        if (src[e]<0 || src[e]>=n || dst[e]<0 || dst[e]>=n) return 2;
        ++degree[dst[e]];
    }
    for (int l=0; l<layers; ++l) {
        Index *stats = totals + l*5;
        stats[0] = static_cast<Index>(m)*d;
        std::fill(stats+1, stats+5, 0);
        for (int c=0; c<d; ++c) {
            Group groups[sets][bins]{};
            double cache[sets][bins][bins];
            // 只标记本轮已写过的条目，不读取未初始化的缓存。
            std::uint64_t used[sets][bins]{};
            for (int i=n-1; i>=0; --i) {
                const int offset = (l*n+i)*d+c;
                auto &a = node[i];
                priority[i] = ranks[offset];
                a.bits = codes[offset];
                a.n = count(a.bits);
                a.current = current[offset];
                if (!std::isfinite(a.current)) return 3;
                a.last = 8*a.current-4*a.n;
                a.group[0] = a.n;
                a.group[1] = 3*a.n+(degree[i]>=8)+(degree[i]>=9);
                a.group[2] = 4*a.n+(a.last>=0)+(a.last>=2)+(a.last>=4);
                for (int k=0; k<sets; ++k) {
                    auto &g = groups[k][a.group[k]];
                    ++g.size;
                    for (int t=0; t<8; ++t) g.hits[t] += (a.bits>>t)&1;
                    a.next[k] = g.first;
                    g.first = i;
                }
            }
            // 全局排一次，再分别取各组子序列，等价于组内排序。目标按节点号递增。
            std::sort(order.begin(), order.end(), [&](int i, int j) {
                return priority[i]<priority[j] || (priority[i]==priority[j] && i<j);
            });
            for (const int i : order) {
                for (int k=0; k<sets; ++k) {
                    auto &g = groups[k][node[i].group[k]];
                    if (g.last_source>=0 && priority[i]==priority[g.last_source]) return 4;
                    g.last_source = i;
                    auto &target = node[g.first];
                    target.swapped[k] = node[i].bits;
                    g.first = target.next[k];
                }
            }
            double sums[features]{};
            for (int e=0; e<m; ++e) {
                const auto &u = node[src[e]], &v = node[dst[e]];
                const bool active = src[e]!=dst[e] && u.n>0 && u.n<8 && v.n>0 && v.n<8;
                stats[1] += active;
                const int observed = count(u.bits & v.bits);
                sums[0] += u.n*v.n/64.;
                sums[1] += std::min(u.n, v.n)/8.;
                sums[2] += u.current*v.current;
                sums[3] += std::abs(u.current-v.current);
                sums[4] += u.last*v.last;
                sums[6] += v.n/8.;
                // 自环或任一端全静默/饱和时，同拍数在三种置换下均为常数。
                if (!active) {
                    sums[5] += observed/8.;
                    continue;
                }
                for (int k=0; k<sets; ++k) {
                    const int a = u.group[k], b = v.group[k];
                    if (!(used[k][a] & (1ULL<<b))) {
                        const double value = expected(groups[k][a], groups[k][b]);
                        cache[k][a][b] = cache[k][b][a] = value;
                        used[k][a] |= 1ULL<<b;
                        used[k][b] |= 1ULL<<a;
                    }
                    const double mu = cache[k][a][b];
                    const int swapped = count(u.swapped[k] & v.swapped[k]);
                    stats[2+k] += (swapped!=observed);
                    sums[7+k] += (observed-mu)/8.;
                    if (!k) {
                        sums[5] += mu/8.;
                        sums[10] += (swapped-mu)/8.;
                    }
                }
            }
            for (int j=0; j<features; ++j)
                out[(l*features+j)*d+c] = sums[j]/m;
        }
    }
    return 0;
}
}  // namespace

extern "C" int reduce_graph(int n, int m, int d, const Index *src, const Index *dst,
                            const Byte *codes, const double *current, const Key *ranks,
                            double *out, Index *totals) noexcept {
    try { return calculate(n, m, d, src, dst, codes, current, ranks, out, totals); }
    catch (...) { return 5; }
}
