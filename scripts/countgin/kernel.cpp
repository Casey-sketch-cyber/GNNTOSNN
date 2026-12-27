// 训练词表中的每种颜色一段，端点为持有该色的图，值为正整数重数。
// 无论颜色编号/段顺序如何，内积和交集都完全相同。
#include <algorithm>
#include <cstdint>

extern "C" void accumulate05b(int cols, int ntrain, const int32_t* cut,
                              const int32_t* row, const int32_t* val,
                              const int32_t* other, const int32_t* test,
                              const int32_t* freq, int64_t* dot, int64_t* hist) {
    for (int col = 0; col < cols; ++col) {
        for (int i = other[col]; i < other[col+1]; ++i) {
            int64_t start = int64_t(test[i])*ntrain;
            for (int j = cut[col]; j < cut[col+1]; ++j) {
                int64_t k = start + row[j];
                dot[k] += int64_t(freq[i])*val[j];
                hist[k] += std::min(freq[i], val[j]);
            }
        }
    }
}
