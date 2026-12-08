#include <cute/layout.hpp>
#include <cstdio>

int main() {
    using namespace cute;
    auto shape = make_shape(Int<3>{}, Int<2>{});
    auto layout = make_layout(shape, make_stride(Int<1>{}, Int<4>{}));
    static_assert(size(layout) == 6);
    static_assert(cosize(layout) == 7);
    int expected[2][3] = {{0, 1, 2}, {4, 5, 6}};
    for (int col = 0; col < 2; ++col) {
        for (int row = 0; row < 3; ++row) {
            int offset = layout(make_coord(row, col));
            if (offset != expected[col][row]) return 1;
            std::printf("(%d,%d) -> %d\n", row, col, offset);
        }
    }
}
