// Checks the verdict of the AGU audit on single launches: a layout error fails the run, a correct launch passes.
//   build: g++ -std=c++17 -O2 -Isrc src/cyc.cpp src/cyc_engine.cpp src/world.cpp test/layout_verdict_test.cpp \
//              -o /tmp/layout_verdict
#include <array>
#include <cstdio>
#include <vector>
#include "world.hpp"

using Loops = std::array<int, 4>;
enum { R0 = 0, R1 = 1, R12 = 12, R13 = 13, W0 = 14, W3 = 17 };
static const uint32_t OSCORE = 1u << 21, ISCORE = 1u << 19;  // enable bits of MODE
static const uint32_t TCDM = 0x10000000;

struct Port {
    int id;
    uint32_t base;
    std::vector<int> s_stride;
    Loops bound, stride;
};

// Launch the given ports with seqLen = 16, dInner = 24 and dModel = dFinal = 16, and return the verdict.
static bool passes(uint32_t mode, const std::vector<Port>& ports) {
    Memory mem;
    SimWorld w;
    w.mem = &mem;
    w.set_verify(true);
    for (const Port& p : ports) {
        uint32_t csr = SNAX_STREAMER_CFG_LO;
        for (int q = 0; q < p.id; q++) csr += (q == 7 || q == W3) ? 13 : 12;
        w.snax_write(csr++, p.base, 0);
        w.snax_write(csr++, 0, 0);
        for (int v : p.s_stride) w.snax_write(csr++, v, 0);
        for (int v : p.bound) w.snax_write(csr++, v, 0);
        for (int v : p.stride) w.snax_write(csr++, v, 0);
    }
    w.snax_write(SNAX_MODE, mode, 0);
    w.snax_write(SNAX_SEQ_LEN, 16, 0);
    w.snax_write(SNAX_D_INNER, 24, 0);
    w.snax_write(SNAX_D_MODEL, 16, 0);
    w.snax_write(SNAX_D_FINAL, 16, 0);
    w.snax_write(SNAX_SIMBACORE_START, 1, 0);
    return w.layout_ok();
}

int main() {
    const Port in{R0, TCDM, {8}, {16, 1, 1, 1}, {16, 0, 0, 0}};
    const Port weight{R1, TCDM + 0x1000, {8}, {16, 1, 1, 1}, {32, 0, 0, 0}};
    const Port out{W0, TCDM + 0x2000, {8}, {48, 1, 1, 1}, {8, 0, 0, 0}};
    const Port data{R12, TCDM + 0x3100, {8}, {16, 1, 1, 1}, {32, 0, 0, 0}};
    const Port psum{W3, TCDM + 0x4000, {8, 16}, {16, 1, 1, 1}, {32, 0, 0, 0}};
    struct {
        const char* name;
        bool got, want;
    } cases[] = {
        {"osCore, correct", passes(OSCORE, {in, weight, out}), true},
        {"weight outside TCDM", passes(OSCORE, {in, {R1, TCDM, {8}, {16, 2, 1, 1}, {32, 0x80000, 0, 0}}, out}), false},
        {"output word written twice",
         passes(OSCORE, {in, weight, {W0, TCDM + 0x2000, {8}, {24, 2, 1, 1}, {8, 8, 0, 0}}}), false},
        {"weight runs into the output",
         passes(OSCORE, {in, {R1, TCDM + 0x1f00, {8}, {16, 1, 1, 1}, {32, 0, 0, 0}}, out}), false},
        // 128 B of every 256 B row each
        {"weight and output in other banks",
         passes(OSCORE, {in, {R1, TCDM + 0x1f00, {8}, {4, 4, 1, 1}, {32, 256, 0, 0}},
                         {W0, TCDM + 0x2080, {8}, {16, 3, 1, 1}, {8, 256, 0, 0}}}), true},
        {"partial sums from a zero buffer, then from W3",
         passes(ISCORE, {{R13, TCDM + 0x3000, {8}, {16, 2, 1, 1}, {32, 0x1000, 0, 0}}, psum}), true},
        {"partial sums from one zero block",
         passes(ISCORE, {data, {R13, TCDM + 0x3000, {8}, {16, 1, 1, 1}, {0, 0, 0, 0}}, psum}), true},
        {"partial sums run from the zero block into the data",
         passes(ISCORE, {data, {R13, TCDM + 0x3000, {8}, {16, 1, 1, 1}, {32, 0, 0, 0}}, psum}), false},
        {"partial sums outside TCDM",
         passes(ISCORE, {{R13, TCDM + 0x4000, {8}, {16, 2, 1, 1}, {32, 0x80000, 0, 0}}, psum}), false},
    };
    int fails = 0;
    for (const auto& c : cases) {
        printf("%-52s %-5s %s\n", c.name, c.got ? "pass" : "fail", c.got == c.want ? "ok" : "WRONG");
        fails += c.got != c.want;
    }
    printf(fails ? "\nFAIL: %d wrong verdicts\n" : "\nPASS\n", fails);
    return fails ? 1 : 0;
}
