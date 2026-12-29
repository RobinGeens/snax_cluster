// Copyright 2026 KU Leuven. memsim — accelerator engine: steps every mode of the SimbaCore on one fabric.
// Model: target/snitch_cluster/sim/docs/memsim.md.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

#include "cyc.hpp"       // Fabric, CycReader, CycWriter, DmaEngine
#include "machine.hpp"   // Agu, SimbacoreCfg

struct EngineResult {
    uint64_t busy = 0;                         // cycles on the performance counter
    uint64_t osc_end = 0, suc_start = 0, suc_end = 0, isc_start = 0, isc_end = 0;
    uint64_t sw_start = 0, sw_end = 0;
    long stale_z = 0, stale_y = 0;             // reads of a word its producer had not written
    std::vector<uint32_t> r10_fire, r11_fire;  // cycle of every gauge increment
    // FIFO occupancy per cycle (rec_fifo): row k is the end of cycle k+1.
    std::vector<std::array<int16_t, 18>> fifo;
};

// configure() from the decoded ports and MODE, then step() every cycle.
class AccelEngine {
   public:
    void configure(const Agu* ports, const SimbacoreCfg& cfg, long r10_start_cnt, long r11_start_cnt,
                   long sw_cyc);
    bool active() const { return running_; }
    bool step();                 // advance one cycle; returns running_
    void dma_enqueue(uint32_t tcdm_addr, uint32_t bytes, bool l3, uint64_t at_rel) {
        dma_.enqueue(tcdm_addr, bytes, l3, at_rel);
    }
    uint32_t g_r10() const { return (uint32_t)g_r10_; }
    uint32_t g_r11() const { return (uint32_t)g_r11_; }
    uint32_t g_iscore() const { return (uint32_t)g_iscore_; }
    void release_r10() { rel_r10_ = true; }    // SNAX_DELAYED_START_R10
    void release_r11() { rel_r11_ = true; }
    uint64_t cyc() const { return cyc_; }
    const EngineResult& result() const { return res_; }
    bool rec_fires = false;      // record r10_fire / r11_fire
    bool rec_fifo  = false;      // record fifo

   private:
    void sample_fifo();                         // append a row to res_.fifo
    int r7bank(long st, int lane) const;       // bank of an R7 lane at temporal step st
    void configure_p1();                        // kind_ 2: osCore and isCore (PHASE1, IS_OSGEMM)
    bool step_p1();
    void configure_os();                        // kind_ 3: osCore only
    bool step_os();
    void configure_is();                        // kind_ 4: isCore only
    bool step_is();
    void configure_simd();                      // kind_ 5: SIMD
    bool step_simd();

    // ---- config / shape ----
    static const int NPORT = 18;  // R0..R13, W0..W3
    Agu p_[NPORT];
    int seqLen_ = 0, dInner_ = 0, dModel_ = 0, dFinal_ = 0;
    bool en_os_ = false, en_suc_ = false, en_isc_ = false;
    int sw_mode_ = 0;
    long r10_cnt_ = 0, r11_cnt_ = 0;
    long M_i_ = 0, osN_ = 0, K_os_ = 0, K_is_ = 0, n_tiles_os_ = 0, n_tiles_is_ = 0, iters_ = 0;
    long wbpt_os_ = 1, wbpt_is_ = 1, Wz_ = 0, Wy_ = 0;
    long sw_cyc_ = 0;
    int  kind_ = 0;          // launch type, see configure()
    bool has_conv_ = false;  // kind_ 2: PHASE1, with the convolution of the switchCore

    // ---- osCore: R0,R1 -> array -> W0 (W1 in kind_ 2 without W0) ----
    CycReader r0_, r1_;
    CycWriter w0_;
    long as_os_ = 0, tiles_os_ = 0;
    long os_owed_ = 0;  // output groups not yet pushed into the writer FIFO
    std::vector<uint8_t> zwr_;
    // ---- kind_ 2: conv (R3,R4), isCore psum (R13), W1, on-chip streams ----
    CycWriter w1_;
    CycReader r3c_, r4c_, r13_;
    bool w1_en_ = false, r13_en_ = false, p1sw_en_ = false;
    bool w0p1_en_ = false, r11p1_en_ = false;  // IS_OSGEMM: osCore writes through W0, isCore reads through R11
    long osc_elem_ = 0, sw_elem_ = 0;   // elements produced by the osCore / switchCore
    // ---- SUC state carry: R13 loads, W3 saves, during the scan ----
    bool suc_state_ld_ = false, suc_state_sv_ = false;
    long r13_pop_ = 0, w3_push_ = 0, r13_tot_ = 0, w3st_tot_ = 0;

    // ---- SUC: R7 (dt_BC, stepped per lane) and R10 (z) -> scan -> W2 (y) ----
    static const int NCH7 = 4, RPR = 4, delaySU = 4;   // R7 lanes, groups per BC refresh, iterations per refresh
    int r7_fifo_d_ = 4;   // address FIFO: requests in flight
    int r7_data_d_ = 8;   // read-ahead of the landed data
    int32_t r7ts_[4] = {0, 0, 0, 0};
    int r7eb_[4] = {1, 1, 1, 1};
    long issued_[NCH7] = {0}, landed_[NCH7] = {0};
    int pend7_[NCH7] = {0};
    long agu7_ = 0, consumed7_ = 0;
    int k7_ = 0;
    bool have_bc_ = false;
    CycReader r10_;
    CycWriter w2_;
    long out_su_ = 0, y_in_word_ = 0;
    std::vector<uint8_t> ywr_;

    // ---- switchCore: dt projection, alongside the SUC ----
    CycReader r2sw_, r3sw_, r5sw_;
    bool sw_en_ = false;
    long sw_dt_ = 0, sw_acc_ = 0, sw_first_ = 0, sw_last_ = 0;
    static const long SWBUF = 8;

    // ---- isCore: R11 (y), R12 (weight) -> array -> W3 ----
    CycReader r11_, r12_;
    CycWriter w3_;
    long as_is_ = 0, tiles_is_ = 0;
    long is_owed_ = 0;  // output groups not yet pushed into W3
    // The array idles while a tile of y is loaded serially (serDesA_ beats), then reuses it for dFinal steps.
    // isc_aload_ = beats left to load, isc_since_a_ = steps since the last load.
    long serDesA_ = 0, isc_aload_ = 0, isc_since_a_ = 0;

    // ---- SIMD: any set of readers and writers, indexed by port ----
    CycReader rd_[14];
    CycWriter wr_[4];
    bool simd_r_en_[14] = {false}, simd_w_en_[4] = {false};
    long simd_r_beats_[14] = {0}, simd_r_pops_[14] = {0};
    bool is_simd_ = false;       // the performance counter does not run

    // ---- control / time ----
    bool running_ = false, suc_started_ = false, isc_started_ = false;
    uint64_t cyc_ = 0, cap_ = 0;
    long g_r10_ = 0, g_r11_ = 0, g_iscore_ = 0;
    bool rel_r10_ = false, rel_r11_ = false;
    DmaEngine dma_;
    Fabric fabric_;
    EngineResult res_;
};
