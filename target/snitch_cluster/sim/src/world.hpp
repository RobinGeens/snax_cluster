// Copyright 2026 KU Leuven. memsim — SimWorld: data movement, timing and checks.
// Model: target/snitch_cluster/sim/docs/memsim.md.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cyc_engine.hpp"  // AccelEngine
#include "machine.hpp"
#include "snax_csr.hpp"

// Streamer ports: readers R0..R13, then writers W0..W3.
static constexpr int N_READERS = 14;
static constexpr int N_WRITERS = 4;
static constexpr int N_PORTS   = N_READERS + N_WRITERS;

struct PortLayout {
    uint32_t base_csr;  // CSR of BASE_PTR_*_LOW
    int n_s;            // spatial strides
};

class SimWorld : public World {
   public:
    SimWorld();

    // ---- DMA ----
    uint32_t dma_submit(const DmaDesc& d, uint64_t at) override;
    uint32_t dma_busy(uint64_t at) override { return at < dma_busy_until_ ? 1 : 0; }
    uint32_t dma_completed_id(uint64_t at) override { return dma_txid_; }
    // Bytes the DMA moves to and from L3 (MEMSIM_L3_BYTES). rd_zero: part of rd that reads zeros which no DMA wrote.
    struct L3Bytes {
        uint64_t rd = 0, rd_zero = 0, wr = 0, l3_to_l3 = 0;
    };
    const L3Bytes& l3_bytes() const { return l3_bytes_; }
    // TCDM traffic in bytes (MEMSIM_TCDM_BYTES): port[osCore << 2 | suCore << 1 | isCore][port], the TCDM side of the
    // DMA, and the ports that the AGU does not start (zero outer bound).
    struct TcdmBytes {
        uint64_t port[8][N_PORTS] = {{0}};
        uint64_t dma_rd = 0, dma_wr = 0, idle_cfg = 0;
    };
    const TcdmBytes& tcdm_bytes() const { return tcdm_bytes_; }

    // ---- SNAX CSR window ----
    void snax_write(uint32_t csr, uint32_t val, uint64_t at) override;
    uint32_t snax_read(uint32_t csr, uint64_t at, bool& is_poll) override;
    bool snax_write_serializes(uint32_t csr, uint64_t at) const override;

    // ---- time / events ----
    void advance_to(uint64_t cycle) override;  // step the engine up to `cycle`
    uint64_t next_event_cycle() const override;

    // ---- checks ----
    void set_verify(bool v) { verify_ = v; }
    bool layout_ok() const { return layout_pass_; }
    // Addresses of the reference tensors in .data; 0 = absent.
    void set_goldens(uint32_t z, uint32_t y, uint32_t isc) {
        golden_z_   = z;
        golden_y_   = y;
        golden_isc_ = isc;
    }
    // Shape parameters for the FP32 datapath of the SUC.
    void set_ssm(uint32_t dState, uint32_t xProjDim, uint32_t bc_pad, uint32_t dtRankU) {
        dState_       = dState;
        xProjDim_     = xProjDim;
        bc_pad_       = bc_pad;
        dtRankUnroll_ = dtRankU;
    }
    // Reference of the Phase 1 outputs dt_BC and x.
    void set_p1out(uint32_t dtbc, uint32_t sucx) {
        golden_dtbc_ = dtbc;
        golden_sucx_ = sucx;
    }
    // Start counts of R10 and R11 of the app.
    void set_s2s(uint32_t r10_cnt, uint32_t r11_cnt) {
        r10_start_cnt_ = r10_cnt;
        r11_start_cnt_ = r11_cnt;
    }

    // ---- timeline (--timeline) ----
    // One segment per active window of an engine; `ideal` is its conflict-free cycle count. For TR_TCDM it is the
    // number of word accesses.
    enum TraceEngine { TR_OSCORE = 0, TR_ISCORE, TR_SUC, TR_SWITCHCORE, TR_DMA, TR_TCDM, TR_N };
    struct TraceSeg {
        int engine;
        uint64_t start, end, ideal;
    };
    void set_trace(bool v) { trace_on_ = v; }
    const std::vector<TraceSeg>& trace() const { return trace_; }

    // FIFO occupancy: (absolute cycle, row), see FifoRow. Capped at FIFO_ROW_CAP rows.
    const std::vector<std::pair<uint64_t, std::array<int16_t, 18>>>& fifo_trace() const { return fifo_trace_; }
    bool fifo_capped() const { return fifo_capped_; }

    // Smallest safe start counts found by the sweep; -1 if it did not run.
    long s2s_opt_r10() const { return s2s_opt_r10_; }
    long s2s_opt_r11() const { return s2s_opt_r11_; }
    long s2s_total_r10() const { return s2s_total_r10_; }
    long s2s_total_r11() const { return s2s_total_r11_; }
    // Sweep curves: (start count, stale reads).
    const std::vector<std::pair<long, long>>& s2s_sweep_r10() const { return s2s_sweep_r10_; }
    const std::vector<std::pair<long, long>>& s2s_sweep_r11() const { return s2s_sweep_r11_; }

   private:
    void rec(int eng, uint64_t s, uint64_t e, uint64_t ideal) {
        if (trace_on_ && e > s) trace_.push_back({eng, s, e, ideal});
    }
    // Append the FIFO rows of a launch that started at `start`.
    void append_fifo(const std::vector<FifoRow>& rows, uint64_t start) {
        if (!trace_on_) return;
        for (size_t k = 0; k < rows.size(); k++) {
            if (fifo_trace_.size() >= FIFO_ROW_CAP) { fifo_capped_ = true; return; }
            fifo_trace_.push_back({start + k + 1, rows[k]});
        }
    }
    bool trace_on_ = false;
    std::vector<TraceSeg> trace_;
    static const size_t FIFO_ROW_CAP = 4000000;
    std::vector<std::pair<uint64_t, std::array<int16_t, 18>>> fifo_trace_;
    bool fifo_capped_ = false;

    PortLayout layout_[N_PORTS];
    int csr_to_port_[256];     // CSR - SNAX_STREAMER_CFG_LO -> port, or -1
    uint32_t raw_[256] = {0};  // copy of the streamer config CSRs
    Agu ports_[N_PORTS];

    SimbacoreCfg cfg_;
    uint32_t dma_txid_ = 0;
    L3Bytes l3_bytes_;
    TcdmBytes tcdm_bytes_;
    std::unordered_set<uint32_t> l3_written_;  // 64 B lines of L3 a DMA has written

    // ---- state of the current launch ----
    uint64_t accel_start_   = 0;  // cycle of SIMBACORE_START
    uint64_t accel_end_     = 0;  // cycle in which busy falls
    uint64_t t_oscore_done_ = 0;  // end of the osCore
    uint64_t t_suc_start_   = 0;  // start of the SUC
    uint64_t t_suc_done_    = 0;  // end of the SUC
    uint32_t g_r10_total_ = 0, g_r11_total_ = 0, g_iscore_total_ = 0;
    // Start counts of the app; 0 = the stages run one after the other.
    uint32_t r10_start_cnt_ = 0, r11_start_cnt_ = 0;
    uint64_t osc_dur_ = 0, suc_dur_ = 0, isc_dur_ = 0;
    uint32_t perf_ = 0;  // busy cycles of the last launch
    bool phase2_   = false;

    // ---- engine ----
    AccelEngine engine_;
    bool engine_active_ = false;  // advance_to steps the engine
    bool engine_used_   = false;  // gauges and performance counter come from the engine

    // ---- DMA timing state ----
    uint64_t dma_busy_until_ = 0;
    uint32_t dma_busy_addr_ = 0;  // TCDM address of the DMA in flight

    // ---- DMA latency constants ----
    uint32_t dma_first_beat_l3_ = 19;    // L3 <-> TCDM
    uint32_t dma_first_beat_tcdm_ = 10;  // TCDM <-> TCDM
    // ---- result of the safe-to-start sweep ----
    long s2s_opt_r10_ = -1, s2s_opt_r11_ = -1;
    long s2s_total_r10_ = 0, s2s_total_r11_ = 0;
    std::vector<std::pair<long, long>> s2s_sweep_r10_, s2s_sweep_r11_;  // (start count, stale reads)

    // ---- state of the checks ----
    bool verify_       = false;                                           // checks enabled
    bool verify_ran_   = false;                                           // verify_datapath() has run
    bool layout_pass_  = true;                                            // no check failed
    uint32_t prev_w0_base_ = 0;                                           // W0 base of the previous launch
    uint32_t golden_z_ = 0, golden_y_ = 0, golden_isc_ = 0;               // reference tensors
    uint32_t dState_ = 0, xProjDim_ = 0, bc_pad_ = 0, dtRankUnroll_ = 0;  // SSM shape
    uint32_t golden_dtbc_ = 0, golden_sucx_ = 0;                          // reference of dt_BC and x

    void decode_ports();               // raw_ -> ports_
    void run_invocation(uint64_t at);  // one accelerator launch
    void enqueue_dma_in_flight();
    uint32_t gauge_at(uint64_t now, uint64_t t0, uint64_t t1,
                      uint32_t total) const;  // gauge that rises linearly from t0 to t1
    void verify_layout();                     // AGU audit
    void verify_datapath();                   // osCore GEMM, BC delivery, FP32 datapath, safe-to-start sweep

   public:
    uint32_t n_layout_errs() const { return n_layout_errs_; }
    int layout_invocations() const { return layout_invs_; }

   private:
    uint32_t n_layout_errs_  = 0;   // errors found by the AGU audit
    int layout_invs_         = 0;   // launches audited
    int layout_print_budget_ = 16;  // error messages left to print
};
