// Copyright 2026 KU Leuven. memsim — per-cycle TCDM fabric, streamers and DMA.
// Model: target/snitch_cluster/sim/docs/memsim.md.
#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "machine.hpp"  // Agu

// Occupancy of every streamer FIFO in one cycle, indexed by port (R0..R13 = 0..13, W0..W3 = 14..17);
// -1 = port not used by this launch.
using FifoRow = std::array<int16_t, 18>;

// FIFO depth per port (index as in FifoRow), for the address and the data FIFO.
// Copy of fifo_depth in cfg/snax_simbacore_cluster.hjson, keep in sync.
// MEMSIM_STREAMER_DEPTHS="r0,..,r13,w0,..,w3" overrides it.
inline int snax_streamer_depth(int port_idx) {
    static const int* D = [] {
        static int d[18] = {8, 3, 8, 1, 6, 3, 2, 4, 1, 6, 7, 2, 6, 4,  // R0..R13
                            4, 8, 3, 4};                                // W0..W3
        if (const char* e = std::getenv("MEMSIM_STREAMER_DEPTHS")) {
            int v[18], n = 0;
            const char* s = e;
            while (n < 18 && *s) {
                char* end;
                long x = std::strtol(s, &end, 10);
                if (end == s) break;
                v[n++] = (int)x;
                s = (*end == ',') ? end + 1 : end;
            }
            if (n == 18) { for (int i = 0; i < 18; i++) d[i] = v[i] > 0 ? v[i] : 1; }
            else std::fprintf(stderr, "MEMSIM_STREAMER_DEPTHS: expected 18 ints, got %d -- ignored\n", n);
        }
        return d;
    }();
    return (port_idx >= 0 && port_idx < 18) ? D[port_idx] : 4;
}

// ---- 32-bank TCDM fabric with per-bank arbitration ---------------------------
struct Fabric {
    static constexpr int NB = 32;          // banks
    static constexpr int SB = 8;           // banks per superbank (4 superbanks)
    uint32_t dma_owned = 0;                // bitmask of banks a DMA beat owns this cycle
    uint8_t rr[NB] = {0};                  // per-bank round-robin pointer (last winner+1)

    // requests posted this cycle: bank -> list of requester tokens
    int req_bank[64];                      // up to 64 simultaneous lane requests
    int req_tok[64];                       // requester token (encodes port<<4 | lane)
    int req_prio[64];                      // 1 = urgent
    int n_req = 0;

    // --- contention histogram (MEMSIM_BANKHIST) ---
    static bool h_on;
    static long h_req[NB];                  // lane requests per bank
    static long h_conf[NB];                 // requests that lost arbitration, per bank
    static long h_portbank[18][NB];         // requests per port (R0..W3) and bank
    static long h_portgrant[18];            // grants per port
    static long h_pair[18][18];             // h_pair[loser][winner]
    static void hist_reset();
    static void hist_dump(const char* tag);

    void begin_cycle(uint32_t dma_mask) { dma_owned = dma_mask; n_req = 0; }
    void post(int bank, int tok, int prio = 0) {
        if (n_req < 64) {
            req_bank[n_req] = bank & (NB - 1);
            req_tok[n_req]  = tok;
            req_prio[n_req] = prio;
            n_req++;
        }
    }
    // Sets granted[i] for every request that wins its bank: highest priority first, round-robin among
    // ties, as the PriorityRoundRobinArbiter in SparseInterconnect.scala.
    void arbitrate(bool granted[64]) {
        for (int i = 0; i < n_req; i++) granted[i] = false;
        for (int b = 0; b < NB; b++) {
            if (dma_owned & (1u << b)) continue;            // DMA preempts this bank
            int best = -1, best_rank = 1 << 30, best_prio = -1;
            for (int i = 0; i < n_req; i++) {
                if (req_bank[i] != b) continue;
                int rank = (req_tok[i] - rr[b] + 256) & 0xff;  // round-robin distance
                if (req_prio[i] > best_prio || (req_prio[i] == best_prio && rank < best_rank)) {
                    best_prio = req_prio[i];
                    best_rank = rank;
                    best      = i;
                }
            }
            if (best >= 0) { granted[best] = true; rr[b] = (uint8_t)(req_tok[best] + 1);
                if (h_on) { int gp = req_tok[best] >> 4; if (gp >= 0 && gp < 18) h_portgrant[gp]++; } }
            if (h_on) {
                int c = 0, wp = (best >= 0) ? (req_tok[best] >> 4) : -1;
                for (int i = 0; i < n_req; i++) {
                    if (req_bank[i] != b) continue;
                    c++;
                    int p = req_tok[i] >> 4;
                    if (p >= 0 && p < 18) h_portbank[p][b]++;
                    if (i != best && p >= 0 && p < 18 && wp >= 0 && wp < 18) h_pair[p][wp]++;  // loser->winner
                }
                if (c > 0 && !(dma_owned & (1u << b))) { h_req[b] += c; if (c > 1) h_conf[b] += c - 1; }
            }
        }
    }
};

// Cycles per beat of the DMA from and to L3. MEMSIM_DMA_PERIOD overrides it; with 0 the DMA takes no banks.
inline int dma_period_l3() {
    static const int p = [] {
        const char* e = std::getenv("MEMSIM_DMA_PERIOD");
        return e ? std::atoi(e) : 1;
    }();
    return p;
}

// ---- DMA beat engine ---------------------------------------------------------
// Drains the queued transfers one 64 B beat at a time. step() returns the superbank (8 banks) that the
// beat takes from the streamers.
struct DmaEngine {
    struct Xfer { uint32_t tcdm_addr; uint32_t beats; int period; uint64_t at_rel; };
    std::vector<Xfer> q;            // FIFO of transfers, in submit order
    size_t head = 0;               // next undrained transfer
    uint32_t done_cnt = 0;         // completed transfers
    // current transfer
    bool active = false;
    uint32_t addr = 0, beats_left = 0;
    int period = 1, timer = 0;

    int beat_period_l3 = dma_period_l3();        // cycles per beat, L3 <-> TCDM
    int beat_period_tcdm = dma_period_l3() > 0;  // cycles per beat, TCDM <-> TCDM

    void clear() { q.clear(); head = 0; done_cnt = 0; active = false; }
    void rewind() { head = 0; done_cnt = 0; active = false; }  // drain the same queue again
    void enqueue(uint32_t tcdm_addr, uint32_t bytes, bool l3, uint64_t at_rel) {
        uint32_t beats = (bytes + 63) / 64;
        if (!beats) return;
        q.push_back({tcdm_addr, beats, l3 ? beat_period_l3 : beat_period_tcdm, at_rel});
    }
    bool busy() const { return active || head < q.size(); }
    // Advance to relative cycle `cyc`; returns the mask of banks the DMA owns (0 = idle). A beat occupies
    // its superbank in the first cycle of its period.
    uint32_t step(uint64_t cyc) {
        if (!active) {
            if (head >= q.size() || q[head].at_rel > cyc) return 0;  // not launched yet
            Xfer& x = q[head++];
            active = true; addr = x.tcdm_addr; beats_left = x.beats; period = x.period; timer = x.period;
        }
        uint32_t mask = (period > 0 && timer == period) ? (0xFFu << (((addr >> 6) & 3) * 8)) : 0u;  // beat this cyc
        if (--timer <= 0) {                            // beat done -> advance address, next beat
            addr += 64;
            if (--beats_left == 0) { active = false; done_cnt++; }
            timer = period;
        }
        return mask;
    }
};

// ---- Reader streamer: AGU + address and data FIFO per lane --------------------
// Every lane issues on its own, up to addr_depth requests in flight and data_depth groups ahead of the
// consumer. A group can be consumed once all lanes have landed it. An innermost stride-0 dimension replays
// the group `reuse` times.
struct CycReader {
    // config
    uint64_t base = 0;
    int32_t ts[4] = {0, 0, 0, 0};          // temporal strides (bytes)
    int eb[4] = {1, 1, 1, 1};              // effective temporal bounds (stride-0 dim0 -> 1)
    int num_channel = 1;
    int n_spatial = 1;
    int32_t sstride[2] = {8, 0};
    int sbound[2] = {1, 1};
    int data_depth = 8;                     // data FIFO: groups ahead of the consumer
    int addr_depth = 4;                     // address FIFO: requests in flight
    int reuse = 1;                          // replays per group (stride-0 dim0 bound)
    int port = 0;
    int remap = 0;                          // AGU address remap (agu_swz)

    // per-lane pipelined state
    long lane_issued[8] = {0};             // groups this lane has had granted
    long lane_landed[8] = {0};             // groups landed for this lane (+1cc after grant)
    int  pend[8] = {0};                    // granted this cycle -> land next
    long consumed = 0;                      // groups the consumer has popped
    int  reuse_left = 0;
    bool active = false, done = false;
    int  fifo_occ = 0;                      // consumer-visible available groups = min(landed)-consumed
    // Temporal position and number of the reads granted this cycle (lane 0), for the stale-read check.
    int  ti[4] = {0, 0, 0, 0};
    int  pending_push = 0;

    // BIST: group indices in delivery order.
    bool track_idx = false;
    long prod_delivered = 0;
    int idx_ring[64] = {0};
    int ir_head = 0, ir_tail = 0, ir_cnt = 0;
    bool pop_idx(int& v) {
        if (ir_cnt == 0) return false;
        v = idx_ring[ir_head]; ir_head = (ir_head + 1) & 63; ir_cnt--; return true;
    }

    long total() const { return (long)eb[0] * eb[1] * eb[2] * eb[3]; }
    long min_landed() const {
        long m = lane_landed[0];
        for (int l = 1; l < num_channel; l++) if (lane_landed[l] < m) m = lane_landed[l];
        return m;
    }
    void set_ti(long g) { long r = g % (total() ? total() : 1); for (int d = 0; d < 4; d++) { ti[d] = (int)(r % eb[d]); r /= eb[d]; } }

    void configure(const Agu& a, int nch, int nsp, int fd, int prt);
    uint64_t lane_addr(long group, int lane) const;     // byte address of `lane` at temporal `group`
    void propose(Fabric& f);
    void commit(Fabric& f, const bool granted[64], int& grant_idx);
    bool pop();
    // Call at the top of a cycle: land the reads granted in the previous one.
    void land_reads() {
        for (int l = 0; l < num_channel; l++) { lane_landed[l] += pend[l]; pend[l] = 0; }
        long m = min_landed();
        if (track_idx) while (ir_cnt < 64 && prod_delivered < m) { idx_ring[ir_tail] = (int)prod_delivered++; ir_tail = (ir_tail + 1) & 63; ir_cnt++; }
        fifo_occ = (reuse > 1) ? (m > consumed ? 1 : 0) : (int)(m - consumed);
    }
    int total_read_groups() const { return (int)total(); }
    void reset() {                          // restart the AGU
        for (int l = 0; l < 8; l++) { lane_issued[l] = lane_landed[l] = 0; pend[l] = 0; }
        consumed = 0; reuse_left = 0; fifo_occ = 0; pending_push = 0; prod_delivered = 0;
        ir_head = ir_tail = ir_cnt = 0; done = false; active = true;
    }
};

// ---- Writer streamer: AGU + output FIFO ---------------------------------------
// The core pushes groups; a group is written once all its lanes are granted.
struct CycWriter {
    uint64_t base = 0;
    int32_t ts[4] = {0, 0, 0, 0};
    int eb[4] = {1, 1, 1, 1};
    int num_channel = 1;
    int n_spatial = 1;
    int32_t sstride[2] = {8, 0};
    int sbound[2] = {1, 1};
    int port = 0;
    int remap = 0;         // AGU address remap (agu_swz)
    int depth = 8;         // output FIFO depth
    int ti[4] = {0, 0, 0, 0};
    bool lane_done[8] = {false};
    long fifo_occ = 0;     // groups produced by the core, waiting to be written
    long written = 0;      // groups committed to TCDM
    bool done = false;
    void configure(const Agu& a, int nch, int nsp, int prt);
    uint64_t lane_addr(int lane) const;
    void push(long groups) { fifo_occ += groups; }
    void propose(Fabric& f);
    void commit(Fabric& f, const bool granted[64], int& grant_idx);
    long total_beats() const { return (long)eb[0] * eb[1] * eb[2] * eb[3]; }
};

// Bank-conflict probe: drives a reader whose consumer pops one beat every `consume_period` cycles.
// Returns the cycles until n_beats beats are consumed.
uint64_t cyc_reader_test(const Agu& r7_agu, int num_channel, int n_spatial, int fifo_depth,
                         int consume_period, int n_beats, uint32_t dma_mask = 0);

// Cycles the SUC (StateUpdateCore.scala) needs for seqLen * dInner_tile outputs at one per cycle, with one
// BC refresh (4 R7 reads) every delaySU iterations. dma_mask = banks owned by a concurrent DMA.
uint64_t cyc_suc_duration(const Agu& r7_agu, int seqLen, int dInner_tile, uint32_t dma_mask = 0);

// BIST of the BC delivery: a clean pass, and a pass in which the consumer counts reads that have not landed.
struct SucBistResult {
    bool clean_complete;     // all outputs finished
    bool clean_poison_free;  // no read of a group that had not landed
    bool fault_detected;     // the faulty pass did read one
    long groups;             // BC groups consumed in the clean run
    int clean_poison_count;  // number of such reads in the clean pass
    int fault_poison_count;  // number of such reads in the faulty pass
    int n_idx;               // valid entries in first_idx
    int first_idx[8];        // first BC groups read too early
};
SucBistResult cyc_suc_bist(const Agu& r7_agu, int seqLen, int dInner_tile);
