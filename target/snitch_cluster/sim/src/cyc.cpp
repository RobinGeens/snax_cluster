// Copyright 2026 KU Leuven. memsim — per-cycle TCDM fabric and streamers.
#include "cyc.hpp"

#include <cstdio>
#include <cstdlib>

// --- contention histogram (MEMSIM_BANKHIST) ---
bool Fabric::h_on = false;
long Fabric::h_req[Fabric::NB] = {0};
long Fabric::h_conf[Fabric::NB] = {0};
long Fabric::h_portbank[18][Fabric::NB] = {{0}};
long Fabric::h_portgrant[18] = {0};
long Fabric::h_pair[18][18] = {{0}};
void Fabric::hist_reset() {
    for (int b = 0; b < NB; b++) { h_req[b] = h_conf[b] = 0; for (int p = 0; p < 18; p++) h_portbank[p][b] = 0; }
    for (int p = 0; p < 18; p++) { h_portgrant[p] = 0; for (int q = 0; q < 18; q++) h_pair[p][q] = 0; }
}
void Fabric::hist_dump(const char* tag) {
    if (!h_on) return;
    // Ports are the fabric tokens of cyc_engine.cpp (enum T_*).
    const int osP[] = {0, 1, 2}, sucP[] = {3, 4, 5}, isP[] = {6, 7, 8, 12};
    long tot_req = 0, tot_conf = 0;
    fprintf(stderr, "[BANKHIST %s] bank: req conf | osCore SUC isCore (which streams hit each bank)\n", tag);
    for (int b = 0; b < NB; b++) {
        if (h_req[b] == 0) continue;
        long os = 0, su = 0, is = 0;
        for (int p : osP) os += h_portbank[p][b];
        for (int p : sucP) su += h_portbank[p][b];
        for (int p : isP) is += h_portbank[p][b];
        tot_req += h_req[b];
        tot_conf += h_conf[b];
        fprintf(stderr, "  b%02d: %8ld %8ld | os=%-8ld suc=%-8ld is=%-8ld\n", b, h_req[b], h_conf[b], os, su, is);
    }
    long pt[18] = {0};
    for (int p = 0; p < 18; p++) for (int b = 0; b < NB; b++) pt[p] += h_portbank[p][b];
    fprintf(stderr, "[BANKHIST %s] per-port lane-reqs: R0=%ld R1=%ld W0=%ld R7dtBC=%ld R10z=%ld W2y=%ld R11=%ld R12=%ld W3=%ld R13=%ld\n",
            tag, pt[0], pt[1], pt[2], pt[3], pt[4], pt[5], pt[6], pt[7], pt[8], pt[12]);
    // stall = requests - grants; comparable to the [TCDM_STALL] counters of sparse_interconnect_wrapper.sv
    const char* nm[18] = {"R0","R1","W0","R7dtBC","R10z","W2y","R11","R12","W3","R2","R3","R5","R13",
                          "?13","?14","?15","?16","?17"};
    fprintf(stderr, "[BANKHIST %s] per-port req/grant/stall (engine):\n", tag);
    for (int p = 0; p < 18; p++) {
        if (pt[p] == 0 && h_portgrant[p] == 0) continue;
        fprintf(stderr, "  %-7s req=%-9ld grant=%-9ld stall=%-9ld (%.0f%%)\n", nm[p], pt[p], h_portgrant[p],
                pt[p] - h_portgrant[p], pt[p] ? 100.0 * (pt[p] - h_portgrant[p]) / pt[p] : 0.0);
    }
    fprintf(stderr, "[BANKHIST %s] total req=%ld conflicts=%ld (%.1f%% of requests lost arbitration)\n",
            tag, tot_req, tot_conf, tot_req ? 100.0 * tot_conf / tot_req : 0.0);
    fprintf(stderr, "[BANKHIST %s] loser -> winners (times `loser` lost a bank to `winner`):\n", tag);
    for (int lp = 0; lp < 18; lp++) {
        long lt = 0; for (int wp = 0; wp < 18; wp++) lt += h_pair[lp][wp];
        if (lt == 0) continue;
        fprintf(stderr, "  %-7s lost %-8ld to:", nm[lp], lt);
        for (int wp = 0; wp < 18; wp++) if (h_pair[lp][wp] > 0) fprintf(stderr, " %s=%ld", nm[wp], h_pair[lp][wp]);
        fprintf(stderr, "\n");
    }
}

void CycReader::configure(const Agu& a, int nch, int nsp, int fd, int prt) {
    base = a.base;
    for (int i = 0; i < 4; i++) ts[i] = a.t_stride[i];
    num_channel = nch;
    n_spatial = nsp;
    data_depth = fd;       // data FIFO
    addr_depth = fd;       // address FIFO, same depth (StreamParamGen)
    port = prt;
    remap = a.remap;
    sstride[0] = a.s_stride[0];
    sstride[1] = a.s_stride[1];
    if (nsp == 2) { sbound[0] = 2; sbound[1] = 2; }
    else { sbound[0] = nch; sbound[1] = 1; }
    // innermost stride-0 dim = replay
    reuse = (a.t_stride[0] == 0 && a.t_bound[0] > 1) ? a.t_bound[0] : 1;
    eb[0] = (reuse > 1) ? 1 : (a.t_bound[0] ? a.t_bound[0] : 1);
    for (int i = 1; i < 4; i++) eb[i] = a.t_bound[i] ? a.t_bound[i] : 1;
    reset();
}

// Byte address of `lane` at temporal group index `group` (cyclic over the AGU extent).
uint64_t CycReader::lane_addr(long group, int lane) const {
    long r = group % (total() ? total() : 1), ti0[4];
    for (int d = 0; d < 4; d++) { ti0[d] = r % eb[d]; r /= eb[d]; }
    int64_t toff = ti0[0] * ts[0] + ti0[1] * ts[1] + ti0[2] * ts[2] + ti0[3] * ts[3];
    int64_t soff;
    if (n_spatial == 2) { int i = lane % sbound[0], j = lane / sbound[0]; soff = (int64_t)i * sstride[0] + (int64_t)j * sstride[1]; }
    else soff = (int64_t)lane * sstride[0];
    return base + toff + soff;
}

// Every lane proposes the address of its next group, if both FIFOs have room.
void CycReader::propose(Fabric& f) {
    if (!active) return;
    int prio = (min_landed() - consumed <= 1) ? 1 : 0;   // near-empty (ComplexQueue.scala)
    for (int l = 0; l < num_channel; l++) {
        long g = lane_issued[l];
        if (g - consumed >= data_depth) continue;        // data FIFO full
        if (g - lane_landed[l] >= addr_depth) continue;  // address FIFO full
        uint32_t a = agu_swz((uint32_t)lane_addr(g, l), remap);
        f.post((a >> 3) & 31, (port << 4) | l, prio);
    }
}

void CycReader::commit(Fabric& f, const bool granted[64], int& grant_idx) {
    pending_push = 0;
    if (!active) return;
    for (int l = 0; l < num_channel; l++) {
        long g = lane_issued[l];
        if (g - consumed >= data_depth) continue;
        if (g - lane_landed[l] >= addr_depth) continue;
        if (granted[grant_idx++]) {                      // granted
            if (l == 0) set_ti(g);                       // for the stale-read check
            lane_issued[l]++; pend[l]++; pending_push++;
        }
    }
}

bool CycReader::pop() {
    if (reuse_left > 0) { reuse_left--; return true; }   // replay
    if (min_landed() > consumed) {
        consumed++;
        if (reuse > 1) reuse_left = reuse - 1;
        long m = min_landed();
        fifo_occ = (reuse > 1) ? (m > consumed ? 1 : 0) : (int)(m - consumed);
        return true;
    }
    return false;
}

void CycWriter::configure(const Agu& a, int nch, int nsp, int prt) {
    base = a.base;
    for (int i = 0; i < 4; i++) { ts[i] = a.t_stride[i]; eb[i] = a.t_bound[i] ? a.t_bound[i] : 1; }
    num_channel = nch; n_spatial = nsp; port = prt; remap = a.remap;
    sstride[0] = a.s_stride[0]; sstride[1] = a.s_stride[1];
    if (nsp == 2) { sbound[0] = 2; sbound[1] = 2; } else { sbound[0] = nch; sbound[1] = 1; }
    for (int i = 0; i < 4; i++) ti[i] = 0;
    for (int l = 0; l < 8; l++) lane_done[l] = false;
    fifo_occ = 0; written = 0; done = false;
}

uint64_t CycWriter::lane_addr(int lane) const {
    int64_t toff = (int64_t)ti[0] * ts[0] + (int64_t)ti[1] * ts[1] +
                   (int64_t)ti[2] * ts[2] + (int64_t)ti[3] * ts[3];
    int64_t soff;
    if (n_spatial == 2) { int i = lane % sbound[0], j = lane / sbound[0];
                          soff = (int64_t)i * sstride[0] + (int64_t)j * sstride[1]; }
    else soff = (int64_t)lane * sstride[0];
    return base + toff + soff;
}

void CycWriter::propose(Fabric& f) {
    if (done || fifo_occ <= 0) return;
    // near-full (ComplexQueue.scala)
    int prio = (fifo_occ >= depth - 1) ? 1 : 0;
    for (int l = 0; l < num_channel; l++)
        if (!lane_done[l]) { uint32_t a = agu_swz((uint32_t)lane_addr(l), remap); f.post((a >> 3) & 31, (port << 4) | l, prio); }
}

void CycWriter::commit(Fabric& f, const bool granted[64], int& grant_idx) {
    if (done || fifo_occ <= 0) return;
    int all = 1;
    for (int l = 0; l < num_channel; l++) {
        if (lane_done[l]) continue;
        if (granted[grant_idx++]) lane_done[l] = true; else all = 0;
    }
    if (all) {                                   // whole group written
        written++; fifo_occ--;
        for (int l = 0; l < 8; l++) lane_done[l] = false;
        int d = 0;
        for (; d < 4; d++) { if (++ti[d] < eb[d]) break; ti[d] = 0; }
    }
}

uint64_t cyc_suc_duration(const Agu& r7_agu, int seqLen, int dInner_tile, uint32_t dma_mask) {
    const int NCH = 4, delaySU = 4, RPR = 4;   // R7 lanes, iterations per refresh, groups per refresh (B+C)
    // The read-ahead is the responser FIFO plus the data buffer (Reader.scala, StreamParamGen).
    const int ADDR_D = snax_streamer_depth(7), DATA_D = 2 * ADDR_D;
    uint64_t iters = (uint64_t)seqLen * (uint64_t)dInner_tile;
    if (iters == 0) return 0;
    int32_t ts[4];
    int eb[4];
    for (int i = 0; i < 4; i++) { ts[i] = r7_agu.t_stride[i]; eb[i] = r7_agu.t_bound[i] ? r7_agu.t_bound[i] : 1; }
    if (r7_agu.t_stride[0] == 0 && r7_agu.t_bound[0] > 1) eb[0] = 1;   // replay
    auto step_bank = [&](long s, int lane) -> int {                    // bank of `lane` at temporal step s
        long t0 = s % eb[0]; long r = s / eb[0];
        long t1 = r % eb[1]; r /= eb[1];
        long t2 = r % eb[2]; r /= eb[2];
        long t3 = r % eb[3];
        int64_t toff = t0 * ts[0] + t1 * ts[1] + t2 * ts[2] + t3 * ts[3];
        int i = lane % 2, j = lane / 2;
        int64_t soff = (int64_t)i * r7_agu.s_stride[0] + (int64_t)j * r7_agu.s_stride[1];
        return (int)((agu_swz((uint32_t)(r7_agu.base + toff + soff), r7_agu.remap) >> 3) & 31);
    };
    long issued[NCH] = {0}, landed[NCH] = {0};   // steps granted / landed per lane
    int  pend[NCH] = {0};                         // granted this cycle
    long agu = 0, consumed = 0;                   // groups generated / consumed
    Fabric f;
    uint64_t cyc = 0, out = 0;
    int k = 0; bool have_bc = false;
    while (out < iters && cyc < 1000000000ULL) {
        cyc++;
        for (int l = 0; l < NCH; l++) { landed[l] += pend[l]; pend[l] = 0; }   // land
        bool room = true;                                                       // the AGU fills the lanes together
        for (int l = 0; l < NCH; l++) if (agu - issued[l] >= ADDR_D) room = false;
        if (room) agu++;
        if (k == 0 && !have_bc) {                                               // refresh
            long avail = landed[0];
            for (int l = 1; l < NCH; l++) if (landed[l] < avail) avail = landed[l];
            if (avail - consumed >= RPR) { consumed += RPR; have_bc = true; }
        }
        f.begin_cycle(dma_mask);
        for (int l = 0; l < NCH; l++)                                           // the lanes issue independently
            if (issued[l] < agu && issued[l] - consumed < DATA_D)               // address available, data FIFO has room
                f.post(step_bank(issued[l], l), (7 << 4) | l);
        bool g[64]; f.arbitrate(g);
        int gi = 0;
        for (int l = 0; l < NCH; l++)
            if (issued[l] < agu && issued[l] - consumed < DATA_D)
                if (g[gi++]) { issued[l]++; pend[l] = 1; }                      // lands next cycle
        if (have_bc) { out++; if (++k == delaySU) { k = 0; have_bc = false; } } // one output per cycle
    }
    return cyc;
}

// One BIST pass. With `inject`, one refresh is consumed a cycle before its reads land.
struct BistPass {
    long groups = 0;
    bool completed = false;
    int poison_count = 0;
    int n_idx = 0;
    int idx[8] = {0};          // BC groups read before they landed
};

static void suc_bist_pass(const Agu& agu, int seqLen, int dInner_tile, bool inject, BistPass& out) {
    const int delaySU = 4, RPR = 4;          // 4 R7 groups per refresh (B+C)
    long iters = (long)seqLen * dInner_tile;
    CycReader r;
    r.configure(agu, 4, 2, 4, 7);
    r.track_idx = true;
    Fabric f;
    long iter = 0, expect = 0;
    int k = 0;
    bool have_bc = false, fault_done = false;
    uint64_t cyc = 0;
    // Pop a full refresh and record every group that has not landed.
    auto consume = [&]() {
        for (int p = 0; p < RPR; p++) {
            int idx;
            if (!r.pop_idx(idx)) {
                out.poison_count++;
                if (out.n_idx < 8) out.idx[out.n_idx++] = (int)(expect + p);
            } else {
                r.pop();  // free the data FIFO
            }
        }
        expect += RPR;
        have_bc = true;
    };
    while (iter < iters && cyc < 2000000000ULL) {
        cyc++;
        // Injected fault: count the reads granted in the previous cycle as landed.
        if (inject && !fault_done && k == 0 && !have_bc &&
            r.ir_cnt < RPR && r.ir_cnt + r.pending_push >= RPR) {
            fault_done = true;
            consume();
        }
        r.land_reads();
        if (r.done) r.reset();
        if (k == 0 && !have_bc && r.ir_cnt >= RPR) consume();   // regular refresh
        f.begin_cycle(0);
        r.propose(f);
        bool g[64];
        f.arbitrate(g);
        int gi = 0;
        r.commit(f, g, gi);
        if (have_bc) { iter++; if (++k == delaySU) { k = 0; have_bc = false; } }
    }
    out.groups = expect;
    out.completed = (iter == iters);
}

SucBistResult cyc_suc_bist(const Agu& r7_agu, int seqLen, int dInner_tile) {
    BistPass clean, fault;
    suc_bist_pass(r7_agu, seqLen, dInner_tile, false, clean);
    suc_bist_pass(r7_agu, seqLen, dInner_tile, true, fault);
    SucBistResult res{};
    res.clean_complete = clean.completed;
    res.clean_poison_free = (clean.poison_count == 0);
    res.fault_detected = (fault.poison_count > 0);
    res.groups = clean.groups;
    res.clean_poison_count = clean.poison_count;
    res.fault_poison_count = fault.poison_count;
    // Report the indices of the clean pass if it failed, else those of the faulty pass.
    const BistPass& src = clean.poison_count ? clean : fault;
    res.n_idx = src.n_idx;
    for (int i = 0; i < src.n_idx; i++) res.first_idx[i] = src.idx[i];
    return res;
}

uint64_t cyc_reader_test(const Agu& agu, int nch, int nsp, int fifo_depth,
                         int consume_period, int n_beats, uint32_t dma_mask) {
    CycReader r;
    r.configure(agu, nch, nsp, fifo_depth, 7);
    int total = r.total_read_groups();
    if (n_beats > total) n_beats = total;
    Fabric f;
    uint64_t cyc = 0;
    int consumed = 0, since_pop = 0;
    while (consumed < n_beats && cyc < 100000000ULL) {
        cyc++;
        r.land_reads();
        f.begin_cycle(dma_mask);
        r.propose(f);
        bool granted[64];
        f.arbitrate(granted);
        int gi = 0;
        r.commit(f, granted, gi);
        if (++since_pop >= consume_period) {
            if (r.pop()) { consumed++; since_pop = 0; }
            // FIFO empty: retry next cycle
        }
    }
    return cyc;
}
