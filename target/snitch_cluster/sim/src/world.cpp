// Copyright 2026 KU Leuven. memsim — SimWorld implementation.
#include "world.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <vector>

#include "cyc.hpp"
#include "cyc_engine.hpp"
#include "fp.hpp"

// 8-byte lanes per port (R0..R13, W0..W3).
static const int PORT_NCH[N_PORTS] = {2, 4, 1, 1, 1, 1, 1, 4, 1, 1, 1, 1, 4, 4, 1, 1, 1, 4};

SimWorld::SimWorld() {
    for (int i = 0; i < 256; i++) csr_to_port_[i] = -1;
    uint32_t c = SNAX_STREAMER_CFG_LO;
    for (int p = 0; p < N_PORTS; p++) {
        int n_s    = (p == 7 || p == 17) ? 2 : 1;  // spatial strides
        layout_[p] = {c, n_s};
        int block  = 2 + n_s + 4 + 4 + 1;  // base_lo/hi + s_stride[n_s] + t_bound[4] + t_stride[4] + addr_remap
        for (int k = 0; k < block; k++) csr_to_port_[(c - SNAX_STREAMER_CFG_LO) + k] = p;
        c += block;
    }
    // c == SNAX_DELAYED_START_R10
}

void SimWorld::decode_ports() {
    for (int p = 0; p < N_PORTS; p++) {
        int i   = layout_[p].base_csr - SNAX_STREAMER_CFG_LO;
        int n_s = layout_[p].n_s;
        Agu& a  = ports_[p];
        a.base  = ((uint64_t)raw_[i + 1] << 32) | raw_[i + 0];
        a.n_s   = n_s;
        for (int k = 0; k < n_s; k++) a.s_stride[k] = (int32_t)raw_[i + 2 + k];
        for (int k = 0; k < 4; k++) a.t_bound[k] = (int32_t)raw_[i + 2 + n_s + k];
        for (int k = 0; k < 4; k++) a.t_stride[k] = (int32_t)raw_[i + 2 + n_s + 4 + k];
        a.remap = (int)raw_[i + 2 + n_s + 8];
        a.enabled = (a.t_bound[0] != 0);  // a zero first bound disables the port
    }
}

uint32_t SimWorld::dma_submit(const DmaDesc& d, uint64_t at) {
    uint32_t src = (uint32_t)d.src, dst = (uint32_t)d.dst;
    // The data moves at once; only the timing is modelled below.
    std::vector<uint8_t> buf(d.size);
    uint32_t rows = d.is_2d ? d.repeat : 1;
    bool zero     = true;
    for (uint32_t r = 0; r < rows; r++) {
        mem->read(src + r * d.src_stride, buf.data(), d.size);
        mem->write(dst + r * d.dst_stride, buf.data(), d.size);
        zero = zero && std::all_of(buf.begin(), buf.end(), [](uint8_t b) { return b == 0; });
    }
    // MEMSIM_L3_BYTES
    uint64_t bytes = (uint64_t)d.size * rows;
    if (d.src_is_l3 && d.dst_is_l3) {
        l3_bytes_.l3_to_l3 += bytes;
    } else if (d.src_is_l3) {
        l3_bytes_.rd += bytes;
        bool fresh = true;  // no DMA has written the source
        for (uint32_t r = 0; zero && fresh && r < rows; r++)
            for (uint32_t l = (src + r * d.src_stride) >> 6; fresh && l <= (src + r * d.src_stride + d.size - 1) >> 6; l++)
                fresh = !l3_written_.count(l);
        if (zero && fresh) l3_bytes_.rd_zero += bytes;
    } else if (d.dst_is_l3) {
        l3_bytes_.wr += bytes;
    }
    if (!d.src_is_l3) tcdm_bytes_.dma_rd += bytes;  // MEMSIM_TCDM_BYTES
    if (!d.dst_is_l3) tcdm_bytes_.dma_wr += bytes;
    if (d.dst_is_l3 && d.size > 0)
        for (uint32_t r = 0; r < rows; r++)
            for (uint32_t l = (dst + r * d.dst_stride) >> 6; l <= (dst + r * d.dst_stride + d.size - 1) >> 6; l++)
                l3_written_.insert(l);
    // One channel, 64 B per beat. The first transfer of a chain pays the first-beat latency, the next ones follow
    // without a gap.
    uint64_t beats      = ((uint64_t)d.size * rows + 63) / 64;
    bool l3             = d.src_is_l3 || d.dst_is_l3;
    uint32_t first_beat = l3 ? dma_first_beat_l3_ : dma_first_beat_tcdm_;
    uint64_t cycles     = beats * (l3 ? std::max(1, dma_period_l3()) : 1);
    uint64_t seg_start  = (at >= dma_busy_until_) ? at : dma_busy_until_;
    if (at >= dma_busy_until_)  // idle
        dma_busy_until_ = at + first_beat + cycles;
    else  // queued behind earlier transfers
        dma_busy_until_ += cycles;
    rec(TR_DMA, seg_start, dma_busy_until_, beats);
    // 8 words per beat on every side of the copy that lies in TCDM.
    int tcdm_sides = (d.src_is_l3 ? 0 : 1) + (d.dst_is_l3 ? 0 : 1);
    rec(TR_TCDM, seg_start, dma_busy_until_, beats * 8 * (uint64_t)tcdm_sides);
    if (tcdm_sides > 0) dma_busy_addr_ = d.dst_is_l3 ? src : dst;  // for the engine: transfer in flight at START
    // The engine steps the transfer along with the streamers.
    if (engine_active_ && at >= accel_start_ && tcdm_sides > 0) {
        advance_to(at);
        uint32_t ta = d.dst_is_l3 ? src : dst;
        engine_.dma_enqueue(ta, d.size * rows, l3, at - accel_start_);
        if (std::getenv("MEMSIM_ENGDBG"))
            std::fprintf(stderr, "  [ENQ] +%lld dst=%08x sb%d bytes=%u l3=%d\n",
                         (long long)(at - accel_start_), ta, (int)((ta >> 6) & 3), d.size * rows, (int)l3);
    }
    ++dma_txid_;
    if (std::getenv("MEMSIM_DMA") && dma_txid_ <= 8) {
        std::fprintf(stderr, "  dma#%u src=0x%08x dst=0x%08x size=%u 2d=%d rep=%u beats=%llu busy_until=%llu\n",
                     dma_txid_, src, dst, d.size, d.is_2d, d.repeat, (unsigned long long)beats,
                     (unsigned long long)dma_busy_until_);
    }
    return dma_txid_;
}

void SimWorld::snax_write(uint32_t csr, uint32_t val, uint64_t at) {
    if (csr >= SNAX_STREAMER_CFG_LO && csr <= SNAX_STREAMER_CFG_HI) {
        raw_[csr - SNAX_STREAMER_CFG_LO] = val;
        return;
    }
    switch (csr) {
        case SNAX_STREAMER_START:
            break;  // the launch happens at SIMBACORE_START
        case SNAX_DELAYED_START_R10:
            // The release takes effect in the cycle of the write.
            if (val && engine_active_) { advance_to(at); engine_.release_r10(); }
            break;
        case SNAX_DELAYED_START_R11:
            if (val && engine_active_) { advance_to(at); engine_.release_r11(); }
            break;
        case SNAX_MODE:
            cfg_.mode = val;
            break;
        case SNAX_SEQ_LEN:
            cfg_.seqLen = val;
            break;
        case SNAX_D_MODEL:
            cfg_.dModel = val;
            break;
        case SNAX_DT_RANK:
            cfg_.dtRank = val;
            break;
        case SNAX_D_INNER:
            cfg_.dInner = val;
            break;
        case SNAX_D_FINAL:
            cfg_.dFinal = val;
            break;
        case SNAX_SIMBACORE_START:
            if (val) run_invocation(at);
            break;
        default:
            break;
    }
}

// Streamer config that is written while the accelerator is busy (CSR preloading) costs nothing.
bool SimWorld::snax_write_serializes(uint32_t csr, uint64_t at) const {
    bool config = (csr >= SNAX_STREAMER_CFG_LO && csr <= SNAX_STREAMER_CFG_HI);
    bool busy   = at < accel_end_;
    return !(config && busy);
}

uint32_t SimWorld::gauge_at(uint64_t now, uint64_t t0, uint64_t t1, uint32_t total) const {
    if (now <= t0 || total == 0) return 0;
    if (now >= t1 || t1 <= t0) return total;
    return (uint32_t)((unsigned long long)(now - t0) * total / (t1 - t0));
}

uint32_t SimWorld::snax_read(uint32_t csr, uint64_t at, bool& is_poll) {
    is_poll = false;
    switch (csr) {
        case SNAX_STREAMER_BUSY:
            is_poll = true;
            return (engine_active_ || at < accel_end_) ? 1 : 0;
        case SNAX_SIMBACORE_BUSY:
            is_poll = true;
            return (engine_active_ || at < accel_end_) ? 1 : 0;
        case SNAX_STREAMER_PERF:
            return 0;
        case SNAX_SIMBACORE_PERF:
            return perf_;
        case SNAX_R10_GAUGE:
            is_poll = true;
            // Without the engine: a linear ramp.
            if (engine_used_) return engine_.g_r10();
            return gauge_at(at, accel_start_, t_oscore_done_, g_r10_total_);
        case SNAX_R11_GAUGE:
            is_poll = true;
            if (engine_used_) return engine_.g_r11();
            return gauge_at(at, t_suc_start_, t_suc_done_, g_r11_total_);
        case SNAX_ISCORE_TILE_CNT:
            is_poll = true;
            if (engine_used_) return engine_.g_iscore();
            // With the SUC the isCore runs last, otherwise from the start.
            return gauge_at(at, phase2_ ? t_suc_done_ : accel_start_, accel_end_, g_iscore_total_);
        default:
            if (csr >= SNAX_STREAMER_CFG_LO && csr <= SNAX_STREAMER_CFG_HI) return raw_[csr - SNAX_STREAMER_CFG_LO];
            return 0;
    }
}

// Hand the rest of a DMA that is in flight at START to the engine.
void SimWorld::enqueue_dma_in_flight() {
    if (dma_busy_until_ <= accel_start_ || !dma_busy_addr_) return;
    uint64_t left = dma_busy_until_ - accel_start_, period = std::max(1, dma_period_l3());
    if (std::getenv("MEMSIM_ENGDBG"))
        std::fprintf(stderr, "  [GROUND] initial DMA grounding=%llu cyc (sb of addr %08x)\n", (unsigned long long)left,
                     dma_busy_addr_);
    engine_.dma_enqueue(dma_busy_addr_, (uint32_t)((left + period - 1) / period * 64), true, 0);
}

void SimWorld::run_invocation(uint64_t at) {
    decode_ports();
    // MEMSIM_TCDM_BYTES: bytes every started port moves in this launch, per set of enabled cores
    const int units = (int)((cfg_.mode >> 19) & 7);
    for (int p = 0; p < N_PORTS; p++) {
        const Agu& a = ports_[p];
        if (!a.enabled) continue;
        uint64_t steps = 1;
        bool started = true;
        for (int d = 0; d < 4; d++) {
            started = started && a.t_bound[d] != 0;
            if (d == 0 && p < N_READERS && a.t_stride[0] == 0) continue;  // read once, replayed
            steps *= a.t_bound[d] ? (uint64_t)a.t_bound[d] : 1;
        }
        (started ? tcdm_bytes_.port[units][p] : tcdm_bytes_.idle_cfg) += steps * PORT_NCH[p] * 8;
    }
    // Reset the state of the launch.
    engine_active_ = false;
    engine_used_   = false;
    // ---- conflict-free cycles of every stage; cfg_.dInner is that of the tile ----
    const uint32_t Mu = 16, Nu = 24;
    uint32_t M_i = cfg_.seqLen / Mu;                            // seqLen tiles
    uint32_t osN = (cfg_.dInner >= Nu) ? cfg_.dInner / Nu : 0;  // N-tiles of the osCore
    uint32_t K_i = osN;                                         // K-tiles of the isCore
    // Enable bits of MODE (SimbaCoreCtrlBundle)
    bool en_osCore = (cfg_.mode >> 21) & 1;
    bool en_suCore = (cfg_.mode >> 20) & 1;
    bool en_isCore = (cfg_.mode >> 19) & 1;
    bool is_simd   = !(en_osCore || en_suCore || en_isCore);
    osc_dur_       = en_osCore ? (uint64_t)M_i * osN * cfg_.dModel : 0;
    isc_dur_       = en_isCore ? (uint64_t)M_i * cfg_.dFinal * K_i : 0;
    phase2_        = en_suCore;
    Fabric::h_on   = std::getenv("MEMSIM_BANKHIST") != nullptr;
    if (Fabric::h_on && (en_suCore || en_osCore || en_isCore)) Fabric::hist_reset();

    // Includes the bank conflict of R7.
    suc_dur_ = 0;
    if (en_suCore) {
        suc_dur_ = cyc_suc_duration(ports_[7], cfg_.seqLen, cfg_.dInner, 0);
        if (std::getenv("MEMSIM_ACC"))
            std::fprintf(stderr,
                         "  SUC per-cycle: suc=%llu "
                         "(seqLen=%u dInner_tile=%u)\n",
                         (unsigned long long)suc_dur_, cfg_.seqLen, cfg_.dInner);
    }

    accel_start_ = at;
    if (is_simd) {
        // SIMD
        engine_.configure(ports_, cfg_, r10_start_cnt_, r11_start_cnt_, 0);
        engine_.rec_fires = false;
        engine_.rec_fifo  = trace_on_;
        engine_active_ = engine_used_ = engine_.active();
        if (engine_active_) {
            accel_end_     = accel_start_ + 1000000000ULL;  // set by advance_to() at the end
            t_oscore_done_ = t_suc_start_ = t_suc_done_ = accel_start_;
            enqueue_dma_in_flight();
        } else {  // no port enabled
            t_oscore_done_ = t_suc_done_ = accel_end_ = at;
        }
    } else if (en_suCore) {
        // With the SUC
        // Cycles of the dt projection, 0 without it.
        long sw_cyc = (((cfg_.mode >> 10) & 0x3) == 2 && dtRankUnroll_ && cfg_.dtRank)
                          ? (long)((uint64_t)cfg_.seqLen * cfg_.dInner * cfg_.dtRank / (4u * dtRankUnroll_))
                          : 0;
        {
            engine_.configure(ports_, cfg_, r10_start_cnt_, r11_start_cnt_, sw_cyc);
            engine_.rec_fires = true;
            engine_.rec_fifo  = trace_on_;
            engine_active_ = engine_used_ = engine_.active();
            if (engine_active_) {
                accel_end_     = accel_start_ + 1000000000ULL;  // set by advance_to() at the end
                t_oscore_done_ = t_suc_start_ = t_suc_done_ = accel_start_;
                enqueue_dma_in_flight();
            }
        }
        if (!engine_active_) {  // nothing to compute: stages one after the other
            t_oscore_done_ = at + osc_dur_;
            t_suc_start_   = t_oscore_done_;
            t_suc_done_    = t_suc_start_ + suc_dur_;
            uint64_t t_isc_start = t_suc_done_, t_isc_done = t_isc_start + isc_dur_;
            accel_end_     = t_isc_done;
            if (en_osCore) rec(TR_OSCORE, accel_start_, accel_start_ + osc_dur_, osc_dur_);
            rec(TR_SUC, t_suc_start_, t_suc_done_, (uint64_t)cfg_.seqLen * cfg_.dInner);
            if (en_isCore) rec(TR_ISCORE, t_isc_start, t_isc_done, isc_dur_);
        }
    } else if (en_osCore && !en_isCore) {
        // osCore only
        engine_.configure(ports_, cfg_, r10_start_cnt_, r11_start_cnt_, 0);
        engine_.rec_fires = true;
        engine_.rec_fifo  = trace_on_;
        engine_active_ = engine_used_ = engine_.active();
        if (engine_active_) {
            accel_end_     = accel_start_ + 1000000000ULL;  // set by advance_to() at the end
            t_oscore_done_ = t_suc_start_ = t_suc_done_ = accel_start_;
            enqueue_dma_in_flight();
        } else {  // nothing to compute
            t_oscore_done_ = t_suc_done_ = at;
            accel_end_                   = at + osc_dur_;
            rec(TR_OSCORE, at, accel_end_, (uint64_t)M_i * osN * cfg_.dModel);
        }
    } else if (en_isCore && !en_osCore) {
        // isCore only
        engine_.configure(ports_, cfg_, r10_start_cnt_, r11_start_cnt_, 0);
        engine_.rec_fires = true;
        engine_.rec_fifo  = trace_on_;
        engine_active_ = engine_used_ = engine_.active();
        if (engine_active_) {
            accel_end_     = accel_start_ + 1000000000ULL;  // set by advance_to() at the end
            t_oscore_done_ = t_suc_start_ = t_suc_done_ = accel_start_;
            enqueue_dma_in_flight();
        } else {  // nothing to compute
            t_oscore_done_ = t_suc_done_ = at;
            accel_end_                   = at + isc_dur_;
            rec(TR_ISCORE, at, accel_end_, (uint64_t)M_i * cfg_.dFinal * K_i);
        }
    } else {
        // osCore and isCore without the SUC (PHASE1, IS_OSGEMM)
        int sw_mode = (cfg_.mode >> 10) & 0x3;  // 1 = Conv (PHASE1)
        {
            engine_.configure(ports_, cfg_, r10_start_cnt_, r11_start_cnt_, /*sw_cyc=*/0);
            engine_.rec_fires = false;
            engine_.rec_fifo  = trace_on_;
            engine_active_ = engine_used_ = engine_.active();
            if (engine_active_) enqueue_dma_in_flight();
        }
        if (engine_active_) {
            accel_end_ = accel_start_ + 1000000000ULL;  // set by advance_to() at the end
        } else {
            accel_end_ = at + osc_dur_ + isc_dur_;  // nothing to compute
        }
        t_oscore_done_ = at + osc_dur_;
        t_suc_done_    = t_oscore_done_;
        // The stages run together over the whole launch.
        if (!engine_active_) {
            rec(TR_OSCORE, at, accel_end_, osc_dur_);
            if (sw_mode == 1) {
                uint64_t conv_dur = (uint64_t)cfg_.seqLen * cfg_.dInner / 4;
                rec(TR_SWITCHCORE, at, accel_end_, conv_dur);
            }
            rec(TR_ISCORE, at, accel_end_, isc_dur_);
        }
    }
    // The performance counter (MambaCore.scala) does not run during SIMD. With the engine, advance_to() sets it.
    if (!engine_active_) perf_ = is_simd ? 0u : (uint32_t)(accel_end_ - accel_start_);
    g_r10_total_    = M_i * osN;
    g_r11_total_    = cfg_.seqLen * cfg_.dInner;
    g_iscore_total_ = M_i * cfg_.dFinal * K_i;

    // TCDM accesses of the launch for the timeline
    if (trace_on_ && !engine_active_) {
        uint64_t tcdm_words = 0;
        for (int p = 0; p < N_PORTS; p++) {
            if (!ports_[p].enabled) continue;
            uint64_t steps = 1;
            for (int d = 0; d < 4; d++) steps *= ports_[p].t_bound[d] ? (uint64_t)ports_[p].t_bound[d] : 1;
            tcdm_words += steps * PORT_NCH[p];
        }
        rec(TR_TCDM, accel_start_, accel_end_, tcdm_words);
    }

    // Checks: the audit on every launch, the others on the first one with the SUC.
    if (verify_) verify_layout();
    if (verify_ && phase2_ && !verify_ran_) {
        verify_ran_ = true;
        verify_datapath();
    }
    if (ports_[14].enabled) prev_w0_base_ = (uint32_t)ports_[14].base;

    if (std::getenv("MEMSIM_ACC"))
        std::fprintf(stderr,
                     "  accel mode=%u P%d seqLen=%u dModel=%u dInner=%u dFinal=%u "
                     "osc=%llu suc=%llu isc=%llu dur=%u busy=%llu\n",
                     cfg_.mode, phase2_ ? 2 : 1, cfg_.seqLen, cfg_.dModel, cfg_.dInner, cfg_.dFinal,
                     (unsigned long long)osc_dur_, (unsigned long long)suc_dur_, (unsigned long long)isc_dur_, perf_,
                     (unsigned long long)(accel_end_ - accel_start_));
}

// Compare FP32 results with the FP8 reference. The median ratio is divided out; an element is bad if it is off by
// more than TOL (relative) and ABS (absolute).
static bool cmp_fp32_golden(const std::vector<double>& model, const std::vector<double>& gold, const char* label,
                            int cols, double TOL, double ABS, double max_bad_frac) {
    std::vector<double> ratios;
    for (size_t i = 0; i < gold.size(); i++)
        if (std::fabs(gold[i]) > 1e-3) ratios.push_back(model[i] / gold[i]);
    double scale = 1.0;
    if (!ratios.empty()) {
        std::sort(ratios.begin(), ratios.end());
        scale = ratios[ratios.size() / 2];
    }
    int bad = 0, nfm = 0, fm[8];
    for (size_t i = 0; i < gold.size(); i++) {
        double ref = scale * gold[i], d = std::fabs(model[i] - ref);
        if (d > ABS && d / (std::fabs(ref) + 1e-3) > TOL) {
            if (nfm < 8) fm[nfm++] = (int)i;
            bad++;
        }
    }
    // A scale far from 1 is not a match, whatever the residuals.
    bool collapsed = std::fabs(scale) < 0.05 || std::fabs(scale) > 20.0;
    bool ok        = !collapsed && bad <= (int)(max_bad_frac * gold.size());
    std::fprintf(stderr, "FP32 %s vs golden: requant scale=%.4g, %d/%zu within %.0f%% -> %s%s\n", label, scale,
                 (int)gold.size() - bad, gold.size(), TOL * 100, ok ? "MATCH" : "MISMATCH",
                 collapsed ? " (scale collapse!)" : "");
    for (int i = 0; i < nfm; i++)
        std::fprintf(stderr, "    %s @ idx %d (r=%d,c=%d): model=%.3f scale*golden=%.3f\n", label, fm[i], fm[i] / cols,
                     fm[i] % cols, model[fm[i]], scale * gold[fm[i]]);
    return ok;
}

// AGU audit: checks on the addresses of all ports of a launch.
void SimWorld::verify_layout() {
    static const int NCH[N_PORTS] = {2, 4, 1, 1, 1, 1, 1, 4, 1, 1, 1, 1, 4, 4, 1, 1, 1, 4};
    const uint32_t LO = 0x10000000u, HI = 0x10000000u + 0x80000u;  // TCDM
    auto extent = [&](int p, uint32_t& lo, uint32_t& hi) {
        const Agu& a = ports_[p];
        int64_t mn = 0, mx = 0;
        for (int d = 0; d < 4; d++) {  // temporal extent
            int b     = a.t_bound[d] ? a.t_bound[d] : 1;
            int64_t s = (int64_t)(b - 1) * a.t_stride[d];
            (s >= 0 ? mx : mn) += s;
        }
        int ns = a.n_s ? a.n_s : 1;  // spatial extent
        if (ns == 2) {
            for (int s = 0; s < 2; s++) {
                int64_t v = a.s_stride[s];
                (v >= 0 ? mx : mn) += v;
            }
        } else {
            int64_t v = (int64_t)(NCH[p] - 1) * a.s_stride[0];
            (v >= 0 ? mx : mn) += v;
        }
        lo = (uint32_t)((int64_t)a.base + mn);
        hi = (uint32_t)((int64_t)a.base + mx);
    };
    uint32_t rlo[N_PORTS] = {0}, rhi[N_PORTS] = {0};
    for (int p = 0; p < N_PORTS; p++)
        if (ports_[p].enabled) extent(p, rlo[p], rhi[p]);
    layout_invs_++;
    auto report = [&](int p, const char* kind, uint32_t lo, uint32_t hi) {
        n_layout_errs_++;
        layout_pass_ = false;
        if (layout_print_budget_-- > 0)
            std::fprintf(stderr, "  LAYOUT ERROR (inv %d): %s%d %s addr [%08x,%08x]\n", layout_invs_,
                         p < N_READERS ? "R" : "W", p < N_READERS ? p : p - N_READERS, kind, lo, hi);
    };
    for (int p = 0; p < N_PORTS; p++)  // (1) bounds
        if (ports_[p].enabled && (rlo[p] < LO || rhi[p] >= HI))
            report(p, "out-of-bounds (outside TCDM)", rlo[p], rhi[p]);
    // (2) A reader that reads words of a writer reads no others. R13 instead reads no words of the other isCore inputs.
    std::vector<uint32_t> users((HI - LO) / 8, 0);  // per TCDM word: mask of the ports that access it
    auto for_words = [&](int p, auto f) {           // f(entry of `users`) for every word that port p accesses
        const Agu& a = ports_[p];
        int b[4];  // a stride-0 dim repeats the same words
        for (int d = 0; d < 4; d++) b[d] = a.t_stride[d] ? a.t_bound[d] : std::min(a.t_bound[d], 1);
        for (int i0 = 0; i0 < b[0]; i0++)
            for (int i1 = 0; i1 < b[1]; i1++)
                for (int i2 = 0; i2 < b[2]; i2++)
                    for (int i3 = 0; i3 < b[3]; i3++)
                        for (int l = 0; l < NCH[p]; l++) {
                            int64_t t = (int64_t)i0 * a.t_stride[0] + (int64_t)i1 * a.t_stride[1] +
                                        (int64_t)i2 * a.t_stride[2] + (int64_t)i3 * a.t_stride[3];
                            int64_t s = a.n_s == 2 ? (l % 2) * a.s_stride[0] + (l / 2) * a.s_stride[1]
                                                   : l * a.s_stride[0];
                            uint32_t addr = agu_swz((uint32_t)((int64_t)a.base + t + s), a.remap);
                            if (addr >= LO && addr < HI) f(users[(addr - LO) / 8]);
                        }
    };
    for (int p = 0; p < N_PORTS; p++)
        if (ports_[p].enabled) for_words(p, [&](uint32_t& m) { m |= 1u << p; });
    for (int r = 0; r < N_READERS; r++) {
        if (!ports_[r].enabled) continue;
        uint32_t any = 0, all = ~0u;  // ports that access at least one and all of the words
        for_words(r, [&](uint32_t& m) { any |= m; all &= m; });
        if (r != 13 && (any & ~all) >> N_READERS)
            report(r, "reads beyond producer's written range", rlo[r], rhi[r]);
        if (r == 13 && ((cfg_.mode >> 19) & 1) && ((any >> 11) & 3))
            report(r, "reads words of R11 or R12", rlo[r], rhi[r]);
    }
    // (3) No alias: a writer with one spatial stride never writes a word twice. Stride-0 dims accumulate and are
    // left out.
    auto alias_scan = [&](const Agu& a, long nch, int wport, bool do_report) -> bool {
        long b[4];  // without stride-0 dims
        for (int d = 0; d < 4; d++) b[d] = a.t_stride[d] == 0 ? 1 : (a.t_bound[d] ? a.t_bound[d] : 1);
        long ns    = a.s_stride[0] == 0 ? 1 : (nch ? nch : 1);
        long total = b[0] * b[1] * b[2] * b[3] * ns;
        if (total > 4000000) {  // report what is skipped
            std::fprintf(stderr, "  AGU no-alias: W%d skipped (%ld words > 4M cap)\n", wport - N_READERS, total);
            return false;
        }
        std::unordered_set<uint32_t> seen;
        seen.reserve((size_t)total * 2);
        long iter = 0;
        for (long i0 = 0; i0 < b[0]; i0++)
            for (long i1 = 0; i1 < b[1]; i1++)
                for (long i2 = 0; i2 < b[2]; i2++)
                    for (long i3 = 0; i3 < b[3]; i3++)
                        for (long s = 0; s < ns; s++, iter++) {
                            uint32_t addr = (uint32_t)((int64_t)a.base + i0 * a.t_stride[0] + i1 * a.t_stride[1] +
                                                       i2 * a.t_stride[2] + i3 * a.t_stride[3] + s * a.s_stride[0]);
                            if (!seen.insert(addr).second) {  // written before
                                if (do_report) {
                                    n_layout_errs_++;
                                    layout_pass_ = false;
                                    if (layout_print_budget_-- > 0)
                                        std::fprintf(stderr,
                                                     "  LAYOUT ERROR (inv %d): W%d ALIASES "
                                                     "word %08x (written twice by emit #%ld) -- permutation "
                                                     "within bounds\n",
                                                     layout_invs_, wport - N_READERS, addr, iter);
                                }
                                return true;  // one per writer is enough
                            }
                        }
        return false;
    };
    for (int w = N_READERS; w < N_PORTS; w++)
        if (ports_[w].enabled && ports_[w].n_s <= 1) alias_scan(ports_[w], NCH[w], w, true);
    // Self-test (MEMSIM_LAYOUT_FAULT): the audit has to find an outer stride that leaves TCDM ...
    if (std::getenv("MEMSIM_LAYOUT_FAULT") && layout_invs_ == 1) {
        int r = -1;
        for (int p = 0; p < N_READERS; p++)
            if (ports_[p].enabled) {
                r = p;
                break;
            }
        if (r >= 0) {
            int b       = ports_[r].t_bound[1] > 1 ? ports_[r].t_bound[1] - 1 : 1;
            int64_t hi  = (int64_t)ports_[r].base + (int64_t)b * (ports_[r].t_stride[1] + 0x100000);
            bool caught = (uint64_t)hi >= HI;
            std::fprintf(stderr, "  AGU audit self-test: R%d outer-stride+0x100000 -> hi=%08lx -> %s\n", r,
                         (unsigned long)(uint32_t)hi, caught ? "LOCATED (audit is live)" : "MISSED (audit DEAD)");
        }
        // ... and a writer with two equal temporal strides, which revisits words.
        Agu fake;
        fake.t_stride[0] = 8;
        fake.t_bound[0]  = 4;
        fake.t_stride[1] = 8;
        fake.t_bound[1]  = 4;
        bool caught      = alias_scan(fake, 1, N_READERS, false);
        std::fprintf(stderr, "  AGU no-alias self-test: equal-stride writer -> %s\n",
                     caught ? "LOCATED (no-alias check is live)" : "MISSED (DEAD)");
    }
}

// Checks that need data, on the first launch with the SUC: osCore GEMM, FP32 datapath (MEMSIM_DATAPATH), safe-to-start
// sweep, BC delivery.
void SimWorld::verify_datapath() {
    const int Mu = 16, Nu = 24, CONV = 4;
    int M = cfg_.seqLen, K = cfg_.dModel, N = cfg_.dInner;  // dInner of the tile
    if (M % Mu || N % Nu || !ports_[0].enabled || !ports_[14].enabled) {
        return;
    }                                            // no osCore GEMM in this launch
    uint32_t Abase = (uint32_t)ports_[0].base;   // R0 oscore_in
    uint32_t Bbase = (uint32_t)ports_[1].base;   // R1 oscore_weight
    uint32_t Zbase = (uint32_t)ports_[14].base;  // W0 z output

    auto flatA = [&](int m, int k) -> uint32_t {  // flattenA
        return (uint32_t)((m / Mu) * (K * Mu) + k * Mu + (m % Mu));
    };
    auto convfmt = [&](int m, int n) -> uint32_t {  // ConvFormat
        int l2 = m / Mu, l1 = m % Mu, d3 = n / Nu, rem = n % Nu, d2 = rem / CONV, c = rem % CONV;
        return (uint32_t)(((((d3) * (M / Mu) + l2) * (Nu / CONV) + d2) * Mu + l1) * CONV + c);
    };

    auto rd8 = [&](uint32_t a) { return (int)(int8_t)mem->ld8(a); };

    // (1) R0 reads in flattenA order.
    const Agu& r0 = ports_[0];
    bool r0_ok = r0.t_stride[0] == Mu && r0.t_stride[1] == K * Mu && (r0.s_stride[0] == 0 || r0.s_stride[0] * 2 == Mu);

    // (2) W0 writes contiguously.
    bool w0_ok = ports_[14].t_stride[0] == 8;

    // (3) Integer GEMM: write z = A.B in ConvFormat, read it back and compare. As a self-test, a permuted gather of A
    // has to change the result.
    auto gemm = [&](int m, int n, bool scramble) {
        int acc = 0;
        for (int k = 0; k < K; k++) {
            int b = rd8(Bbase + (uint32_t)(k * N + n));
            acc += rd8(Abase + (scramble ? flatA(k % M, (m * 7 + k) % K) : flatA(m, k))) * b;
        }
        return acc & 0xff;
    };
    int rt_checked = 0, rt_bad = 0;                        // mismatches after the round trip
    int fault_bad = 0;                                     // mismatches of the self-test
    int first_rt[8][3], first_ft[8][3], nrt = 0, nft = 0;  // {flat_idx, got, expected}
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int ref = gemm(m, n, false);
            mem->st8(Zbase + convfmt(m, n), (uint8_t)ref);  // write
            int got = rd8(Zbase + convfmt(m, n)) & 0xff;    // read back
            rt_checked++;
            if (got != ref) {
                if (nrt < 8) {
                    first_rt[nrt][0] = m * N + n;
                    first_rt[nrt][1] = got;
                    first_rt[nrt][2] = ref;
                    nrt++;
                }
                rt_bad++;
            }
            if (gemm(m, n, true) != ref) {  // self-test
                if (nft < 8) {
                    first_ft[nft][0] = m * N + n;
                    first_ft[nft][1] = gemm(m, n, true);
                    first_ft[nft][2] = ref;
                    nft++;
                }
                fault_bad++;
            }
        }
    bool discriminates = fault_bad > 0;

    // R10 has to read a buffer that W0 wrote in this launch or the previous one.
    bool pc_ok = !ports_[10].enabled || (ports_[10].base == ports_[14].base) || (ports_[10].base == prev_w0_base_);

    bool gemm_ok = r0_ok && w0_ok && rt_bad == 0 && discriminates && pc_ok;
    layout_pass_ = layout_pass_ && gemm_ok;
    std::fprintf(stderr,
                 "Layout check (osCore GEMM, M=%d K=%d N=%d): R0 flattenA=%s  W0 ConvFormat=%s  "
                 "producer->consumer(W0->R10)=%s\n"
                 "  round-trip: %d/%d correct, %d mismatch%s\n"
                 "  layout-fault self-test: %d/%d values corrupted by a permuted A-gather (check is %s). %s\n",
                 M, K, N, r0_ok ? "PASS" : "FAIL", w0_ok ? "PASS" : "FAIL", pc_ok ? "PASS" : "FAIL",
                 rt_checked - rt_bad, rt_checked, rt_bad, rt_bad ? "" : " (clean)", fault_bad, rt_checked,
                 discriminates ? "live" : "DEAD (no-op!)", gemm_ok ? "LAYOUT PASS" : "LAYOUT FAIL");
    for (int i = 0; i < nrt; i++)
        std::fprintf(stderr, "    round-trip mismatch @ idx %d: got %d, expected %d\n", first_rt[i][0], first_rt[i][1],
                     first_rt[i][2]);
    if (std::getenv("MEMSIM_ACC"))
        for (int i = 0; i < nft; i++)
            std::fprintf(stderr, "    [fault] idx %d (m=%d,n=%d): permuted=%d vs correct=%d\n", first_ft[i][0],
                         first_ft[i][0] / N, first_ft[i][0] % N, first_ft[i][1], first_ft[i][2]);

    // FP32 osCore GEMM against the reference, un-tiled layouts only.
    if (std::getenv("MEMSIM_DATAPATH") && golden_z_) {
        auto rdf = [&](uint32_t a) { return fp8_alt_to_f32((uint8_t)mem->ld8(a)); };
        std::vector<double> model, gold;
        // flattenB
        auto flatB_os = [&](int k, int n) { return (uint32_t)(((n / 24) * K + k) * 24 + (n % 24)); };
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                float acc = 0.f;
                for (int k = 0; k < K; k++) acc += rdf(Abase + flatA(m, k)) * rdf(Bbase + flatB_os(k, n));
                model.push_back(acc);
                gold.push_back(rdf(golden_z_ + convfmt(m, n)));
            }
        std::vector<double> ratios;
        for (size_t i = 0; i < gold.size(); i++)
            if (std::fabs(gold[i]) > 1e-3) ratios.push_back(model[i] / gold[i]);
        double scale = 1.0;
        if (!ratios.empty()) {
            std::sort(ratios.begin(), ratios.end());
            scale = ratios[ratios.size() / 2];
        }
        const double TOL = 0.30;    // relative
        const double ABS = 0.0625;  // absolute
        int bad = 0, nfm = 0, fm[8];
        for (size_t i = 0; i < gold.size(); i++) {
            double ref = scale * gold[i], diff = std::fabs(model[i] - ref);
            if (diff > ABS && diff / (std::fabs(ref) + 1e-3) > TOL) {
                if (nfm < 8) fm[nfm++] = (int)i;
                bad++;
            }
        }
        bool z_ok    = bad <= (int)(0.05 * gold.size());  // tolerate a few roundings
        layout_pass_ = layout_pass_ && z_ok;
        std::fprintf(stderr, "FP32 osCore vs golden (tile0, %dx%d): requant scale=%.4g, %d/%zu within %.0f%% -> %s\n",
                     M, N, scale, (int)gold.size() - bad, gold.size(), TOL * 100, z_ok ? "MATCH" : "MISMATCH");
        for (int i = 0; i < nfm; i++)
            std::fprintf(stderr, "    z mismatch @ (m=%d,n=%d): model=%.3f scale*golden=%.3f\n", fm[i] / N, fm[i] % N,
                         model[fm[i]], scale * gold[fm[i]]);
    }

    // FP32 isCore GEMM against the reference, with the reference of y as input.
    if (std::getenv("MEMSIM_DATAPATH") && golden_isc_ && golden_y_ && cfg_.seqLen % 16 == 0 && cfg_.dInner % 24 == 0) {
        const int KU = 24;                                            // dInnerUnroll
        int isM = cfg_.seqLen, isK = cfg_.dInner, isN = cfg_.dFinal;
        uint32_t Wb = (uint32_t)ports_[12].base;
        auto rdf    = [&](uint32_t a) { return fp8_alt_to_f32((uint8_t)mem->ld8(a)); };
        auto convA  = [&](int m, int k) {  // ConvFormat
            int l2 = m / Mu, l1 = m % Mu, d3 = k / KU, rem = k % KU, d2 = rem / CONV, c = rem % CONV;
            return (uint32_t)(((((d3) * (isM / Mu) + l2) * (KU / CONV) + d2) * Mu + l1) * CONV + c);
        };
        auto flatB  = [&](int k, int o) { return (uint32_t)(((k / KU) * isN + o) * KU + (k % KU)); };
        auto flatCD = [&](int m, int o) { return (uint32_t)(((m / Mu) * isN + o) * Mu + (m % Mu)); };
        std::vector<double> model, gold;
        for (int m = 0; m < isM; m++)
            for (int o = 0; o < isN; o++) {
                float acc = 0.f;
                for (int k = 0; k < isK; k++) acc += rdf(golden_y_ + convA(m, k)) * rdf(Wb + flatB(k, o));
                model.push_back(acc);
                gold.push_back(rdf(golden_isc_ + flatCD(m, o)));
            }
        layout_pass_ = layout_pass_ && cmp_fp32_golden(model, gold, "isCore (out GEMM)", isN, 0.30, 0.0625, 0.05);
    }

    // FP32 scan against the reference:
    //   dsp = softplus(dt * W^T + bias)
    //   h[d][n] = h[d][n] * exp(A[d][n] * dsp) + B * dsp * x,   y = silu(z) * (sum_n h * C + x * D)
    if (std::getenv("MEMSIM_DATAPATH") && golden_y_ && golden_z_ && golden_dtbc_ && golden_sucx_ && dState_ &&
        cfg_.seqLen % 16 == 0 && cfg_.dInner % 24 == 0) {
        const int Lq = cfg_.seqLen, Din = cfg_.dInner, dtR = cfg_.dtRank, dS = (int)dState_;
        const int XP = (int)xProjDim_, KU = 24;
        const int Ku = (int)dtRankUnroll_, convU = 4, dConv = 4, nTilesRow = dtR / (int)dtRankUnroll_;
        const int paddedMat = 128 + (int)bc_pad_ * 8;
        // dt_BC and x are outputs of Phase 1: take the reference.
        uint32_t dtbc = golden_dtbc_, Ab = (uint32_t)ports_[6].base;
        uint32_t Db = (uint32_t)ports_[8].base, xb = golden_sucx_;
        uint32_t w1 = (uint32_t)ports_[3].base, w2 = (uint32_t)ports_[5].base, bb = (uint32_t)ports_[4].base;
        auto rdf   = [&](uint32_t a) { return (double)fp8_alt_to_f32((uint8_t)mem->ld8(a)); };
        auto dtbcB = [&](int m, int col) {  // byte of xProj[m][col] in dt_BC
            int flat = ((m / Mu) * XP + col) * Mu + (m % Mu), t = flat / 16, w = flat % 16;
            return (uint32_t)((t / 8) * paddedMat + (w / 2) * 16 + (w % 2) * 8 + (t % 8));
        };
        auto dtAt = [&](int m, int r) { return rdf(dtbc + dtbcB(m, r)); };
        auto BAt  = [&](int m, int n) { return rdf(dtbc + dtbcB(m, dtR + (n / 16) * 32 + (n % 16))); };
        auto CAt  = [&](int m, int n) { return rdf(dtbc + dtbcB(m, dtR + (n / 16) * 32 + 16 + (n % 16))); };
        auto cvx  = [&](uint32_t base, int m, int d) {  // ConvFormat
            int l2 = m / Mu, l1 = m % Mu, d3 = d / KU, rem = d % KU, d2 = rem / CONV, c = rem % CONV;
            return rdf(base + (uint32_t)(((((d3) * (Lq / Mu) + l2) * (KU / CONV) + d2) * Mu + l1) * CONV + c));
        };
        auto WAt = [&](int R, int d) {  // split delta weight
            int i = R / Ku, r = R % Ku, j = d / convU, conv = d % convU;
            return r < dConv ? rdf(w1 + ((j * nTilesRow + i) * convU + conv) * dConv + r)
                             : rdf(w2 + ((j * nTilesRow + i) * convU + conv) * (Ku - dConv) + (r - dConv));
        };
        auto softplus = [](double x) { return x > 20 ? x : std::log1p(std::exp(x)); };
        auto silu     = [](double x) { return x / (1.0 + std::exp(-x)); };
        std::vector<double> h((size_t)Din * dS, 0.0), model, gold;
        std::vector<double> dsp((size_t)Lq * Din);
        for (int i = 0; i < Lq; i++)
            for (int d = 0; d < Din; d++) {
                double acc = rdf(bb + d);
                for (int R = 0; R < dtR; R++) acc += dtAt(i, R) * WAt(R, d);
                dsp[(size_t)i * Din + d] = softplus(acc);
            }
        for (int i = 0; i < Lq; i++)
            for (int d = 0; d < Din; d++) {
                double dd = dsp[(size_t)i * Din + d], xid = cvx(xb, i, d), hC = 0;
                for (int n = 0; n < dS; n++) {
                    double hv = h[(size_t)d * dS + n] * std::exp(rdf(Ab + d * dS + n) * dd) + (BAt(i, n) * dd) * xid;
                    h[(size_t)d * dS + n] = hv;
                    hC += hv * CAt(i, n);
                }
                double zid = cvx(golden_z_, i, d);  // gate
                model.push_back(silu(zid) * (xid * rdf(Db + d) + hC));
                gold.push_back(cvx(golden_y_, i, d));
            }
        layout_pass_ = layout_pass_ && cmp_fp32_golden(model, gold, "SUC (scan)", Din, 0.40, 0.125, 0.10);
    }

    // Safe-to-start sweep: the smallest start counts for which no word is read before its producer has written it.
    if (phase2_) {
        long sw_cyc = (((cfg_.mode >> 10) & 0x3) == 2 && dtRankUnroll_ && cfg_.dtRank)
                          ? (long)((uint64_t)cfg_.seqLen * cfg_.dInner * cfg_.dtRank / (4u * dtRankUnroll_))
                          : 0;
        bool en_osCore = (cfg_.mode >> 21) & 1;
        bool en_isCore = (cfg_.mode >> 19) & 1;
        // One run of the engine with fixed start counts.
        long r10_total = (long)(cfg_.seqLen / 16) * (cfg_.dInner >= 24 ? cfg_.dInner / 24 : 0);
        long r11_total = (long)cfg_.seqLen * cfg_.dInner;
        struct SR { long z, y; };
        auto run = [&](long r10c, long r11c) -> SR {
            AccelEngine eng;
            eng.configure(ports_, cfg_, r10c, r11c, sw_cyc);
            if (!eng.active()) return {-1, -1};
            long guard = 0;
            while (eng.step() && ++guard < 500000000) {}
            return {eng.result().stale_z, eng.result().stale_y};
        };
        if (en_osCore && r10_total > 0 && r11_total > 0) {
            long min_r10 = r10_total, lo = 1, hi = r10_total;   // R10, with the isCore held back
            while (lo <= hi) { long mid = lo + (hi - lo) / 2;
                if (run(mid, r11_total).z == 0) { min_r10 = mid; hi = mid - 1; } else lo = mid + 1; }
            long min_r11 = r11_total;                            // R11, with the SUC at its safe start
            if (en_isCore) { lo = 1; hi = r11_total;
                while (lo <= hi) { long mid = lo + (hi - lo) / 2;
                    if (run(min_r10, mid).y == 0) { min_r11 = mid; hi = mid - 1; } else lo = mid + 1; } }
            SR app = run(r10_start_cnt_ ? (long)r10_start_cnt_ : r10_total,
                         r11_start_cnt_ ? (long)r11_start_cnt_ : r11_total);
            s2s_total_r10_ = r10_total; s2s_total_r11_ = r11_total;
            s2s_opt_r10_ = min_r10; s2s_opt_r11_ = min_r11;
            std::fprintf(stderr,
                         "safe-to-start (cycle-accurate engine): R10 (z) optimal=%ld/%ld | R11 (y) optimal=%ld/%ld | "
                         "at app(r10=%u,r11=%u) stale_z=%ld stale_y=%ld%s\n",
                         min_r10, r10_total, min_r11, r11_total, r10_start_cnt_, r11_start_cnt_,
                         app.z, app.y, (app.z > 0 || app.y > 0) ? "  <-- UNSAFE (reads uncommitted data)" : "");
            // Unsafe start counts of the app fail the run.
            if (app.z > 0 || app.y > 0) layout_pass_ = false;

            // Sweep curves for the timeline, once per run.
            if (s2s_sweep_r10_.empty()) {
                long step10 = std::max(1L, r10_total / 100);
                for (long r = 0; r <= r10_total; r += step10)
                    s2s_sweep_r10_.push_back({r, run(r, r11_total).z});
                if (en_isCore) {
                    long step11 = std::max(1L, r11_total / 100);
                    for (long r = 0; r <= r11_total; r += step11)
                        s2s_sweep_r11_.push_back({r, run(min_r10, r).y});
                }
            }
        }
    }

    // BC delivery
    if (ports_[7].enabled) {
        SucBistResult b = cyc_suc_bist(ports_[7], cfg_.seqLen, cfg_.dInner);
        bool bist_ok    = b.clean_complete && b.clean_poison_free && b.fault_detected;
        layout_pass_    = layout_pass_ && bist_ok;
        std::fprintf(stderr,
                     "BIST (SUC dt_BC delivery, %ld groups): complete=%s  delay-respect=%s "
                     "(%d/%ld un-landed reads)  too-short-delay caught=%s (%d un-landed reads). %s\n",
                     b.groups, b.clean_complete ? "PASS" : "FAIL", b.clean_poison_free ? "PASS" : "FAIL",
                     b.clean_poison_count, b.groups, b.fault_detected ? "YES" : "NO", b.fault_poison_count,
                     bist_ok ? "BIST PASS" : "BIST FAIL");
        if (b.n_idx) {
            std::fprintf(stderr, "  %s un-landed at BC-group indices:",
                         b.clean_poison_count ? "[BUG] clean run" : "[fault self-test]");
            for (int i = 0; i < b.n_idx; i++) std::fprintf(stderr, " %d", b.first_idx[i]);
            std::fprintf(stderr, "%s\n", b.fault_poison_count > b.n_idx ? " ..." : "");
        }
    }
}

// Step the engine up to cycle `t`; collects the results when the launch is done.
void SimWorld::advance_to(uint64_t t) {
    if (!engine_active_ || t <= accel_start_) return;
    uint64_t target_rel = t - accel_start_;
    while (engine_.active() && engine_.cyc() < target_rel) engine_.step();
    if (!engine_.active()) {
        engine_active_ = false;
        const auto& r = engine_.result();
        accel_end_ = accel_start_ + r.busy;
        // The performance counter does not run during SIMD.
        bool is_simd = !(((cfg_.mode >> 21) & 1) || ((cfg_.mode >> 20) & 1) || ((cfg_.mode >> 19) & 1));
        perf_      = is_simd ? 0u : (uint32_t)r.busy;
        // Timeline: the window of every stage and its conflict-free cycles.
        if (trace_on_) {
            long M_i = cfg_.seqLen / 16, osN = (cfg_.dInner >= 24) ? cfg_.dInner / 24 : 0;
            bool en_os = (cfg_.mode >> 21) & 1, en_isc = (cfg_.mode >> 19) & 1;
            uint64_t osc_id = (uint64_t)M_i * osN * cfg_.dModel;
            uint64_t suc_id = (uint64_t)cfg_.seqLen * cfg_.dInner;
            uint64_t isc_id = (uint64_t)M_i * cfg_.dFinal * osN;
            if (phase2_) {
                if (en_os) rec(TR_OSCORE, accel_start_, accel_start_ + r.osc_end, osc_id);
                rec(TR_SUC, accel_start_ + r.suc_start, accel_start_ + r.suc_end, suc_id);
                if (en_isc) rec(TR_ISCORE, accel_start_ + r.isc_start, accel_start_ + r.isc_end, isc_id);
                if (r.sw_end > r.sw_start) rec(TR_SWITCHCORE, accel_start_ + r.sw_start, accel_start_ + r.sw_end, suc_id);
            } else {  // the stages run together
                if (en_os) rec(TR_OSCORE, accel_start_, accel_end_, osc_id);
                if (((cfg_.mode >> 10) & 0x3) == 1) rec(TR_SWITCHCORE, accel_start_, accel_end_, suc_id / 4);
                if (en_isc) rec(TR_ISCORE, accel_start_, accel_end_, isc_id);
            }
            // TCDM accesses
            uint64_t tcdm_words = 0;
            for (int p = 0; p < N_PORTS; p++) {
                if (!ports_[p].enabled) continue;
                uint64_t steps = 1;
                for (int d = 0; d < 4; d++) steps *= ports_[p].t_bound[d] ? (uint64_t)ports_[p].t_bound[d] : 1;
                tcdm_words += steps * PORT_NCH[p];
            }
            rec(TR_TCDM, accel_start_, accel_end_, tcdm_words);
        }
        append_fifo(engine_.result().fifo, accel_start_);
        if (std::getenv("MEMSIM_ENGDBG")) {
            const auto& rr = engine_.result();
            std::fprintf(stderr, "  [ENGDONE] busy=%llu osc_end=%lu suc(%lu..%lu) isc(%lu..%lu) | "
                         "suc_span=%d isc_tail=%d\n",
                         (unsigned long long)rr.busy, rr.osc_end, rr.suc_start, rr.suc_end, rr.isc_start, rr.isc_end,
                         (int)rr.suc_end - (int)rr.suc_start, (int)rr.isc_end - (int)rr.suc_end);
            if (!rr.r10_fire.empty()) {
                size_t n = rr.r10_fire.size();
                std::fprintf(stderr, "  [R10FIRE] n=%zu  t0=%u t1=%u t8=%u t9=%u tlast=%u | d(0->1)=%d d(8->9)=%d d(last2)=%d\n",
                             n, rr.r10_fire[0], n>1?rr.r10_fire[1]:0, n>8?rr.r10_fire[8]:0, n>9?rr.r10_fire[9]:0,
                             rr.r10_fire[n-1], n>1?(int)rr.r10_fire[1]-(int)rr.r10_fire[0]:0,
                             n>9?(int)rr.r10_fire[9]-(int)rr.r10_fire[8]:0,
                             n>1?(int)rr.r10_fire[n-1]-(int)rr.r10_fire[n-2]:0);
            }
        }
        if (Fabric::h_on) Fabric::hist_dump(phase2_ ? "P2-tile" : "engine");
    }
}

uint64_t SimWorld::next_event_cycle() const {
    uint64_t e = UINT64_MAX;
    // One cycle at a time, so that the other hart can submit DMAs and polls see the live gauges.
    if (engine_active_) return accel_start_ + engine_.cyc() + 1;
    if (accel_end_ > accel_start_) e = accel_end_;  // end of the launch
    if (dma_busy_until_ && dma_busy_until_ < e) e = dma_busy_until_;
    return e;
}
