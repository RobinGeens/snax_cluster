// Copyright 2026 KU Leuven. memsim — entry point: runs an app .elf on the dual-hart interpreter and the
// timing world. Usage: target/snitch_cluster/sim/README.md.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "elf.hpp"
#include "machine.hpp"
#include "sched.hpp"
#include "world.hpp"

int main(int argc, char** argv) {
    const char* elf_path = nullptr;
    std::string timeline_path;          // --timeline <file>
    bool quiet = false, verify = true;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--quiet")
            quiet = true;
        else if (a == "--params" && i + 1 < argc)
            i++;                    // ignored
        else if (a == "--verify") { /* default, accepted for compatibility */
        } else if (a == "--timing-only")
            verify = false;
        else if (a == "--timeline" && i + 1 < argc)
            timeline_path = argv[++i];
        else if (a[0] != '-')
            elf_path = argv[i];
    }
    if (!elf_path) {
        std::fprintf(stderr, "usage: memsim <app.elf> [--params p.hjson] [--quiet]\n");
        return 64;
    }

    Machine m;
    m.quiet          = quiet;
    m.show_app_check = std::getenv("MEMSIM_SHOW_APP_CHECK") != nullptr;
    ElfImage img     = load_elf(elf_path, m.mem);
    if (!img.ok) {
        std::fprintf(stderr, "memsim: ELF load failed: %s\n", img.err.c_str());
        return 65;
    }
    m.tohost   = img.sym("tohost");
    m.fromhost = img.sym("fromhost");
    if (!m.tohost) std::fprintf(stderr, "memsim: warning: no 'tohost' symbol; exit undetectable\n");

    SimWorld world;
    world.mem = &m.mem;
    world.set_verify(verify);
    world.set_trace(!timeline_path.empty());
    // Reference tensors for the FP32 datapath (0 if absent).
    world.set_goldens(img.sym("M2_oscore_expected"), img.sym("M2_suc_expected"), img.sym("M2_iscore_expected"));
    // Shape parameters: uint32 globals in data.h.
    auto symval = [&](const char* n) {
        uint32_t a = img.sym(n);
        return a ? m.mem.ld32(a) : 0u;
    };
    world.set_ssm(symval("dState"), symval("xProjDim"), symval("bc_pad_banks"), symval("dtRankUnroll"));
    world.set_p1out(img.sym("M2_dt_BC"), img.sym("M2_suc_x"));
    // Start counts of the app.
    world.set_s2s(symval("M2_R10_start_cnt"), symval("M2_R11_start_cnt"));
    m.world = &world;

    m.harts.resize(2);
    for (int i = 0; i < 2; i++) {
        m.harts[i].id    = i;
        m.harts[i].pc    = img.entry;
        m.harts[i].state = HartState::Run;
    }

    Scheduler sched(m);
    sched.run();

    // --timeline: one CSV row per active window of an engine.
    if (!timeline_path.empty()) {
        static const char* NAMES[] = {"OSCORE", "ISCORE", "SUC", "SWITCHCORE", "DMA", "TCDM"};
        FILE* f                    = std::fopen(timeline_path.c_str(), "w");
        if (!f) {
            std::fprintf(stderr, "memsim: cannot open timeline file %s\n", timeline_path.c_str());
        } else {
            std::fprintf(f, "engine,start,end,ideal\n");
            for (const auto& s : world.trace())
                std::fprintf(f, "%s,%llu,%llu,%llu\n", NAMES[s.engine], (unsigned long long)s.start,
                             (unsigned long long)s.end, (unsigned long long)s.ideal);
            // Result of the safe-to-start sweep: start = smallest safe start count, end = gauge total.
            if (world.s2s_opt_r10() >= 0)
                std::fprintf(f, "S2S_R10,%ld,%ld,0\n", world.s2s_opt_r10(), world.s2s_total_r10());
            if (world.s2s_opt_r11() >= 0)
                std::fprintf(f, "S2S_R11,%ld,%ld,0\n", world.s2s_opt_r11(), world.s2s_total_r11());
            std::fclose(f);
            std::fprintf(stderr, "memsim: wrote timeline (%zu segments) to %s\n", world.trace().size(),
                         timeline_path.c_str());
        }

        // Files next to the timeline: <timeline>.s2s.csv and <timeline>.fifo.csv.
        std::string base = timeline_path;
        if (base.size() >= 4 && base.compare(base.size() - 4, 4, ".csv") == 0) base.resize(base.size() - 4);

        // Sweep: gate (R10 or R11), start count, stale reads.
        const auto& sw10 = world.s2s_sweep_r10();
        const auto& sw11 = world.s2s_sweep_r11();
        if (!sw10.empty() || !sw11.empty()) {
            std::string s2s_path = base + ".s2s.csv";
            FILE* sf = std::fopen(s2s_path.c_str(), "w");
            if (sf) {
                std::fprintf(sf, "gate,value,stale,optimal,total\n");
                for (const auto& p : sw10)
                    std::fprintf(sf, "R10,%ld,%ld,%ld,%ld\n", p.first, p.second, world.s2s_opt_r10(), world.s2s_total_r10());
                for (const auto& p : sw11)
                    std::fprintf(sf, "R11,%ld,%ld,%ld,%ld\n", p.first, p.second, world.s2s_opt_r11(), world.s2s_total_r11());
                std::fclose(sf);
                std::fprintf(stderr, "memsim: wrote S2S sweep (%zu+%zu points) to %s\n", sw10.size(), sw11.size(), s2s_path.c_str());
            }
        }

        std::string fifo_path = base + ".fifo.csv";
        const auto& ftrace = world.fifo_trace();
        if (!ftrace.empty()) {
            FILE* ff = std::fopen(fifo_path.c_str(), "w");
            if (!ff) {
                std::fprintf(stderr, "memsim: cannot open FIFO file %s\n", fifo_path.c_str());
            } else {
                std::fprintf(ff, "cycle,R0,R1,R2,R3,R4,R5,R6,R7,R8,R9,R10,R11,R12,R13,W0,W1,W2,W3\n");
                for (const auto& s : ftrace) {
                    std::fprintf(ff, "%llu", (unsigned long long)s.first);
                    for (int p = 0; p < 18; p++) std::fprintf(ff, ",%d", (int)s.second[p]);
                    std::fprintf(ff, "\n");
                }
                std::fclose(ff);
                std::fprintf(stderr, "memsim: wrote FIFO occupancy (%zu cycles) to %s%s\n", ftrace.size(),
                             fifo_path.c_str(), world.fifo_capped() ? "  [ROW CAP HIT — trace truncated]" : "");
            }
        }
    }

    if (std::getenv("MEMSIM_DEBUG")) {
        std::fprintf(stderr,
                     "memsim: entry=0x%08x tohost=0x%08x exited=%d code=%d "
                     "h0{pc=0x%08x cyc=%llu} h1{pc=0x%08x cyc=%llu}\n",
                     img.entry, m.tohost, m.exited, m.exit_code, m.harts[0].pc, (unsigned long long)m.harts[0].cycle,
                     m.harts[1].pc, (unsigned long long)m.harts[1].cycle);
    }

    if (std::getenv("MEMSIM_L3_BYTES")) {
        const SimWorld::L3Bytes& b = world.l3_bytes();
        std::fprintf(stderr, "memsim: L3 bytes: read %llu (zero init %llu), write %llu, L3-to-L3 %llu\n",
                     (unsigned long long)b.rd, (unsigned long long)b.rd_zero, (unsigned long long)b.wr,
                     (unsigned long long)b.l3_to_l3);
    }
    if (std::getenv("MEMSIM_TCDM_BYTES")) {
        const SimWorld::TcdmBytes& b = world.tcdm_bytes();
        std::fprintf(stderr, "memsim: TCDM bytes: DMA read %llu, DMA write %llu, idle config %llu\n",
                     (unsigned long long)b.dma_rd, (unsigned long long)b.dma_wr, (unsigned long long)b.idle_cfg);
        for (int u = 0; u < 8; u++) {  // one line per set of enabled cores (osCore, suCore, isCore) that moved data
            uint64_t sum = 0;
            for (int p = 0; p < N_PORTS; p++) sum += b.port[u][p];
            if (!sum) continue;
            std::fprintf(stderr, "memsim: TCDM bytes units %d%d%d, ports R0..R13 W0..W3:", (u >> 2) & 1, (u >> 1) & 1,
                         u & 1);
            for (int p = 0; p < N_PORTS; p++) std::fprintf(stderr, " %llu", (unsigned long long)b.port[u][p]);
            std::fprintf(stderr, "\n");
        }
    }

    // Same last lines as tb_bin.sv, for batch_run_report.py.
    if (!m.exited) {
        std::fprintf(stderr, "memsim: program did not signal exit (deadlock=%d)\n", sched.deadlocked);
        std::printf("[FAILURE] Finished with exit code %2d\n", 1);
        return 1;
    }
    // The verdict is that of the checks of the model, not of the app.
    bool ok = verify ? world.layout_ok() : true;
    if (verify)
        std::fprintf(stderr,
                     "AGU layout audit: %u located error(s) over %d invocation(s) "
                     "(bounds + producer->consumer + writer no-alias)\n",
                     world.n_layout_errs(), world.layout_invocations());
    if (!verify)
        std::printf(
            "Note: LAYOUT/BIST check skipped (--timing-only); the app's FP "
            "check_result is not evaluated by the model either.\n");
    if (ok) {
        std::printf("[SUCCESS] Program finished successfully\n");
        std::printf("Errors: 0, Warnings: 0\n");
        return 0;
    }
    std::printf("[FAILURE] Finished with exit code %2d\n", 1);
    return 1;
}
