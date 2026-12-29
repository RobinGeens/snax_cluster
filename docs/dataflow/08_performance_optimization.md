# 8. Performance optimization of tiled programs

> [All dataflow pages](README.md)

Software techniques that reduce the Snitch elapsed time (wall clock) of tiled programs that
pipeline DMA transfers with SimbaCore launches.

## 1. CSR preloading during busy-wait

**Problem.** Between two launches the CPU has to write the new base pointers and then assert
START. Each `write_csr` pays the latency of the SNAX offload interface, and the accelerator
idles meanwhile.

**Technique.** After START, de-assert the start signals and write the next launch's streamer
CSRs while the current one computes. The streamers latch their configuration at the rising
edge of START. Later writes only update the register file and take effect at the next START.

```c
_set_streamer_start();              // latch current CSRs, begin compute
_set_simbacore_start();
write_csr(STREAMER_START_CSR, 0);   // de-assert
write_csr(SIMBACORE_START, 0);

write_csr(BASE_PTR_READER_1_LOW, next_tile_ptr);   // updates the register file only
write_csr(BASE_PTR_READER_3_LOW, next_tile_wgt);
...

while (read_csr(SIMBACORE_BUSY));      // poll for completion
while (read_csr(STREAMER_BUSY_CSR));
```

The next launch then only needs its START writes.

**Rules.**

- Base pointers and temporal bounds and strides of the streamers can be preloaded.
- `MODE` and the shape CSRs of SimbaCore cannot. Write them right before START.
- The first launch gets its CSRs from the initial `set_streamer_*()` call.
- Do not preload before a launch whose setup rewrites all CSRs anyway.

## 2. No printf in hot loops

A `printf` formats its arguments on the Snitch and writes a buffer to L3, which is often the
largest single overhead in a tile loop. Print phase messages and the final timing only, and keep
per-tile prints behind `#ifdef VERBOSE`.

## 3. Start and wait sequences

`start_simbacore_and_streamers()` and `wait_simbacore_and_streamer()` handle all streamers,
including the delayed start of R10 and R11. A launch without delayed readers can inline the
sequence and skip the gauge polls and the two `DELAYED_START` clears:

```c
_set_streamer_start();
_set_simbacore_start();
write_csr(STREAMER_START_CSR, 0);
write_csr(SIMBACORE_START, 0);
while (read_csr(SIMBACORE_BUSY));
while (read_csr(STREAMER_BUSY_CSR));
```

**The two START writes must execute back to back.** When the SimbaCore START lands several
cycles after the streamer START, the launch never completes and `STREAMER_BUSY` stays high. An
instruction fetch between the two is enough, which happens when the second write starts a new
32-byte fetch line. `_set_streamer_start()` therefore aligns itself to 8 bytes, which keeps the
pair inside one line.

**Blocking starts.** A start CSR fires on the write, and the write blocks until the unit is idle.
A GEMM launch that follows another launch can therefore be
`streamer start, core start, delayed-R11 start` behind a poll of the core only. A SIMD launch
that starts the core before the streamer has to poll the streamer too.

## 4. DMA / compute overlap

### 4.1 Three-stage pipelined loop

```
iter i:  DMA load(i)  ||  compute(i-1)  ||  DMA spill(i-2)
         ─────────────────────────────────────────────────
                          hw_barrier
```

The DM core and core 0 run their branches in parallel within an iteration, and the hardware
barrier at the end synchronises them. The loop takes `nb_tiles + 2` iterations, two of them to
fill and drain the pipeline. Without a spill it has two stages and `nb_tiles + 1` iterations. The
streamers are configured once with the bounds of a tile, and only the base pointers move.

### 4.2 Ping-pong buffer sizing

Each tiled tensor needs two TCDM slots: the DMA loads into `buf[i % 2]` while the accelerator reads
`buf[(i-1) % 2]`. Slots must be 64-byte aligned, to match the AXI burst width and the bank
granularity of the sparse interconnect.

## 5. Data-array alignment for DMA

The DMA engine needs source and destination addresses aligned to the AXI data width (8 bytes).
An unaligned array causes a `Misaligned Load/Store` fault on the `dmsrc` instruction.
`format_vector` in `datagen_base.py` therefore emits every array in `data.h` with
`__attribute__((aligned(8)))`.

## 6. Byte reorders belong in the streamers

A scalar loop that reorders bytes in TCDM between two launches is far slower than the launches
themselves. Express a reorder in the temporal and spatial strides of the streamer that writes or
reads the buffer, or let the data generator emit the data in the order the next stage reads.
