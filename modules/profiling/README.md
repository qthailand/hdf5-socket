# Advanced profiling (NVIDIA Nsight Systems + NVTX)

Optional. Normal operation never imports `nvtx`, never needs Nsight Systems, and with profiling
off every instrumented point costs one flag test. Works on the CPU-only development PC (the
switches just stay off).

## On the GPU machine (Jetson)

```bash
pip install nvtx            # optional: without it CuPy's cupy.cuda.nvtx is used
tools/nsys_capture.sh       # GUI under nsys, HSI_NVTX=1, reports in ./profiles
```

1. Start the camera stream, wait until the latency figures are what you want to study.
2. Diagnostics → Advanced Profiling → set *Capture duration* → **Start Capture**.
   (`cudaProfilerStart` now, `cudaProfilerStop` after the duration; one `.nsys-rep` per capture.)
3. **Export Report** writes CSV summaries next to the newest report with `nsys stats`
   (`nvtx_pushpop_sum`, `cuda_gpu_kern_sum`, `cuda_api_sum`, `cuda_gpu_mem_time_sum`, `osrt_sum`).
4. Copy `profiles/hsi_<pid>*.nsys-rep` (+ CSVs) back for analysis; open in Nsight Systems GUI.

Whole-run capture instead: `NSYS_MODE=whole NSYS_DELAY=10 NSYS_DURATION=60 tools/nsys_capture.sh`.

## Switches (Diagnostics page)

| Switch | Effect |
|---|---|
| NVTX instrumentation | ranges below on/off at run time (`HSI_NVTX=1` turns it on at start). Switch it on **before Start** so the camera process (separate process) gets it too. |
| Detailed stage timing | CUDA-event stage times on every line instead of every 64th. Adds a sync per line: for reading the stage bars, not for judging latency. |

## Ranges (domain `hsi`)

| Range | Where | Thread / process |
|---|---|---|
| `camera_read` | `read_frame_raw_into` | camera thread (`_live_loop`) or camera process (`camera_process._read_loop`) |
| `ipc_job` | wait for the next job record from the camera process | GUI process, camera thread (`_live_process_loop`) |
| `camera_dispatch` | hand a line to the workers | camera thread |
| `worker_wait` | worker idle on the work queue | worker-k |
| `job wK lLINE sSEQ` | whole job of one worker (worker id, line id, sequence) | worker-k |
| `gpu_preprocess` › `gpu_upload`, `gpu_dark`, `gpu_hot_pixel`, `gpu_smile`, `gpu_bin`, `gpu_download` | CuPy / OpenCV CUDA backend stages | worker-k |
| `flatfield`, `reflectance` | per-line steps | worker-k |
| `model` | classifier / regression (device path: launch only) | worker-k |
| `gpu_download` (`model_download`) | the one download of a device line; waits for the model kernels | worker-k |
| `result_order` › `result_output` | in-order release and accounting of results | aggregator |
| `gui_tick` › `gui_render`, `gui_charts` | GUI timer: belt map, Diagnostics charts | GUI main thread |

Marks: `camera lost N before lLINE`, `overrun lLINE`, `waiting for sSEQ: N results held`
(reorder buffer stalled), `latency X ms lLINE (arrival->done Y ms)` for every line over 100 ms.

Process id and thread id are the rows of the Nsight Systems timeline; the job range carries the
worker and line ids, so one line can be followed camera → worker → aggregator.

## What to look at for the latency question

* `latency … (arrival->done Y ms)` marks: large X with small Y means the time is spent before the
  frame reaches the host (camera timestamp / clock latch, or frames waiting in the GenTL pool),
  not in the GPU pipeline.
* gaps between `camera_read` ranges vs. the line period (8.2 ms at 122 lines/s).
* `osrt` rows: long `sem_wait` / `pthread_mutex_lock` in workers = GIL or queue contention.
* `cuda_api_sum`: `cudaStreamSynchronize` / `cudaMemcpy` counts per line.
