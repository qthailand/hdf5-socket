# ตรวจ `processing.workers` บน GPU / CPU path + แผน Benchmark (8 ธ.ค. 2026)

ขอบเขต: อ่านโค้ดอย่างเดียว ไม่เปลี่ยน architecture หรือ config ของระบบ เพิ่มเฉพาะเครื่องมือวัด `tools/bench_workers.py`
อ้างอิงโค้ดใน working tree ปัจจุบัน (มี warm-up ตอนสลับโมเดลที่ยังไม่ commit ใน `pipeline.py`)

## 1. `processing.workers` ใช้อย่างไร

ค่าเดียวใช้กับทุก backend (`sim_config.py:152`, ค่าในไฟล์ = 4) แต่ละ worker คือ Python thread หนึ่งตัว (`pipeline.py:611`) ที่ทำทั้งบรรทัดตั้งแต่ต้นจนจบ แล้วส่งผลให้ aggregator เรียงตาม seq

| ขั้น | GPU path (`_device_job`) | CPU path (`_host_job`) |
|---|---|---|
| รับงาน | `_work.get()` (คิวเดียว ทุก worker แย่งกัน) | เหมือนกัน |
| preprocessing | CuPy: dark → hot → smile → bin (RawKernel 4 ตัว) อ่าน frame จาก ring | `cpu_fused` numba (dark/hot/smile/bin) |
| flat-field / reflectance | `DeviceSteps` บน GPU | numpy |
| spatial bin 2×2 | `bin_2x2(cp)` | `bin_2x2(np)` |
| model | `predict_device` → belt/background → `cp.concatenate` → `.get()` (sync จุดเดียว) | numba kernel ของโมเดล |
| regression | `CupyEngine.predict` `.get()` + background `.get()` + intensity `.get()` = 3 sync/บรรทัด | numba `_regress_line` |
| หลัง model | `np.repeat` (bin 2), `line_stats` (regression), copy raw frame 2.6 MB ที่ 30 Hz, คืน slot, `_results.put` | เหมือนกัน + intensity mean, spectrum copy |

GPU path จะถอยไป CPU path ต่อบรรทัดเมื่อ: เปิด calibration capture, model/background ไม่ได้อยู่บน CUDA, regression มี indices/L2/resampled binding (`pipeline.py:1725-1735`, `inference_engine.py:2386`)

ส่วนที่ขึ้นกับจำนวน workers: thread, profiler, runtime, regression runtime, DeviceSteps (`pipeline.py:507-508, 578, 586`), การรอ worker พร้อมทุกตัวก่อนเริ่มกล้อง และการสลับโมเดลที่ต้องให้ **ทุก** worker warm-up ก่อน (`pipeline.py:1968`)

## 2. `processing.numba_threads`

- ตั้งด้วย `numba.set_num_threads()` ใน `_new_runtime` (`pipeline.py:1853-1856`) ค่าเป็น **ต่อ thread** จึงได้ `workers × numba_threads` = 4 × 6 = **24 threads** บน Orin AGX ที่มี 12 core
- มีผลกับทุก numba parallel kernel ที่ worker นั้นเรียก: `cpu_fused` preprocessing (`fused_cpu.py:35, 65`) และ CPU kernel ของโมเดล (MLC/SVM/XGB/CatBoost/MLP, `inference_engine.py:54-490`)
- GPU path: ต่อบรรทัดไม่เรียก numba เลย ค่านี้จึงมีผลแค่ตอน warm-up และตอนบรรทัดถอยไป CPU path
- ตั้งเฉพาะเมื่อ input เป็น raw (มี preprocessing runtime) ถ้าเป็น `None` worker ละใช้ทุก core
- หลาย worker เรียก parallel kernel พร้อมกันได้เฉพาะ threading layer `omp`/`tbb` (`workqueue` ไม่ thread-safe) บน PC ได้ `omp` บน Jetson ให้ดูคอลัมน์ `numba_threading_layer` ในผล benchmark
- ข้อสังเกตจาก smoke test บน PC: ที่ 60 lines/s และ workers = 1 process ใช้ ~23 core เกือบทั้งหมดเป็น numba/OpenMP thread ที่ spin รอ ไม่ใช่งานจริง บน Jetson อาจแย่ง CPU จาก process กล้อง ต้องดูคอลัมน์ `cpu_other_threads_pct`

## 3. CPU operations ใน worker และการปล่อย GIL

| งาน | GIL |
|---|---|
| CuPy op ทุกตัว (เตรียม argument, สร้าง ndarray, จอง memory pool) | **ถือ** ส่วน Python ราว 10–30 µs ต่อ op |
| CUDA API ใน CuPy (launch, memcpy, `.get()` ตอนรอ sync) | ปล่อย และต้องแย่งกลับทุกครั้ง |
| `cpu_fused` preprocessing (`@njit(parallel=True)` **ไม่มี** `nogil`) | **ถือตลอด kernel** worker หลายตัวจึงทำ preprocessing บน CPU พร้อมกันไม่ได้ |
| `binning.py` `_bin_average_uint16_numba` (CPU backend `cpu`) | ถือ (ไม่มี `nogil`) |
| numba kernel ของโมเดลและ regression (`nogil=True`) | ปล่อย |
| numpy (divide, mean, repeat, copy 2.6 MB) | ปล่อยเฉพาะ inner loop ส่วน dispatch ถือ |
| `_effective`, profiler `_record` (มี lock), NVTX, `_results.put`, `_free.put` (process reader = IPC) | ถือ |

การปล่อย GIL ไม่ได้ช่วยเสมอไป: ทุกครั้งที่ปล่อยแล้วจะเอาคืน ต้องรอ thread ที่ถืออยู่ ถ้าเป็น thread ที่รัน Python (GUI, worker อื่น) อาจรอถึง switch interval 5 ms
CuPy CatBoost มีราว 31 launch ต่อบรรทัด จึงมีจุดรอแบบนี้ราว 31 จุดต่อบรรทัด nsys วัดได้ว่ารอ GIL 14.6 ms จาก model 20.7 ms

## 4. สิ่งที่แยกต่อ worker และสิ่งที่ใช้ร่วมกัน

| ทรัพยากร | แยก / ร่วม | หมายเหตุ |
|---|---|---|
| CUDA context | **ร่วม** | primary context เดียวต่อ process คอมเมนต์ในโค้ดที่บอกว่า "context ต่อ thread" ไม่ถูก |
| CUDA stream (CuPy) | **ร่วม** | legacy default stream ทุก worker; `.get()` ต้องรอ kernel ของ worker อื่นด้วย |
| CUDA stream (OpenCV) | แยก | `cv2.cuda_Stream` ต่อ runtime (`opencv_cuda.py:48`, regression `regression_engines.py:366`) |
| Preprocessing runtime + RawKernel 4 ตัว | แยก | แต่ละ worker โหลด module เอง (nsys: `cuModuleLoadData` 5 ครั้งต่อ worker) |
| GPU buffer ของ preprocessing | แยก | `_input/_work/_output` (ขนาด frame) + `_binned` + ตาราง dark/hot/smile ราว 10 MB ต่อ worker |
| DeviceSteps (flat/reflectance constants) | แยก | |
| Classifier + CUDA engine (`_CupyLine`) + น้ำหนักบน GPU | **ร่วม** | object เดียวใน `job.model`; ถ้า GPU ล้มใน worker ใดตัวหนึ่ง ทุก worker จะย้ายไป CPU |
| Regression runtime (CupyEngine/OpenCV) | แยก | น้ำหนักบน GPU คนละชุด |
| BackgroundMask | ร่วม (อ่านอย่างเดียว) | |
| CuPy memory pool | ร่วม | ตัวแปรชั่วคราวของโมเดลจองจาก pool เดียว (thread-safe) |
| Frame ring (mapped) | ร่วม | ต้องเช็ค `ring` ในผล: nsys พบว่ายัง upload 2.6 MB ทุกบรรทัด |
| numba thread count | แยก (thread-local) | |

## 5. workers = 1 ยังได้ GPU parallelism เต็มหรือไม่

**ได้** ความขนานของ GPU อยู่ภายใน kernel (grid ตามขนาด frame/line เช่น remap ราว 5,000 block บน 16 SM) ไม่ได้มาจากจำนวน worker
และตอนนี้ทุก worker อยู่บน stream เดียวกัน kernel ของ worker ต่าง ๆ จึงไม่เคยรันซ้อนกันอยู่แล้ว (nsys: ไม่มี op ซ้อนกันเลย)

สิ่งที่ workers = 1 เสียไปจริง:
- GPU ว่างช่วงที่ worker ทำงาน CPU หลัง `.get()` (post-processing, รับงานถัดไป) ซึ่งหลาย worker ช่วยเติมช่องนี้ได้
- kernel ของโมเดลที่เล็ก (1,024 pixel) ใช้ GPU ไม่เต็ม แต่หลาย worker บน stream เดียวก็ไม่ได้ช่วยเรื่องนี้
- **สลับโมเดล:** worker ตัวเดียวต้อง warm-up เองระหว่างที่ไม่มีใครประมวลผล บรรทัดจะค้างเท่ากับเวลา warm-up × line rate (ต้องน้อยกว่า 256 buffers คือ < 2.1 s ที่ 122 lines/s หรือ < 0.52 s ที่ 492 lines/s) เป็นความเสี่ยงหลักของ workers = 1 ซึ่ง benchmark วัดด้วย `--switch-model`

## 6. ผลของจำนวน workers (คาดการณ์จากโค้ดและ nsys ต้องยืนยันด้วย benchmark)

| ด้าน | เพิ่ม workers แล้ว |
|---|---|
| GIL contention | เพิ่มขึ้น: worker ทุกตัวแย่ง GIL ทุกครั้งที่เรียก CuPy; nsys พบว่า 1 และ 4 worker ได้ราว 130/s เท่ากัน แต่เวลาต่อบรรทัดยาวขึ้น |
| GPU load | เพิ่มเล็กน้อย (เติมช่องว่างระหว่างบรรทัด) แต่ไม่ได้รันซ้อนกันเพราะใช้ stream เดียว |
| CPU path | ส่วน model (nogil) ขนานได้ แต่ preprocessing `cpu_fused` ทำทีละตัวเพราะถือ GIL; มี thread เกิน core เมื่อ workers × numba_threads > 12 |
| Memory | ราว +10 MB ต่อ worker บน GPU + ตัวแปรชั่วคราวของบรรทัดที่กำลังทำ (CatBoost ราว 4 MB) ไม่มีนัยสำคัญบน 64 GB |
| Warm-up ตอนเริ่ม | ทุก worker warm พร้อมกัน แต่โหลด module ผ่าน driver mutex ทีละตัว จึงใช้เวลาเพิ่มขึ้นตามจำนวน |
| Warm-up ตอนสลับโมเดล | warm ทีละ worker (`_warm_lock`) แล้วรอให้ครบทุกตัว ใช้เวลาราว N × เวลาต่อตัว แต่ worker ที่เหลือยังทำงานต่อด้วยโมเดลเดิม |
| Latency | queue wait ลดลง แต่เวลา work ต่อบรรทัดเพิ่มขึ้น (รอ GIL และรอ stream) |

## 7. Benchmark บน Jetson (`tools/bench_workers.py`)

แต่ละ run เป็น child process ใหม่ สร้าง pipeline แบบเดียวกับ app จาก `simulation.json` เปลี่ยนแค่ workers, model, backend และ line rate
ใช้ file playback (`source.kind=file`) เพราะกล้องจริงกำหนด rate ไม่ได้ ส่วน CPU/GPU load วัดจาก process แม่ผ่าน `/proc` และ sysfs จึงไม่แย่ง GIL ของตัวที่วัด

ต่อ (model, backend, workers):
1. **capacity**: `fps=0, overrun=block` วัดว่าทำได้สูงสุดกี่ lines/s
2. **sustain** ที่ 122 / 250 / 492 และ 0.9 × capacity (`overrun=drop`): ผ่านเมื่อ lost = 0, processed ≥ 98 %, buffers ไม่โต และ p99 ≤ 250 ms
   ค่า *sustainable throughput* = rate สูงสุดที่ผ่าน

ค่าที่วัดได้: processed lines/s, lost, latency p50/p95/p99/max (แยก queue/work/after), backlog, buffers, GPU load (sysfs `load`), CPU ทั้งเครื่อง, CPU ของ process (core) และของแต่ละ thread, GIL probe (sleep 2 ms ตื่นช้าไปเท่าไร), warm-up, เวลาสลับโมเดล, RSS, CuPy pool

Backend presets: `gpu` (cupy_cuda + โมเดล CUDA), `gpu_pre` (cupy_cuda + โมเดล numba), `cpu` (cpu_fused + numba), `opencv`

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
cd ~/hdf5-socket   # โฟลเดอร์ repo บน Jetson
python3 tools/bench_workers.py \
  --models models/CatBoost_20261204_Raw_1796364233.hsipkg models/MLC_SVN_20261204_1796351284.hsipkg \
           models/XGBoost_pix_20261203_1796264510.hsipkg models/Mitragynine_Ridge_950-1650.hsipkg \
  --backends gpu gpu_pre cpu --workers 1 2 3 4 --rates 122 250 492 \
  --switch-model models/MLP_20261204_Raw_1796375870.hsipkg
```

- ใช้เวลาราว 1.5–2 ชั่วโมง ถ้าอยากเช็คก่อนให้ใช้ `--quick` (workers 1 และ 4, run ละ 8 s)
- ผลอยู่ใน `bench_workers_<เวลา>/`: `summary.md`, `summary.csv`, `results.jsonl` และ log ของแต่ละ run ส่งกลับมาทั้งโฟลเดอร์
- `--source` หรือ `--set source.path=...` ถ้าไฟล์ทดสอบไม่ได้อยู่ใน `data/` (ควรเป็น cache ใน RAM ไม่ใช่ stream)
- ข้อจำกัด: จำลองแค่การเรียก `snapshot` ของ GUI ที่ 30 Hz ไม่ได้วาดจริง ซึ่ง nsys พบว่าการวาดใช้ GIL ราว 62–65 % ดังนั้นค่าที่ได้คือขอบบน หลังได้จำนวน worker ที่ดีที่สุดแล้วควรยืนยันด้วยการรัน app จริงกับกล้อง แล้วอ่าน log `[profile]`

smoke test บน PC (CPU, MLC_SVN, ไม่มี GPU): workers 1 = 1,605 lines/s, workers 2 = 2,363 lines/s, 60 lines/s ผ่านทั้งคู่ สลับไป XGBoost ใช้ 6–11 ms
ตัวเลขนี้ใช้ยืนยันแค่ว่าเครื่องมือทำงานได้ ไม่ได้ใช้ตัดสิน
