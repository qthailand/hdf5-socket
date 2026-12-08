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

แต่ละ run เป็น child process ใหม่ สร้าง pipeline แบบเดียวกับ app จาก `simulation.json` โดยเปลี่ยนแค่ workers, numba_threads, model, backend และ line rate
ใช้ file playback (`source.kind=file`) เพราะกล้องจริงกำหนด rate ไม่ได้ ส่วน CPU/GPU load วัดจาก process แม่ผ่าน `/proc` และ sysfs จึงไม่แย่ง GIL ของตัวที่วัด

**แกนที่ทดสอบ:** model × backend (`gpu`, `gpu_pre` = hybrid, `cpu`, `opencv`) × workers × `--numba-threads` (เฉพาะ gpu_pre/cpu/opencv; `gpu` ใช้ค่าจาก config เพราะไม่เรียก numba ต่อบรรทัด) × `--omp-wait` (default / passive / active)

**ชนิดของ run:**
- capacity (`fps=0, block`)
- sustain ที่ 122 / 250 / 492 และ 0.9 × capacity (`drop`) ผ่านเมื่อ lost = 0, processed ≥ 98 %, buffers ไม่โต, p99 ≤ 250 ms และ drain ครบ
- cold: cache ของ CuPy และ numba ว่าง (เหมือนเปิดครั้งแรกบนเครื่องใหม่)

**Phase ของแต่ละ run (เก็บตัวเลขแยกกันทุก phase):**

| phase | วัดอะไร |
|---|---|
| `cold_start` | launch → import → สร้าง pipeline (โหลดโมเดล, bind) |
| `startup_warmup` | start → worker พร้อมทุกตัว |
| `early` | บรรทัดช่วงแรกหลัง warm-up (`--settle` s) |
| `steady` | ช่วงที่ใช้ตัดสิน: throughput, latency p50/p95/p99/**p99.9**, backlog, buffers, GPU/CPU |
| `idle` | ลด rate เหลือ 5 lines/s: CPU ที่ยังถูกใช้ตอนไม่มีงาน = OpenMP spin |
| `switch_cold` / `switch_warm` | สลับไปโมเดลใหม่ครั้งแรก กลับมา แล้วสลับไปโมเดลเดิมอีกครั้ง: ครั้งที่สองบอกว่าถ้า warm-up ไว้ตั้งแต่เริ่มโปรแกรมจะเหลือเท่าไร |
| `drain` | หยุดแล้วนับว่าบรรทัดที่เข้าคิวถูกประมวลผลครบ (`processed == delivered`) |

**Oversubscription / OpenMP:** `oversubscription` = numba threads ที่ worker ใช้จริงรวมกัน / core, run queue (`procs_running`), involuntary context switch ต่อวินาที, CPU ของ numba/OpenMP pool แยกจาก Python thread และ CPU ตอน idle

**Execution path:** นับบรรทัดที่วิ่ง device line, ที่ device line ปฏิเสธ และที่ไปทาง host path พร้อม preprocessing backend ของทุก worker, engine ของโมเดล/regression และ fallback
`path_ok` = run นั้นใช้ backend ตาม preset จริงหรือไม่ (`path_issues` บอกว่าต่างตรงไหน) run ที่ `path_ok = NO` จะถูกจัดอันดับไว้ท้ายสุด

### ผล smoke test บน PC (ยืนยันว่าเครื่องมือทำงานได้ ไม่ใช้ตัดสิน)
- ตรวจ fallback ได้: preset `gpu` บน PC ที่ไม่มี CUDA ถูกตีเป็น `path_ok = NO` ("classifier engine numba", "device line on 0 %")
- **`numba_threads` มีผลเฉพาะ input แบบ raw:** ไฟล์ทดสอบเป็น binned ไม่มี preprocessing runtime worker จึงใช้ pool เต็ม 24 threads ทั้งที่ตั้งไว้ 4 เครื่องมือจะแจ้งเป็น path issue ไฟล์ทดสอบบน Jetson ต้องเป็น raw
- **OpenMP spin ใหญ่มาก:** MLC บน CPU ที่ 122 lines/s และ 2 workers ใช้ CPU 17 core (ตอน idle ยัง 12 core) แต่ถ้าตั้ง `OMP_WAIT_POLICY=PASSIVE` จะเหลือ 0.9 core (idle 0.25) โดย p99 ขึ้นจาก 1.3 เป็น 2.7 ms บน Jetson ต้องดูว่า spin นี้แย่ง CPU จาก process กล้องหรือไม่
- เวลาสลับโมเดลบน CPU ราว 50–65 ms ทั้งครั้งแรกและครั้งที่สอง (numba cache) บน GPU คาดว่าครั้งแรกจะนานกว่ามาก

### ขั้นตอนบน Jetson
```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
git pull
# ต้องมีไฟล์ raw จากกล้อง (ไม่มี wavelength ใน header) แล้วใส่ --source <ไฟล์หรือโฟลเดอร์> ในทุกคำสั่งด้านล่าง
# ก่อนเริ่ม tool จะเช็ก input และโหลดทุกโมเดล (preflight ~วินาที): ไม่มีไฟล์หรือโมเดลโหลดไม่ได้จะหยุดทันที
# input ที่ไม่ใช่ raw จะเตือน (preset gpu ใช้ device line ไม่ได้) และถ้า 3 run ติดกันพังแบบเดียวกันจะหยุดทั้งชุด
# 1) คัดกรอง (run ละ 6 s: capacity, 122, 492) -> shortlist.json (2 อันดับแรกต่อ model × backend)
python3 tools/bench_workers.py --quick   --models models/CatBoost_20261204_Raw_1796364233.hsipkg models/MLC_SVN_20261204_1796351284.hsipkg            models/XGBoost_pix_20261203_1796264510.hsipkg models/Mitragynine_Ridge_950-1650.hsipkg   --backends gpu gpu_pre cpu --workers 1 2 3 4 --numba-threads 1 2 4 6 --omp-wait default passive
# 2) วัดเต็มเฉพาะที่ผ่านการคัด: rate ทั้งหมด, cold start, idle, สลับโมเดล cold/warm
python3 tools/bench_workers.py --shortlist bench_workers_<เวลา>/shortlist.json   --switch-model models/MLP_20261204_Raw_1796375870.hsipkg
```
ผลอยู่ใน `bench_workers_<เวลา>/` (สร้างให้อัตโนมัติ): `summary.md` (อันดับดีที่สุดต่อ model × backend แล้วตามด้วยทุก run), `summary.csv`, `results.jsonl` (ทุก phase), `shortlist.json`, `platform.json` และ log ของแต่ละ run ส่งกลับมาทั้งโฟลเดอร์

### Startup warm-up เพื่อลดผลตอนสลับโมเดล (ยังไม่ทำ รอผล)
- ตัดสินจาก `switch_cold_ms` เทียบกับ `switch_warm_ms` และ `switch_cold_buffers_max` เมื่อ workers = 1
- ถ้าครั้งแรกนานกว่ามาก และที่ workers = 1 buffers ใกล้เต็ม (เกิน ~50 % ของ 256) ทางเลือกคือ warm-up ทุกโมเดลในโฟลเดอร์ที่ GUI ให้เลือก ใน worker ทุกตัวตอนเริ่มโปรแกรม (ก่อนเปิดกล้อง)
  - CuPy โหลด kernel ตาม op และ dtype ไม่ใช่ตามโมเดล ดังนั้นแค่ warm-up โมเดลหนึ่งตัวต่อชนิด (MLC, CatBoost, XGB, MLP, SVM, linear, regression) ก็อาจพอ
  - แลกกับเวลาเปิดโปรแกรมที่นานขึ้น ซึ่งดูได้จาก `startup_warmup_s`
- ถ้า `switch_warm` ก็ยังนาน แปลว่าต้นทุนอยู่ที่การ bind หรืออัปโหลดน้ำหนัก ไม่ใช่การ compile kernel การ warm-up ตอนเริ่มโปรแกรมจะไม่ช่วย

### ยืนยันกับ app จริง (GUI + กล้อง บน Jetson)
หลังได้ configuration ที่ดีที่สุดของแต่ละ backend ให้รัน app จริงด้วย config นั้น แล้วเก็บ log
```bash
python3 gui.py --live --workers 2 --set processing.numba_threads=4 --set corrections.backend=cupy_cuda   2>&1 | tee app_gpu_w2.log      # ใช้งานจริงอย่างน้อย 5 นาที สลับโมเดล 1-2 ครั้ง
OMP_WAIT_POLICY=PASSIVE python3 gui.py ...   # ถ้า benchmark ชี้ว่า passive ดีกว่า
python3 tools/profile_log_summary.py app_gpu_w2.log
```
`profile_log_summary.py` สรุปจาก `[profile]` ทุก 5 s:
- steady state (ตัดช่วง 30 s แรกและ 15 s หลังสลับโมเดล): rate ของกล้องและที่ประมวลผลได้, lost, buffers, backlog, ค่า median และ max ของ p50/p99
- การสลับโมเดลแต่ละครั้ง: เวลา warm-up ของแต่ละ worker และ p99/buffers หลังสลับ
- backend ที่ใช้จริงและ fallback ทุกบรรทัดใน log

app log มีแค่ p50/p99 ต่อช่วง ไม่มี p99.9 จึงต้องใช้ตัวเลขจาก benchmark ส่วนที่ app เพิ่มเข้ามาคือภาระของ GUI ที่วาดจริงและ process กล้องจริง

ยังไม่ refactor CUDA stream หรือ worker architecture จนกว่าจะได้ผลรอบนี้
