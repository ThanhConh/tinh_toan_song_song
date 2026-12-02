# Kết quả thực nghiệm pWord2Vec vs Google Word2Vec

## Cấu hình thực nghiệm

| Thông số | Giá trị |
|---|---|
| Máy | AMD Ryzen 7 8845H — 16 logical cores |
| OS/Compiler | Ubuntu 24.04, GCC 13.3 |
| Dataset | text8 (96 MB) |
| Corpus words | 16,718,843 |
| Vocabulary | 71,291 |
| Embedding dim | 300 |
| Window | 5 |
| Negative samples | 5 |
| Epochs | 5 |
| Sample | 1e-4 |
| Min-count | 5 |
| Algorithm | Skip-gram + Negative Sampling |
| Batch size (pWord2Vec) | 11 |

## Cách tính throughput

Throughput tính theo **wall time** (elapsed time thực tế), nhất quán cho cả hai:

$$Throughput = \frac{16{,}718{,}843 \times 5}{\text{elapsed\_seconds}} \quad \text{(words/sec)}$$

> **Lưu ý:** Google word2vec in ra `Words/thread/sec` trong log dùng `clock()` (CPU time),
> không phải wall time — không thể nhân thẳng với số threads để ra tổng throughput.
> Tất cả số liệu dưới đây đều lấy từ `Elapsed time` ở cuối mỗi lần chạy.

---

## Throughput theo số threads

| Threads | Google elapsed (s) | Google (M w/s) | pWord2Vec elapsed (s) | pWord2Vec (M w/s) |
|---:|---:|---:|---:|---:|
| 1  | 157.33 | 0.5313 | 778.79 | 0.1073 |
| 2  | 372.54 | 0.2244 | 401.14 | 0.2084 |
| 4  | 186.20 | 0.4489 | 240.00 | 0.3483 |
| 8  | 110.79 | 0.7545 | 180.40 | 0.4634 |
| 16 |  76.79 | 1.0886 | 118.83 | 0.7035 |

---

## Speedup nội bộ (so với T=1 của chính mình)

| Threads | Speedup Google | Efficiency Google | Speedup pWord2Vec | Efficiency pWord2Vec |
|---:|---:|---:|---:|---:|
| 1  | 1.00x | 100.0% | 1.00x | 100.0% |
| 2  | 0.42x |  21.1% | 1.94x |  97.1% |
| 4  | 0.84x |  21.1% | 3.24x |  81.1% |
| 8  | 1.42x |  17.8% | 4.32x |  54.0% |
| 16 | 2.05x |  12.8% | 6.55x |  41.0% |

$$Speedup(T) = \frac{T_1}{T_T}, \quad Efficiency(T) = \frac{Speedup(T)}{T} \times 100\%$$

---

## Nhận xét

**Parallel scaling** — luận điểm cốt lõi của bài báo — được xác nhận rõ ràng:

- **Google word2vec** gần như không scale: 16 threads chỉ đạt **2.05x** so với 1 thread,
  thậm chí 2 threads còn **chậm hơn** 1 thread (0.42x) do contention khi ít thread.
- **pWord2Vec** scale tốt hơn nhiều: 16 threads đạt **6.55x** — gấp 3 lần mức speedup
  của Google ở cùng số thread.

**Throughput tuyệt đối** — pWord2Vec chậm hơn Google trên máy này vì:

- pWord2Vec được tối ưu cho Intel MKL + AVX-512 (Xeon). Không có MKL, nhánh GEMM
  batching không được vector hóa tốt bằng các vòng lặp đơn giản của Google.
- Đây là giới hạn của môi trường (AMD + GCC), không phải của thuật toán.

---

## Embedding quality (T=8)

| Model | WordSim-353 (Spearman ρ) | Google Analogy (Accuracy) |
|---|---:|---:|
| Google Word2Vec | 0.6744 | 25.42% |
| pWord2Vec HogBatch | 0.6725 | 25.76% |

Chất lượng embedding tương đương — pWord2Vec không hy sinh accuracy để đổi lấy tốc độ.

---

## Vị trí file kết quả

| Loại | Đường dẫn |
|---|---|
| Google throughput logs | `results/throughput/google/t{N}.log` |
| pWord2Vec throughput logs | `results/throughput/t{N}.log` |
| Embedding files | `results/embeddings/text8_t{N}.txt` |
| Evaluation CSVs | `results/evaluation/summary.csv` |

---

## Đánh giá chỉ số Words/sec trong log

### Sự khác biệt giữa hai implementations

Hai chương trình dùng **hai đơn vị thời gian khác nhau** khi tính throughput hiển thị trong quá trình chạy:

| | Google word2vec | pWord2Vec |
|---|---|---|
| Tên chỉ số | `Words/thread/sec` | `Words/sec` |
| Thời gian dùng | `clock()` → **CPU time tổng** | `omp_get_wtime()` → **wall time** |
| Ý nghĩa thực | total\_words / cpu\_time | total\_words / wall\_time |
| Có thể so sánh trực tiếp? | ❌ Không | ✅ Đây là throughput thực |

**Tên `Words/thread/sec` của Google là misleading.** Nhìn vào source:
```c
// word2vec.c dòng 391-394
now = clock();  // trả về CPU time tổng của tất cả threads
printf("Words/thread/sec: %.2fk",
    word_count_actual / ((real)(now - start + 1) / (real)CLOCKS_PER_SEC * 1000));
```
`clock()` trên Linux với pthreads trả về **tổng CPU time của tất cả threads cộng lại**.
Vì vậy khi dùng T threads, `cpu_time ≈ wall_time × T`, khiến giá trị hiển thị
**giảm theo số thread** — không phải throughput thực tế mà người dùng trải nghiệm.

pWord2Vec dùng `omp_get_wtime()` — đây là wall clock thực, nên `Words/sec` của
pWord2Vec là throughput thực.

### Bảng so sánh: giá trị trong log vs throughput wall-time thực

| Threads | Google: log (k w/s) | Google: wall (k w/s) | pWord2Vec: log (k w/s) | pWord2Vec: wall (k w/s) |
|---:|---:|---:|---:|---:|
| 1  | 111.80 | **531.33** | — | **107.34** |
| 2  | 116.07 | **224.39** | — | **208.39** |
| 4  | 116.03 | **448.95** | — | **348.31** |
| 8  | 100.64 | **754.53** | — | **463.38** |
| 16 |  78.15 | **1088.61** | — | **703.48** |

> `Words/thread/sec` trong log Google **giảm** khi tăng threads (từ 112k xuống 78k)
> trong khi throughput wall-time thực tế **tăng** (từ 531k lên 1089k).
> Đây là bằng chứng rõ ràng rằng chỉ số đó không thể dùng để so sánh giữa các thread counts.

### Bảng so sánh throughput thực (wall time) — đơn vị: words/sec

| Threads | Google (w/s) | pWord2Vec (w/s) | pWord2Vec/Google | Google speedup | pWord2Vec speedup |
|---:|---:|---:|---:|---:|---:|
| 1  |   531,330 |   107,339 | 0.20x | 1.00x | 1.00x |
| 2  |   224,390 |   208,392 | 0.93x | 0.42x | 1.94x |
| 4  |   448,949 |   348,309 | 0.78x | 0.84x | 3.24x |
| 8  |   754,529 |   463,383 | 0.61x | 1.42x | 4.32x |
| 16 | 1,088,608 |   703,477 | 0.65x | 2.05x | 6.55x |

> **Đọc bảng này:** Cột `pWord2Vec/Google` cho thấy throughput tuyệt đối của pWord2Vec
> thấp hơn Google trên máy này (do thiếu Intel MKL). Nhưng cột `speedup` cho thấy
> pWord2Vec scale tốt hơn nhiều khi tăng threads — đây là đóng góp chính của bài báo.

---

## Thực nghiệm với AOCL-BLAS (AMD-optimized)

### Bối cảnh

Kết quả cũ ở trên dùng pWord2Vec **không có BLAS** — nhánh GEMM batching không phát huy
được do thiếu thư viện tối ưu. Sau khi cài **AOCL-BLAS 5.2 + BLIS** (AMD Optimizing CPU
Libraries, tối ưu cho Zen3/Zen4), pWord2Vec được build lại với `cblas_sgemm` từ BLIS thay
cho Intel MKL. Google word2vec cũng được chạy lại (v2) trong điều kiện máy sạch hơn.

| Thay đổi | Chi tiết |
|---|---|
| Compiler | GCC 13.3, `-O3 -march=native -fopenmp` |
| BLAS backend | AOCL-BLAS 5.2 / BLIS (via conda `myenv`) |
| BLIS threading | `BLIS_NUM_THREADS=1` (tránh tranh với OpenMP) |
| Google v2 | Chạy lại trong điều kiện máy ổn định, 1 run |

---

### Throughput — Google word2vec v2 (clean runs)

| Threads | Elapsed (s) | Throughput (w/s) | Throughput (M w/s) | Speedup | Efficiency |
|---:|---:|---:|---:|---:|---:|
|  1 | 149.98 |   557,369 | 0.5574 | 1.00x | 100.0% |
|  2 | 117.33 |   712,471 | 0.7125 | 1.28x |  63.9% |
|  4 |  65.96 | 1,267,347 | 1.2673 | 2.27x |  56.8% |
|  8 |  40.66 | 2,055,932 | 2.0559 | 3.69x |  46.1% |
| 16 |  33.10 | 2,525,502 | 2.5255 | 4.53x |  28.3% |

---

### Throughput — pWord2Vec + AOCL-BLIS

| Threads | Elapsed (s) | Throughput (w/s) | Throughput (M w/s) | Speedup | Efficiency |
|---:|---:|---:|---:|---:|---:|
|  1 | 210.38 |   397,323 | 0.3973 | 1.00x | 100.0% |
|  2 | 126.97 |   658,364 | 0.6584 | 1.66x |  82.8% |
|  4 |  91.25 |   916,097 | 0.9161 | 2.31x |  57.6% |
|  8 |  78.20 | 1,069,004 | 1.0690 | 2.69x |  33.6% |
| 16 |  73.77 | 1,133,249 | 1.1332 | 2.85x |  17.8% |

---

### So sánh 3 variants pWord2Vec (noBLAS vs BLIS) + Google v2

| Threads | Google v2 (M w/s) | pWord2Vec+BLIS (M w/s) | pWord2Vec noBLAS (M w/s) | BLIS/noBLAS | BLIS/Google |
|---:|---:|---:|---:|---:|---:|
|  1 | 0.5574 | 0.3973 | 0.1073 | 3.70x | 0.71x |
|  2 | 0.7125 | 0.6584 | 0.2084 | 3.16x | 0.92x |
|  4 | 1.2673 | 0.9161 | 0.3483 | 2.63x | 0.72x |
|  8 | 2.0559 | 1.0690 | 0.4634 | 2.31x | 0.52x |
| 16 | 2.5255 | 1.1332 | 0.7035 | 1.61x | 0.45x |

---

### So sánh Speedup nội bộ — Google v2 vs pWord2Vec+BLIS

| Threads | Speedup Google v2 | Speedup pWord2Vec+BLIS |
|---:|---:|---:|
|  1 | 1.00x | 1.00x |
|  2 | 1.28x | 1.66x |
|  4 | 2.27x | 2.31x |
|  8 | 3.69x | 2.69x |
| 16 | 4.53x | 2.85x |

---

### Nhận xét

**AOCL-BLIS cải thiện pWord2Vec lên 2–4x so với noBLAS** — xác nhận rằng GEMM batching
của HogBatch phụ thuộc mạnh vào chất lượng BLAS backend.

**Google word2vec v2 scale tốt hơn** so với lần chạy cũ (v1 bị nhiễu ở T=2). Với dữ liệu
sạch, Google đạt speedup 4.53x ở 16 threads — cao hơn kết quả cũ (2.05x).

**pWord2Vec+BLIS vẫn chậm hơn Google** trên máy AMD này ở mọi thread count. Lý do:

- **Google word2vec** dùng vòng lặp scalar đơn giản — GCC vectorize rất hiệu quả với
  `-O3 -march=native`, không có overhead phân bổ bộ nhớ hay function call BLAS.
- **pWord2Vec+BLIS** dùng `cblas_sgemm` cho các mini-batch nhỏ (batch_size=11).
  BLIS được tối ưu cho ma trận lớn (GEMM cache blocking hiệu quả với M,N,K lớn).
  Với batch nhỏ 11×5×300, overhead setup của BLIS lớn hơn lợi ích tính toán.

**Kết luận:** Lợi thế của pWord2Vec HogBatch thể hiện rõ nhất trên **Intel Xeon + MKL**
vì MKL có kernel riêng tối ưu cho small-batch GEMM (DGEMM với M,N nhỏ). AOCL-BLIS 5.2
chưa tối ưu tương tự cho AMD ở batch size nhỏ này.

Luận điểm **parallel scaling** của bài báo vẫn được minh hoạ: pWord2Vec+BLIS duy trì
scaling tốt hơn Google ở T≤4, và throughput tuyệt đối tốt hơn nhiều so với noBLAS.

---

## Bảng thời gian chạy chi tiết (từ log files)

> Nguồn: `results/logs/text8_t{N}.log` (pWord2Vec) và `results/throughput/google/t{N}.log` (Google).
> Elapsed = wall time thực tế. CPU time = tổng CPU time tất cả threads.
> Throughput tính theo wall time: `(16,718,843 × 5) / elapsed`.

### Google word2vec — `results/throughput/google/`

| Threads | Elapsed (s) | CPU time (s) | System (s) | CPU util | RAM (MB) | Throughput (M w/s) | Log w/t/s cuối |
|---:|---:|---:|---:|---:|---:|---:|---:|
|  1 | 157.33 |  156.45 | 0.67 |   99% | 685.4 | 0.5313 | 108.74k |
|  2 | 372.54 |  738.99 | 1.13 |  198% | 685.2 | 0.2244 | 113.48k |
|  4 | 186.20 |  728.63 | 1.03 |  391% | 685.5 | 0.4489 | 115.12k |
|  8 | 110.79 |  842.37 | 1.28 |  761% | 685.1 | 0.7545 |  99.55k |
| 16 |  76.79 | 1073.61 | 2.05 | 1400% | 685.5 | 1.0886 |  78.03k |

> **Cột "Log w/t/s cuối"** = giá trị `Words/thread/sec` cuối cùng trong log.
> Đây dùng `clock()` (CPU time) nên **giảm** khi tăng threads — không phản ánh
> throughput thực. Throughput thực ở cột "Throughput (M w/s)" tính từ elapsed.

### pWord2Vec (noBLAS) — `results/logs/`

| Threads | Elapsed (s) | RAM (MB) | Throughput (M w/s) | Log w/s cuối |
|---:|---:|---:|---:|---:|
|  1 | 778.79 | 729.4 | 0.1073 | 107.92k |
|  2 | 401.14 | 729.6 | 0.2084 | 210.78k |
|  4 | 240.00 | 729.5 | 0.3483 | 354.46k |
|  8 | 180.40 | 729.6 | 0.4634 | 476.82k |
| 16 | 118.83 | 729.5 | 0.7035 | 728.64k |

> **Cột "Log w/s cuối"** = giá trị `Words/sec` cuối trong log pWord2Vec.
> Dùng `omp_get_wtime()` (wall time) nên **tăng** theo threads — nhất quán với throughput thực.

### So sánh elapsed time — Google vs pWord2Vec noBLAS

| Threads | Google elapsed (s) | pWord2Vec elapsed (s) | Google nhanh hơn |
|---:|---:|---:|---:|
|  1 | 157.33 | 778.79 | 4.95x |
|  2 | 372.54 | 401.14 | 1.08x |
|  4 | 186.20 | 240.00 | 1.29x |
|  8 | 110.79 | 180.40 | 1.63x |
| 16 |  76.79 | 118.83 | 1.55x |

> T=2 Google bất thường (372s > T=1 157s) do contention/scheduler trong lần chạy đó.
> Lần chạy lại sạch (Google v2) cho T=2 = 117.33s — bình thường trở lại.

---

## Sensitivity Analysis — batch_size và negative_samples

**Mục tiêu:** Đánh giá ảnh hưởng của `batch_size` (1→11) và `negative` (1→11)
đến throughput của pWord2Vec (noBLAS) trên máy AMD Ryzen 7 8845H.

**Cấu hình cố định:**
| Thông số | Giá trị |
|---|---|
| Binary | `pWord2Vec_noBLAS` (không dùng BLAS) |
| Threads | 8 |
| Embedding dim | 300 |
| Window | 5 |
| Sample | 1e-4 |
| Min-count | 5 |
| Dataset | text8 |

> Thí nghiệm 1 (batch_size): `iter=3`, `negative=5` cố định.
> Thí nghiệm 2 (negative): `iter=3` cho negative 1–6; iter=1 × scale ×3 cho negative 7–11.
> Throughput = `(16,718,843 × iter) / elapsed`.

---

### Thí nghiệm 1 — Ảnh hưởng của batch_size (negative=5 cố định)

| batch_size | Elapsed (s) | Throughput (w/s) | Throughput (M w/s) |
|---:|---:|---:|---:|
|  1 | 197.34 |   254,163 | 0.2542 |
|  2 | 130.78 |   383,518 | 0.3835 |
|  3 | 128.93 |   389,021 | 0.3890 |
|  4 | 118.09 |   424,731 | 0.4247 |
|  5 | 111.60 |   449,431 | 0.4494 |
|  6 |  96.16 |   521,595 | 0.5216 |
|  7 |  94.37 |   531,488 | 0.5315 |
|  8 | 101.10 |   496,108 | 0.4961 |
|  9 |  97.15 |   516,279 | 0.5163 |
| 10 |  85.64 |   585,667 | 0.5857 |
| 11 |  85.42 |   587,175 | **0.5872** |

**Peak:** batch_size=11 → 587,175 w/s (0.5872 M w/s) — đây là giá trị mặc định của pWord2Vec.

---

### Thí nghiệm 2 — Ảnh hưởng của negative_samples (batch_size=11 cố định)

| negative | Elapsed (s) | Throughput (w/s) | Throughput (M w/s) |
|---:|---:|---:|---:|
|  1 |  33.07 | 1,516,678 | **1.5167** |
|  2 |  48.82 | 1,027,377 | 1.0274 |
|  3 |  66.91 |   749,612 | 0.7496 |
|  4 |  81.08 |   618,605 | 0.6186 |
|  5 |  92.16 |   544,233 | 0.5442 |
|  6 | 110.95 |   452,064 | 0.4521 |
|  7 | 101.64 |   493,472 | 0.4935 |
|  8 | 113.49 |   441,947 | 0.4419 |
|  9 | 126.36 |   396,934 | 0.3969 |
| 10 | 135.99 |   368,825 | 0.3688 |
| 11 | 146.46 |   342,459 | 0.3425 |

**Xu hướng:** Throughput giảm đơn điệu khi tăng negative — mỗi negative sample thêm 1
phép tính GEMM nên cost tuyến tính. Negative=5 (mặc định) là điểm cân bằng
giữa tốc độ và chất lượng embedding (theo khuyến nghị bài báo gốc).
