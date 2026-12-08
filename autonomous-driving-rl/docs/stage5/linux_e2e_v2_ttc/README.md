# XeTuHanh — Stage 5 Linux Research & Release Report (`e2e_sac_v2 + 2D TTC Safety Shield`)

Tài liệu tổng hợp toàn bộ chuỗi thực nghiệm có kiểm soát trên Linux (`Intel Core i5-14600KF`, `NVIDIA RTX 5060 Ti 16 GB`, `RAM 32 GB`, `PyTorch 2.14.1+cu130`, `CUDA 13.0`, `MetaDrive 0.4.3`) nhằm nâng cấp agent tự lái Stage 5 SAC vượt qua mốc bàn giao cũ **`V2–5.000`** (`46/96` `VALIDATION ON`, `19/60` `TEST ON`).

> **Kết quả nghiệm thu cuối cùng (1 lần duy nhất trên tập khóa `TEST`, `60` ca Traffic `ON`, `0` lỗi kỹ thuật F09):**
> - **`V2–5.000` (Baseline sản phẩm, 14 learner / 28M bước)**: `19/60` (`31,7%`) clean · `mean_route = 0,5533` · `Safety Fail = 35` · **`Hard = 0/15`**
> - **`e2e_sac_v2 (2M) + 2D TTC Shield` (Mô hình mới, 1 learner / 2M bước)**: **`31/60` (`51,7%`) clean** (`+12` ca / `+63%` tương đối) · **`mean_route = 0,7415`** (`+18,8` điểm %) · **`Safety Fail = 20`** (giảm `43%`) · **`Hard = 8/15` (`53,3%`)**

---

## 1. Bối cảnh, Ràng buộc & Tính toàn vẹn

- **Bài toán**: Điều khiển xe tự hành liên tục `Box(2)` (`[steering, throttle_brake]`) ở tần số `10 Hz` (`physics_dt_s = 0.02`, `decision_repeat = 5`), reward `native_metadrive`, huấn luyện hoàn toàn trên `TRAIN` (`156` hình học), tinh chỉnh/chọn mô hình trên `VALIDATION` (`96` ca), và giữ tuyệt đối **`TEST` (`60` ca)** khóa kín cho đến khi chốt ứng viên cuối cùng.
- **Tính hợp lệ của hợp đồng dữ liệu**: Cả mô hình RL (`Stage5E2ETtcAgent`) lẫn lá chắn an toàn `TTCSafetyShield` chỉ sử dụng **100% dữ liệu công khai `AgentInputV1` (`STATE_DECISION_V1`)**, không đọc bất kỳ biến nội bộ nào của simulator.
- **Xác minh parity**: Đã kiểm chứng `train ↔ evaluator` khớp tuyệt đối (`max_obs_diff = 0.0`, `max_act_diff = 0.0`) và khớp `case_id` `96/96` trên `VALIDATION`, `60/60` trên `TEST` với kết quả công bố của `V2–5.000`.

---

## 2. Lộ trình thực nghiệm theo từng pha (Tất cả số liệu `VALIDATION` Traffic `ON`, 96 ca)

| Pha | Thí nghiệm / Thay đổi kiểm soát | Clean / Valid (`F09`) | Safety Fail (`CV / OOR / CS`) | `TO` | `mean_route` | Theo Tier (`E / M / H / X`) | Kết luận rút ra |
|---|---|---:|---|---:|---:|---|---|
| **P1** | Ablation 2 seed (`250k`, `cap=49k`) — **A (259D)** | `4/96` · `1/96` | `53/37/0` · `52/41/0` | `1` · `0` | `0,347` · `0,286` | `E:1–3, M:0–1, H:0, X:0` | 259D core-only quá yếu. |
| **P1** | Ablation 2 seed (`250k`, `cap=49k`) — **B (343D)** | `14/96` · `5/95` | `48/30/0` · `64/24/0` | `2` · `0` | `0,430` · `0,321` | `E:4–12, M:1, H:0–1, X:0` | TaskContext+F09+Preview mở khóa bám làn (`OFF` đạt `49/95` ở 500k), nhưng mù xe NPC khi `ON`. |
| **P1** | Ablation 2 seed (`250k`, `cap=49k`) — **C (409D)** | `25/96` · `16/95` | `41/22/0` · `36/40/0` | `8` · `2` | `0,550` · `0,473` | `E:14–17, M:2–8, H:0, X:0` | TrafficContext giúp vượt B ổn định `+11` ca trên cả 2 seed khi có giao thông. |
| **P2** | Mở rộng `500k` với buffer nhỏ (`cap=49k`) — **B / C** | `0/96` · `18/93` | `51/44/1` · `40/32/0` | `0` · `3` | `0,396` · `0,451` | `B: 0/0/0/0` · `C: 14/4/0/0` | **Phát hiện catastrophic forgetting** do buffer 49k bị ghi đè >10 vòng. |
| **P3** | Mở rộng buffer `cap=500k` (`500k` bước) — **B / C** | `20/94` · `26/96` | `47/27/0` · `53/17/0` | **`0` · `0`** | `0,466` · `0,513` | `C: 17 / 9 / 0 / 0` | Triệt tiêu sụp policy & đưa `TIMEOUT` về `0`. |
| **P4** | Đẩy **Arm C phẳng** lên `1M` (`cap=500k`) | `27/96` (`0`) | `69` (`44/25/0`) | `0` | `0,5523` | `18 / 9 / 0 / 0` | MLP phẳng 409D + chia đều 25/25/25/25 vẫn `0/24` ở Hard & Extreme. |
| **P5a** | **`e2e_sac_v1`** (`500k` peak / `1M` cuối) — 818D Temporal Delta + DeepSets NPC + LayerNorm + Curriculum | `35/96` → `25/96` | `61` (`42/19/0`) | `0` | `0,6186` | `17 / 13 / 5 / 0` | **Mở khóa Hard (`5/24`)** ở 500k, nhưng Stage 3 (60% H+X) ghi đè buffer 500k sau 550k. |
| **P5b** | **`e2e_sac_v2`** (`1M`, `cap=1M`, Stage 3 cân bằng, Cosine LR) | **`43/96`** (`0`) | `53` (`28/25/0`) | **`0`** | `0,6362` | `22 / 15 / 6 / 0` | Tăng đơn điệu `28→41→43/96`, vượt V2 ở Hard (`6/24` vs `5/24`), `CV=0` ở Easy. |
| **P5c** | **`e2e_sac_v2`** (`2M`, `cap=1.5M`) | `39/96` (`0`) | `48` (`38/9/1`) | `9` | `0,6281` | `18 / 19 / 2 / 0` | `OOR` giảm kỷ lục còn **`9`**, `Medium = 19/24`, nhưng xác nhận trần pure SAC `native_reward` (~`40–43/96`), nút nghẽn cuối là `CV`. |
| **P6** | **`e2e_sac_v2 (2M) + 2D TTC Safety Shield (cap9)`** | **`51/96`** (`0`) | **`27` (`12/15/0`)** | `18` | **`0,7053`** | **`21 / 18 / 12 / 0`** | **Vượt toàn diện `V2–5.000` (`46/96`)**: `Hard = 12/24` (50%), `CV = 0` trên cả 48 ca Easy+Medium. |
| *Mốc cũ* | ***`V2–5.000` (baseline sản phẩm)*** | *`46/96` (`0`)* | *`31` (`8/22/1`)* | *`19`* | *`0,6697`* | *`22 / 19 / 5 / 0`* | *Consolidation 14 learner / 28M bước.* |

---

## 3. Kiến trúc hệ thống bàn giao (`Stage5E2ETtcAgent`)

1. **Quan sát thời gian `818D` (`obs_t + Δobs`)**: Ghép vector chuẩn hóa `409D` hiện tại với sai phân `0,1s` (`clip(obs_t - obs_{t-1}, -10, 10)`) để mạng cảm nhận trực tiếp gia tốc, tốc độ tiếp cận LiDAR và ý định chuyển động của NPC.
2. **Bộ trích xuất đa nhánh + DeepSets bất biến thứ tự xe (`AutonomousDrivingFeaturesExtractor`)**:
   - Nhánh Core/LiDAR (`518D → 192 → 128`, `LayerNorm + SiLU`).
   - Nhánh NPC (`8 × 15D` gồm trạng thái + delta + validity mask → encoder dùng chung `64D` → **masked max-pooling + masked mean-pooling** + 2 scalar giao thông → `96D`). Bất biến hoàn toàn theo thứ tự slot xe, loại bỏ tính nhạy biên slot của MLP phẳng.
   - Nhánh TaskContext/Waypoints (`168D → 96 → 64`, `LayerNorm + SiLU`).
   - Fusion `288D → 256D` cấp cho SAC Actor/Critic `[256, 256]`.
3. **Huấn luyện ổn định**: Replay buffer lớn (`1M–1.5M`), Curriculum 3 giai đoạn cân bằng (`45/40/10/5` → `25/35/25/15` → `25/30/30/15`), Cosine LR decay (`1e-4 → 2e-5`), tăng tốc 16 worker song song trên CPU 20 luồng + RTX 5060 Ti.
4. **Lá chắn An toàn Dọc 2D TTC (`TTCSafetyShield`, 100% `AgentInputV1`)**:
   - Giữ nguyên `steering` của mạng RL (không phá vỡ bám làn).
   - Quét khoảng cách bám làn RSS và dự đoán giao cắt quỹ đạo 2D trong `0,1–2,2s` từ `traffic_context.actors_array` + `ego_motion`.
   - Giới hạn tốc độ khi vào vùng đông xe (`>= 5` NPC hoặc có `overflow`: `9,0 m/s ≈ 32,4 km/h`).

---

## 4. Kết quả Nghiệm thu Chính thức trên Tập Khóa `TEST` (`60` ca Traffic `ON`)

| Tier (`15` ca/tier) | `V2–5.000` (`Clean` · `Route` · `Spd`) | **`v2-2m + TTC + cap9` (`Clean` · `Route` · `Spd`)** | Chênh lệch |
|---|---|---|---|
| **Easy** | `12/15` · `86,2%` · `33,0 km/h` | **`13/15` · `98,5%` · `42,9 km/h`** (`CV=0`) | `+1` clean, `+12,3%` route |
| **Medium** | `7/15` · `70,8%` · `33,4 km/h` | **`10/15` · `90,2%` · `43,0 km/h`** | `+3` clean, `+19,4%` route |
| **Hard** | `0/15` · `32,2%` · `23,4 km/h` | **`8/15` (`53,3%`) · `77,2%` · `22,4 km/h`** | **`+8` clean, `+45,0%` route** |
| **Extreme** | `0/15` · `32,2%` · `12,7 km/h` | `0/15` · `30,7%` · `11,9 km/h` (`SF: 7 vs 10`) | Giảm `3` lỗi an toàn |
| **TỔNG (`60` ca)** | **`19/60` (`31,7%`) · `55,3%` · `SF=35`** | **`31/60` (`51,7%`) · `74,2%` · `SF=20`** | **`+12` clean (`+63%`), `+18,8%` route, `-43%` SF** |

- **Đối chiếu ghép cặp `60/60`**: cùng thắng `17`, **mô hình mới thắng riêng `14`**, `V2–5.000` chỉ thắng riêng `2`.
- **Tổng quát hóa cực ổn định**: `VALIDATION ON = 53,1%` → `TEST ON = 51,7%` (gần như không sụt giảm).

---

## 5. Giới hạn đã ghi nhận & Hướng phát triển tiếp theo

1. **Tier `Extreme` (`~68` NPC liên tiếp)**: Chưa đạt ca clean đầu tiên (`0/15` trên `TEST`, gồm `8` `TIMEOUT` và `7` lỗi an toàn). Để mở khóa `Extreme`, hướng đi tiếp theo cần kết hợp **hoạch định chuyển làn chủ động / đàm phán khe hở** (tactical lane-change / short-horizon lateral planner) thay vì chỉ phanh dọc.
2. **Lỗi kỹ thuật F09 ở chế độ `OFF`**: Xảy ra chủ yếu khi `Traffic = OFF` trên các bản đồ có nút giao `X/T/O` (`TaskContextLocalizationError`), cần vá riêng ở lớp `reference_route_station_proposal_v1`.

---

## 6. Mục lục các báo cáo chi tiết trong thư mục này

1. `01_abc_2seed_ablation.md` — Đối chứng 2 seed A/B/C (`seed101` & `seed202`, 250k)
2. `02_phase2_diagnostics_500k.md` — Chẩn đoán F09 / Timeout & mở rộng `w=4`, 500k (`cap=49k`)
3. `03_phase3_replay_capacity.md` — Đối chứng dung lượng replay buffer (`cap=500k` vs `49k`)
4. `04_arm_c_1m_report.md` — Arm C phẳng 1.000.000 bước (`cap=500k`)
5. `05_e2e_sac_v1_report.md` — Đột phá kiến trúc `e2e_sac_v1` (818D + DeepSets + Curriculum)
6. `06_e2e_sac_v2_1m_report.md` — `e2e_sac_v2` 1M (`43/96`, `Hard 6/24`, `0 TIMEOUT`)
7. `07_e2e_sac_v2_2m_report.md` — `e2e_sac_v2` 2M (`OOR=9`, `Medium 19/24`)
8. `08_ttc_shield_validation_report.md` — Kết hợp 2D TTC Safety Shield (`51/96` `VALIDATION ON`)
9. `09_FINAL_TEST_REPORT.md` — Nghiệm thu chính thức 60 ca `TEST ON` (`31/60` vs `19/60`)
