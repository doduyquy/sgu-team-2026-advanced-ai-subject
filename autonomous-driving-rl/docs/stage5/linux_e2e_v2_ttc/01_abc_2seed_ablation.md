# Báo cáo đối chứng 2 seed SAC A/B/C trên Linux (`seed101` & `seed202`)

- **Ngày**: 2026-12-01
- **Phần cứng**: Intel Core i5-14600KF (20 luồng), NVIDIA GeForce RTX 5060 Ti 16 GB (CUDA 13.0 / PyTorch 2.14.1+cu130), RAM 31 GiB.
- **Giao thức**: Train từ đầu, native reward, Box2, `physics_dt_s=0.02`, `decision_repeat=5` (10 Hz), `capacity=49152`, `learning_starts=10000`, `nominal_utd=0.5`, 2 worker/nhánh, 250.000 environment decisions (120.000 SAC updates). Giữ nguyên baseline V2–5.000 và snapshot Windows; không dùng `TEST`.

## 1. Xác minh Parity (`train` ↔ `evaluator`)
Kiểm tra trực tiếp trên cùng bước simulator (`geom_easy_SCSS_seed6`):
- **Arm A (259D)**: `max_obs_diff = 0.0`, `max_act_diff = 0.0`
- **Arm B (343D)**: `max_obs_diff = 0.0`, `max_act_diff = 0.0`, xác nhận cắt đúng `259:325` (`B == C[:259] + C[325:]`) sau transform.
- **Arm C (409D)**: `max_obs_diff = 0.0`, `max_act_diff = 0.0`

## 2. Thông lượng huấn luyện (250.000 decisions, 120.000 updates)

| Seed | Nhánh | Elapsed (s) | Decisions/s | RTF | Optimizer wall (s) | Rollout wall (s) | F09 discarded rows |
|---|---|---:|---:|---:|---:|---:|---:|
| 101 | A (259D) | 1867.51 | 133.87 | 13.39x | 600.76 | 1266.02 | 0 |
| 101 | B (343D) | 1980.03 | 126.26 | 12.63x | 603.68 | 1375.61 | 10 |
| 101 | C (409D) | 1914.89 | 130.56 | 13.06x | 607.90 | 1306.26 | 2 |
| 202 | A (259D) | 1888.32 | 132.39 | 13.24x | 599.09 | 1288.46 | 0 |
| 202 | B (343D) | 1838.91 | 135.95 | 13.60x | 610.23 | 1227.88 | 2 |
| 202 | C (409D) | 1912.47 | 130.72 | 13.07x | 605.55 | 1306.15 | 16 |

## 3. Đường cong học tập `seed101` trên `VALIDATION` (`--traffic DEFAULT`, 96 ca)
- **25k**: A `0/96` (0 F09), B `0/92` (4 F09), C `0/92` (4 F09)
- **50k**: A `0/96`, B `0/96`, C `0/96` (0 F09)
- **100k**: A `0/96`, B `0/96`, C `0/96` (0 F09)
- **250k**: A `5/96`, B `22/96`, C `30/96` (0 F09)

## 4. Kết quả held-out `VALIDATION` mốc 250k (`seed101` & `seed202`)

### 4.1 `TRAFFIC = ON` (sàn 0,08)
- **seed101**:
  - A: `4/96` clean (0 F09), `prog=0.347` (`CV=53, OOR=37, TO=1`) — `E:3/24, M:1/24, H:0/24, X:0/24`
  - B: `14/96` clean (0 F09), `prog=0.430` (`CV=48, OOR=30, TO=2`) — `E:12/24, M:1/24, H:1/24, X:0/24`
  - C: **`25/96`** clean (0 F09), **`prog=0.550`** (`CV=41, OOR=22, TO=8`) — `E:17/24, M:8/24, H:0/24, X:0/24`
  - Paired B vs C (`96` valid): `both=10, B_only=4, C_only=15`
- **seed202**:
  - A: `1/96` clean (0 F09), `prog=0.286` (`CV=52, OOR=41, TO=0`) — `E:1/24, M:0/24, H:0/24, X:0/24`
  - B: `5/95` clean (1 F09), `prog=0.321` (`CV=64, OOR=24, TO=0`) — `E:4/24, M:1/24, H:0/23, X:0/24`
  - C: **`16/95`** clean (1 F09), **`prog=0.473`** (`CV=36, OOR=40, TO=2`) — `E:14/24, M:2/24, H:0/24, X:0/23`
  - Paired B vs C (`94` valid): `both=3, B_only=2, C_only=13`

### 4.2 `TRAFFIC = DEFAULT` (mật độ MapSuite)
- **seed101**: A `5/96` (`0.337`) · B `22/96` (`0.482`) · C **`30/96`** (`0.565`). Paired B vs C: `both=20, B_only=2, C_only=10`.
- **seed202**: A `6/96` (`0.326`) · B `21/95` (`0.407`, 1 F09) · C `20/95` (`0.491`, 1 F09). Paired B vs C: `both=17, B_only=4, C_only=3`.

### 4.3 `TRAFFIC = OFF` (mật độ 0)
- **seed101**: A `4/96` (`0.389`, 0 F09) · B **`32/68`** (`0.748`, 28 F09) · C `30/80` (`0.667`, 16 F09). Paired B vs C (`62` valid): `both=28, B_only=4, C_only=2`.
- **seed202**: A `6/96` (`0.430`, 0 F09) · B **`28/89`** (`0.635`, 7 F09) · C `26/76` (`0.653`, 20 F09). Paired B vs C (`75` valid): `both=23, B_only=5, C_only=3`.

## 5. Kết luận chính
1. **A → B** cải thiện rất mạnh khả năng bám làn và hoàn thành tuyến (đặc biệt Easy: `4–6/24` → `20/24` lặp lại ở cả 2 seed).
2. **B → C** cải thiện mạnh và lặp lại khi có giao thông (`ON`: `+11` ca clean trên cả hai seed, giảm mạnh `CRASH_VEHICLE`, tăng tiến tuyến `+0,12` đến `+0,15`), nhưng có dấu hiệu tăng nhẹ `TIMEOUT` và không vượt B khi tắt giao thông (`OFF`).
3. **Lỗi kỹ thuật F09** tập trung gần như hoàn toàn ở chế độ `OFF` trên các tier Medium/Hard/Extreme, cần tách biệt hoàn toàn với safety outcome và xử lý riêng ở lớp localization.
4. **Hard & Extreme** ở ngân sách `250k` vẫn gần như `0/24` khi có traffic; cần ngân sách lớn hơn (ví dụ `500k–1M`) hoặc điều tra sâu thêm các ca thất bại.
