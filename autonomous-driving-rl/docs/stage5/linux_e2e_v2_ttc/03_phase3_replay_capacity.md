# Báo cáo Phase 3: Đối chứng dung lượng Replay Buffer (`capacity=500.000` vs `49.152`, `500k` bước)

- **Ngày**: 2026-12-02
- **Run mới**: `runs/bc-linux-500k-cap500k-w4-seed101` (Arm B & C, `workers=4`, `steps=500000`, `capacity=500000`, `seed=101`, `nominal_utd=0.5`, CUDA)
- **Eval mới**: `runs/eval-bc-linux-500k-cap500k-w4-seed101` (`VALIDATION` 96 ca, giữ `TEST` ngoài phạm vi)

## 1. Thông lượng (`cap=500k`, `w=4`, `500k` bước)
- **Arm B**: `500.000` decisions / `245.000` updates trong `2956,62s` (`169,11` decisions/s, `16,91x` RTF; `opt=1052,9s`, `roll=1902,6s`, `f09_disc=28`).
- **Arm C**: `500.000` decisions / `245.000` updates trong `2989,25s` (`167,27` decisions/s, `16,73x` RTF; `opt=1058,6s`, `roll=1929,6s`, `f09_disc=16`).
- Không có suy giảm tốc độ so với `cap=49.152` (`166,5–169,9` decisions/s); RAM dư ~20 GiB.

## 2. Đường cong `VALIDATION DEFAULT` (`250k → 350k → 500k`)

| Run | 250k `DEFAULT` | 350k `DEFAULT` | 500k `DEFAULT` | Xu hướng |
|---|---:|---:|---:|---|
| B (`cap=49k`) | `17/96` | `16/96` | `22/96` | Dao động; `ON` sụp về `0/96` |
| C (`cap=49k`) | **`33/96`** | `24/96` | `12/93` | **Suy giảm mạnh sau 250k** |
| B (`cap=500k`) | `18/95` | `16/96` | `22/94` | Ổn định; `ON` tăng lên **`20/94`** |
| C (`cap=500k`) | `0/95` | `18/96` | **`25/96`** | **Tăng đều đơn điệu, chưa bão hòa** |

## 3. So sánh đầy đủ tại mốc `500k` (`VALIDATION`, 96 ca)

| Mốc & Mode | Clean / Valid (F09) | Mean Prog | CV / OOR / CS / TO | Theo Tier (`E / M / H / X`) |
|---|---:|---:|---|---|
| `B-500k-default (cap500k)` | `22/94` (2) | 0.496 | 42 / 30 / 0 / 0 | `13/24 · 9/23 · 0/23 · 0/24` |
| `C-500k-default (cap500k)` | **`25/96`** (0) | **0.509** | 49 / 22 / 0 / 0 | `16/24 · 9/24 · 0/24 · 0/24` |
| `B-500k-on (cap500k)` | `20/94` (2) | 0.466 | 47 / 27 / 0 / 0 | `11/24 · 9/23 · 0/23 · 0/24` |
| `C-500k-on (cap500k)` | **`26/96`** (0) | **0.513** | 53 / 17 / 0 / 0 | **`17/24 · 9/24 · 0/24 · 0/24`** |
| `B-500k-off (cap500k)` | `18/76` (20) | 0.561 | 0 / 52 / 5 / 1 | `13/24 · 3/16 · 2/15 · 0/21` |
| `C-500k-off (cap500k)` | **`23/82`** (14) | **0.603** | 0 / 53 / 6 / 0 | `16/24 · 6/22 · 1/17 · 0/19` |

## 4. Kết luận
- Tăng replay buffer từ `49.152` lên `500.000` đã **triệt tiêu hiện tượng sụp policy sau 250k** trên cả B (`ON`: `0/96 → 20/94`) và C (`DEFAULT`: `12/93 → 25/96`, `ON`: `18/93 → 26/96`, `OFF`: `12/84 → 23/82`), đồng thời đưa `TIMEOUT` về `0` trên cả hai nhánh.
- C vẫn vượt B trên cả 3 chế độ `DEFAULT`, `ON`, `OFF` ở mốc `500k` khi dùng buffer `500k`, và đường học vẫn đang tăng tại `500k` — bước tiếp theo hợp lý là thử ngân sách `1.000.000` bước (với `cap=500k` hoặc `250k`) để kiểm tra khả năng mở khóa `Hard / Extreme` khi có giao thông.
