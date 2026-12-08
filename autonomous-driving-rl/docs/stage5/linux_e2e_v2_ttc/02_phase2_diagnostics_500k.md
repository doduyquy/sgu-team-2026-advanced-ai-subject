# Báo cáo Phase 2: Chẩn đoán F09 / Timeout, Mở rộng Worker (`w=4`) & Ngân sách `500k` (B vs C)

- **Ngày**: 2026-12-01
- **Run mới**: `runs/bc-linux-500k-w4-seed101` (Arm B & C, `workers=4`, `steps=500000`, `capacity=49152`, `seed=101`, `nominal_utd=0.5`, CUDA)
- **Eval mới**: `runs/eval-bc-linux-500k-w4-seed101` (`VALIDATION` 96 ca, giữ `TEST` ngoài phạm vi)

## 1. Chẩn đoán F09 (`OFF`) và `TIMEOUT` ở Arm C (`ON`) từ dữ liệu 2 seed (`seed101` & `seed202`)
- **Lỗi F09 (`OFF`)**: Tổng `71` ca qua 4 lượt chạy (`seed101`: B=28, C=16; `seed202`: B=7, C=20). 100% là `TaskContextLocalizationError`, lặp lại có hệ thống trên các hình học có nút giao `X`/`T`/`O` (`val/Medium/SCXCS/geom-16/env-5101` [4/4], `val/Medium/SCXCCS/geom-16/env-5101` [4/4], `SCTXORyCCS`, `SCTXrCS`, `CrXROSTR`, `SCXOCS`, `SCXOCrTYCS`).
- **Arm C `TIMEOUT` (`ON`)**: `8` ca ở `seed101`, `2` ca ở `seed202`. Tất cả đều đạt tốc độ hành trình bình thường (`max_spd 43–67 km/h`) rồi giảm/dừng gần nút giao có NPC (`mean_spd 0,8–7,2 km/h`, tiến tuyến `0,35–0,63`). Trên đúng 10 ca đó, Arm B có `7` `CRASH_VEHICLE`, `2` `OUT_OF_ROAD`, `1` `CRASH_SIDEWALK` (`0/10` clean).

## 2. Mở rộng thông lượng (`w=4` vs `w=2`)

| Cấu hình | Nhánh | Steps / Updates | Elapsed (s) | Decisions/s | RTF/nhánh | Opt wall (s) | Rollout wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `w=2` (3 nhánh song song, `seed101`) | B / C | 250k / 120k | 1980 / 1915 | 126.3 / 130.6 | 12.6x / 13.1x | 604 / 608 | 1376 / 1306 |
| `w=4` (2 nhánh song song, `500k`) | B | 500k / 245k | 3002.64 | **166.52** | **16.65x** | 1074.33 | 1927.25 |
| `w=4` (2 nhánh song song, `500k`) | C | 500k / 245k | 2942.54 | **169.92** | **16.99x** | 1075.46 | 1866.05 |

Với `w=4`, tốc độ mỗi nhánh tăng `+29%` và cả 4 tier (`Easy/Medium/Hard/Extreme`) nhận chính xác `125.000` decisions mỗi tier.

## 3. Kết quả `VALIDATION` (`bc-linux-500k-w4-seed101`, 96 ca)

| Mốc & Mode | Clean / Valid (F09) | Mean Prog | CV / OOR / CS / TO | Theo Tier (`E / M / H / X`) |
|---|---:|---:|---|---|
| `B-250k-default` | `17/96` (0) | 0.512 | 13 / 57 / 4 / 5 | `9/24 · 8/24 · 0/24 · 0/24` |
| `C-250k-default` | **`33/96`** (0) | **0.557** | 38 / 25 / 0 / 0 | **`21/24 · 12/24 · 0/24 · 0/24`** |
| `B-350k-default` | `16/96` (0) | 0.388 | 36 / 42 / 0 / 2 | `16/24 · 0/24 · 0/24 · 0/24` |
| `C-350k-default` | `24/96` (0) | 0.442 | 42 / 30 / 0 / 0 | `21/24 · 3/24 · 0/24 · 0/24` |
| `B-500k-default` | `22/96` (0) | 0.492 | 42 / 31 / 1 / 0 | `22/24 · 0/24 · 0/24 · 0/24` |
| `C-500k-default` | `12/93` (3) | 0.384 | 34 / 44 / 0 / 3 | `8/24 · 4/24 · 0/21 · 0/24` |
| `B-500k-on` | `0/96` (0) | 0.396 | 51 / 44 / 1 / 0 | `0/24 · 0/24 · 0/24 · 0/24` |
| `C-500k-on` | **`18/93`** (3) | **0.451** | 40 / 32 / 0 / 3 | `14/24 · 4/24 · 0/21 · 0/24` |
| `B-500k-off` | **`49/95`** (1) | **0.741** | 0 / 39 / 7 / 0 | **`22/24 · 15/24 · 7/24 · 5/23`** |
| `C-500k-off` | `12/84` (12) | 0.450 | 0 / 67 / 5 / 0 | `8/24 · 3/20 · 1/18 · 0/22` |

## 4. Phân tích nguyên nhân & giả thuyết tiếp theo
- **Arm B (`500k`)**: Mở khóa được cả `Hard` (`7/24`) và `Extreme` (`5/23`) khi tắt giao thông (`OFF: 49/95`, chỉ `1` F09), chứng minh năng lực bám hình học của 343D là rất mạnh ở 500k; nhưng khi bật giao thông (`ON`), B rơi xuống `0/96` vì thiếu thông tin NPC tường minh.
- **Arm C (`250k → 500k`)**: Đạt đỉnh `33/96` tại `250k` (`actor_loss = -49.8`), sau đó suy giảm rõ rệt ở `350k` (`24/96`, `actor_loss = -42.5`) và `500k` (`12/93`, `actor_loss = -29.2`, `OFF OOR = 67`). Giả thuyết mạnh nhất là **replay buffer `49.152` quá nhỏ** (ghi đè >10 lần trong 500k bước, so với `1M` trong paper MetaDrive), gây quên phân phối bám làn ở ngân sách dài.
- **Thí nghiệm tiếp theo ưu tiên cao nhất**: So sánh kiểm soát trên Arm C giữa `capacity=49152` (đã có) với `capacity=262144` / `500000` ở cùng `seed=101`, `w=4`, `500k` bước để kiểm chứng hiệu ứng dung lượng replay buffer.
