# Báo cáo Phase 6: Hybrid E2E SAC v2 + Public-Contract 2D TTC Safety Shield

- **Ngày**: 2026-12-08
- **Script mới (không sửa mã gốc, 100% `AgentInputV1` công khai)**:
  `experiments/stage5_native_reward/evaluate_e2e_ttc_shield.py`
- **Cơ chế**: Giữ nguyên vô lăng & quyết định vượt/bám làn của `e2e_sac_v2`; chỉ can thiệp dọc (ga/phanh) bằng mô hình theo dõi làn (RSS) + quét quỹ đạo 2D TTC (`0,1–2,2s`) từ `traffic_context.actors_array` + `ego_motion`, kèm tùy chọn giới hạn tốc độ vùng đông xe (`dense_speed_cap_mps = 9.0` khi `active_count >= 5` hoặc `overflow > 0`).

## 1. Kết quả `VALIDATION` Traffic `ON` (96 ca, giữ `TEST` khóa chặt)

| Model | Clean / Valid (`F09`) | Safety Fail (`CV/OOR/CS`) | TO | Mean Route | Easy | Medium | Hard | Extreme |
|---|---:|---|---:|---:|---|---|---|---|
| **`v2-2m + TTC + cap9`** | **`51/96` (`0`)** | **`27` (`12/15/0`)** | 18 | **0.7053** | `21/24` (`0.941`) | `18/24` (`0.907`) | **`12/24` (`0.722`)** | `0/24` (`0.251`) |
| **`v2-1m + Pure TTC`** | **`50/95` (`1`)** | `42` (`11/31/0`) | **3** | **0.7073** | `19/24` (`0.895`) | **`22/24` (`0.957`)** | `9/24` (`0.645`) | `0/23` (**`0.316`**) |
| `v2-1m + TTC + cap9` | `50/96` (`0`) | `34` (`13/21/0`) | 12 | 0.7043 | `19/24` (`0.895`) | `21/24` (`0.949`) | `10/24` (`0.668`) | `0/24` (`0.305`) |
| `v2-2m + Pure TTC` | `49/95` (`1`) | `32` (`13/19/0`) | 14 | 0.6984 | `21/24` (`0.941`) | `18/24` (`0.907`) | `10/23` (`0.721`) | `0/24` (`0.226`) |
| `v2-1.5m + TTC + cap9` | `48/96` (`0`) | `35` (`16/19/0`) | 13 | 0.6813 | `22/24` (`0.940`) | `17/24` (`0.831`) | `9/24` (`0.651`) | `0/24` (`0.304`) |
| `V2-5.000` (baseline prod) | `46/96` (`0`) | `31` (`8/22/1`) | 19 | 0.6697 | `22/24` (`0.961`) | `19/24` (`0.902`) | `5/24` (`0.517`) | `0/24` (`0.299`) |

## 2. Đối chiếu ghép cặp `v2-2m + TTC + cap9` vs `V2-5.000`
- `both_clean = 35`, **`v2-2m+TTC+cap9_only = 16`**, `V2-5.000_only = 11`, **`mean_route_delta = +0.0356`**.
- **12 ca Hard vượt sạch** ở `v2-2m + TTC + cap9`:
  `SCTXrCS/geom-14/env-5101`, `SCTXrCS/geom-14/env-5102`, `SCTXrCS/geom-9/env-5102`, `SCXOCS/geom-13/env-5101`, `SCXOCS/geom-17/env-5102`, `XTOCS/geom-14/env-5101`, `XTOCS/geom-14/env-5102`, `XTOCS/geom-18/env-5102`, `XTOCS/geom-4/env-5101`, `XTOCS/geom-4/env-5102`, `XTOCS/geom-9/env-5101`, `XTOCS/geom-9/env-5102`.
- Toàn bộ 48 ca Easy + Medium có **`0` va chạm xe (`CV = 0`)**.
