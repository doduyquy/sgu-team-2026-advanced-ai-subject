# Báo cáo Arm C 1.000.000 decisions (`capacity=500.000`, `w=4`, `seed=101`)

- **Ngày**: 2026-12-02
- **Loại lượt chạy**: Chạy mới từ đầu (`runs/c-linux-1m-cap500k-w4-seed101/C`) do checkpoint `500k` trước đó chỉ có `SB3 model.save()` (không lưu replay buffer và trạng thái simulator/RNG).
- **Cấu hình**: Arm C (409D), `--capacity 500000`, `--workers 4`, `--steps 1000000`, `--milestone 250000`, `--learning-starts 10000`, `--seed 101`, `--device cuda`, native reward, `nominal_utd=0.5`, `physics_dt_s=0.02`, `decision_repeat=5`. Không dùng `TEST`.
- **Thông lượng**: `1.000.000` decisions / `495.000` updates trong `5.691,45s` (`175,70` decisions/s, `17,57x` RTF; `opt=1.866,58s`, `roll=3.823,73s`, `f09_disc=68`).

## 1. Kết quả `VALIDATION` Traffic `ON` (96 ca, `96/96` hợp lệ, `0` F09)

| Mốc / Model | Clean | Safety Fail (`CV/OOR/CS`) | TO | F09 | Mean Route | Easy (`Clean`, `Route`) | Medium (`Clean`, `Route`) | Hard (`Clean`, `Route`) | Extreme (`Clean`, `Route`) |
|---|---:|---|---:|---:|---:|---|---|---|---|
| `C-500k` (cùng lượt) | `20/96` | `76` (`63/13/0`) | 0 | 0 | 0.5063 | `11/24`, `0.8231` | `9/24`, `0.7332` | `0/24`, `0.3159` | `0/24`, `0.1531` |
| `C-750k` | `23/96` | `73` (`55/17/1`) | 0 | 0 | 0.5290 | `17/24`, `0.8790` | `6/24`, `0.6945` | `0/24`, `0.3526` | `0/24`, `0.1897` |
| **`C-1M`** | **`27/96`** | **`69` (`44/25/0`)** | **0** | **0** | **0.5523** | **`18/24`, `0.9348`** | **`9/24`, `0.7123`** | **`0/24`, `0.3502`** | **`0/24`, `0.2117`** |
| `C-500k` (lượt trước) | `26/96` | `70` (`53/17/0`) | 0 | 0 | 0.5126 | `17/24`, `0.8530` | `9/24`, `0.7039` | `0/24`, `0.3413` | `0/24`, `0.1521` |
| `V2-5.000` (CSV) | `46/96` | `31` (`8/22/1`) | 19 | 0 | 0.6697 | `22/24`, `0.9613` | `19/24`, `0.9017` | `5/24`, `0.5167` | `0/24`, `0.2991` |

## 2. Đối chiếu ghép cặp (`96/96` khớp tuyệt đối `case_id`)

### 2.1 `C-1M` vs `C-500k` (cùng lượt)
- `both_clean=13`, `C-1M_only=14`, `C-500k_only=7`, `neither=62`, `mean_route_delta = +0.0460`.
- **Easy/Medium mất clean (`7` ca)**:
  - `val/Easy/SCCS/geom-17/env-5101` (`OUT_OF_ROAD`, `0.969`)
  - `val/Easy/SCS/geom-6/env-5101` (`CRASH_VEHICLE`, `0.909`)
  - `val/Medium/SCXCCS/geom-11/env-5102` (`CRASH_VEHICLE`, `0.422`)
  - `val/Medium/SCXCCS/geom-15/env-5102` (`CRASH_VEHICLE`, `0.694`)
  - `val/Medium/SCXCCS/geom-16/env-5101` (`CRASH_VEHICLE`, `0.843`)
  - `val/Medium/SCXCCS/geom-18/env-5101` (`OUT_OF_ROAD`, `0.372`)
  - `val/Medium/SCXCS/geom-3/env-5101` (`OUT_OF_ROAD`, `0.694`)
- **Hard/Extreme cải thiện**: `0` ca thêm clean; các ca tăng `route_completion` lớn nhất:
  - `val/Hard/XTOCS/geom-9/env-5102`: `0.114 -> 0.638` (`+0.524`)
  - `val/Hard/XTOCS/geom-9/env-5101`: `0.117 -> 0.377` (`+0.260`)
  - `val/Hard/SCXOCS/geom-13/env-5101`: `0.249 -> 0.481` (`+0.232`)
  - `val/Extreme/SCXOCrTYCS/geom-18/env-5102`: `0.057 -> 0.282` (`+0.225`)
  - `val/Extreme/SCTXORyCCS/geom-3/env-5102`: `0.087 -> 0.311` (`+0.225`)
  - `val/Extreme/SCTXORyCCS/geom-18/env-5102`: `0.054 -> 0.275` (`+0.221`)
  - `val/Hard/SCXOCS/geom-8/env-5101`: `0.198 -> 0.409` (`+0.211`)
  - `val/Hard/XTOCS/geom-18/env-5102`: `0.154 -> 0.335` (`+0.180`)

### 2.2 `C-1M` vs `V2-5.000`
- `both_clean=24`, `C-1M_only=3` (`Easy/SCS/geom-10/env-5101`, `Easy/SCSS/geom-8/env-5102`, `Medium/SCXCCS/geom-15/env-5101`), `V2_only=22` (`17` Easy/Medium + `5` Hard), `mean_route_delta = -0.1174`.
- `C-1M` đạt `0` `TIMEOUT` (so với `19` của `V2-5.000`) và vượt `V2-5.000` về tiến tuyến ở `Hard/XTOCS/geom-9/env-5102` (`+0.529`), `Hard/XTOCS/geom-18/env-5102` (`+0.187`), `Hard/SCTXrCS/geom-9/env-5101` (`+0.135`).

## 3. Kết luận & bước tiếp theo
- Tín hiệu cải thiện từ `500k -> 750k -> 1M` là rõ và đơn điệu (`20 -> 23 -> 27` clean, `mean_route 0.506 -> 0.552`, `CV 63 -> 44`, `0` F09, `0` TO), nhưng `Hard/Extreme` vẫn `0/24` clean ở 1M single-learner.
- Ưu tiên tiếp theo trước khi đổi recipe: lặp lại đúng cấu hình này bằng `seed 202` (`c-linux-1m-cap500k-w4-seed202`).
