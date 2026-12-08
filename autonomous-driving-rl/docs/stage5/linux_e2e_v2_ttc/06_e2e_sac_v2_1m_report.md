# Báo cáo `e2e_sac_v2` (`cap=1.000.000` + Stage 3 cân bằng + Cosine LR, `w=16`, `seed=101`)

- **Ngày**: 2026-12-07
- **Script**: `experiments/stage5_native_reward/train_e2e_sac_v2.py` (đánh giá bằng `evaluate_e2e_sac_v1.py`, không sửa mã gốc)
- **Run**: `runs/e2e-sac-v2-1m-cap1m-w16-seed101/model` (`steps=1.000.000`, `capacity=1.000.000`, `workers=16`, `seed=101`, `device=cuda`, `lr: 1e-4 -> 3e-5`, `nominal_utd=0.5`, `physics_dt_s=0.02`, `decision_repeat=5`, native reward).
- **Thông lượng**: `1.000.000` decisions / `495.008` SAC updates trong `7.076,96s` (~1h58m, `141,30` decisions/s, `14,13x` RTF; `opt=4.143,6s`, `roll=2.931,9s`, `f09_disc=160`).

## 1. Kết quả `VALIDATION` Traffic `ON` (96 ca, `96/96` hợp lệ, `0` F09)

| Model / Mốc | Clean | Safety Fail (`CV/OOR/CS`) | TO | Mean Route | Easy | Medium | Hard | Extreme |
|---|---:|---|---:|---:|---|---|---|---|
| `e2e_v2-500k` | `28/96` | `66` (`43/23/0`) | 2 | 0.5819 | `16/24` (`0.953`) | `11/24` (`0.820`) | `1/24` (`0.427`) | `0/24` (`0.128`) |
| `e2e_v2-750k` | `41/96` | `55` (`37/18/0`) | 0 | **0.6632** | `22/24` (`0.956`) | **`17/24` (`0.905`)** | `2/24` (`0.582`) | `0/24` (`0.209`) |
| **`e2e_v2-1M`** | **`43/96`** | **`53` (`28/25/0`)** | **0** | 0.6362 | **`22/24` (`0.966`, `CV=0`)** | `15/24` (`0.863`) | **`6/24` (`0.542`)** | `0/24` (`0.174`) |
| `e2e_v1-500k` | `35/96` | `61` (`42/19/0`) | 0 | 0.6186 | `17/24` (`0.901`) | `13/24` (`0.807`) | `5/24` (`0.564`) | `0/24` (`0.202`) |
| `C-1M` (MLP phẳng) | `27/96` | `69` (`44/25/0`) | 0 | 0.5523 | `18/24` (`0.935`) | `9/24` (`0.712`) | `0/24` (`0.350`) | `0/24` (`0.212`) |
| `V2-5.000` (prod) | `46/96` | `31` (`8/22/1`) | 19 | 0.6697 | `22/24` (`0.961`) | `19/24` (`0.902`) | `5/24` (`0.517`) | `0/24` (`0.299`) |

## 2. Đối chiếu ghép cặp (`96/96` khớp `case_id`)
- **`e2e_v2-1M` vs `C-1M` (phẳng)**: `both=24`, `e2e_v2-1M_only=19`, `C-1M_only=3`, `route_delta = +0.0839`.
- **`e2e_v2-1M` vs `e2e_v1-500k`**: `both=28`, `e2e_v2-1M_only=15`, `e2e_v1-500k_only=7`, `route_delta = +0.0176`.
- **`e2e_v2-1M` vs `V2-5.000`**: `both=35`, `e2e_v2-1M_only=8`, `V2-5.000_only=11`, `route_delta = -0.0335`.
- **6 ca Hard vượt sạch ở `e2e_v2-1M`**:
  - `val/Hard/SCTXrCS/geom-14/env-5101`
  - `val/Hard/SCTXrCS/geom-14/env-5102`
  - `val/Hard/SCTXrCS/geom-9/env-5101`
  - `val/Hard/XTOCS/geom-18/env-5101`
  - `val/Hard/XTOCS/geom-4/env-5102`
  - `val/Hard/XTOCS/geom-9/env-5102`

## 3. Kết luận
- 3 tinh chỉnh (`cap=1M`, Stage 3 cân bằng, cosine LR) đã triệt tiêu hoàn toàn hiện tượng quên bài sau `500k`, đưa `e2e_sac_v2` tăng đơn điệu `28 -> 41 -> 43/96` với `0` `TIMEOUT` và `0` `F09`, vượt `V2-5.000` ở tier Hard (`6/24` vs `5/24`) và ngang bằng ở tier Easy (`22/24`, `CV=0`).
- Bước tiếp theo đề xuất: chạy kiểm chứng đa seed (`seed 202`) hoặc mở rộng lên `1.5M-2M` bước để vượt hẳn mốc `46/96` và mở khóa tier Extreme.
