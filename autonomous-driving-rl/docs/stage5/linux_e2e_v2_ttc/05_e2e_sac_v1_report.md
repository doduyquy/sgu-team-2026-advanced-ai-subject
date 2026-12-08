# Báo cáo `e2e_sac_v1` (818D Temporal Delta + DeepSets NPC + LayerNorm + Curriculum, `w=16`, `seed=101`)

- **Ngày**: 2026-12-07
- **Script mới (không sửa mã gốc)**:
  - `experiments/stage5_native_reward/train_e2e_sac_v1.py`
  - `experiments/stage5_native_reward/evaluate_e2e_sac_v1.py`
- **Run**: `runs/e2e-sac-v1-1m-w16-seed101/model` (`steps=1.000.000`, `capacity=500.000`, `workers=16`, `seed=101`, `device=cuda`, `nominal_utd=0.5`, `physics_dt_s=0.02`, `decision_repeat=5`, native reward).
- **Thông lượng**: `1.000.000` decisions / `495.008` SAC updates trong `7.395,29s` (`135,22` decisions/s, `13,52x` RTF; `opt=4.198,7s`, `roll=3.195,2s`, `f09_disc=624`).

## 1. Kết quả `VALIDATION` Traffic `ON` (96 ca, `96/96` hợp lệ, `0` F09, `0` `TIMEOUT`)

| Model / Mốc | Clean | Safety Fail (`CV/OOR/CS`) | TO | Mean Route | Easy | Medium | Hard | Extreme |
|---|---:|---|---:|---:|---|---|---|---|
| **`e2e_v1-500k`** | **`35/96`** | **`61` (`42/19/0`)** | **0** | **`0.6186`** | `17/24` (`0.901`) | **`13/24` (`0.807`)** | **`5/24` (`0.564`)** | `0/24` (`0.202`) |
| `e2e_v1-750k` | `25/96` | `71` (`48/22/1`) | 0 | `0.5682` | `17/24` (`0.850`) | `7/24` (`0.634`) | `1/24` (`0.568`) | `0/24` (`0.221`) |
| `e2e_v1-1M` | `25/96` | `71` (`44/27/0`) | 0 | `0.5211` | `16/24` (`0.818`) | `6/24` (`0.554`) | `3/24` (`0.477`) | `0/24` (`0.236`) |
| `C-1M` (MLP phẳng) | `27/96` | `69` (`44/25/0`) | 0 | `0.5523` | `18/24` (`0.935`) | `9/24` (`0.712`) | `0/24` (`0.350`) | `0/24` (`0.212`) |
| `V2-5.000` (baseline) | `46/96` | `31` (`8/22/1`) | 19 | `0.6697` | `22/24` (`0.961`) | `19/24` (`0.902`) | `5/24` (`0.517`) | `0/24` (`0.299`) |

## 2. Đối chiếu ghép cặp
- **`e2e_v1-500k` vs `C-1M` (phẳng)**: `both=15`, `e2e_v1-500k_only=20`, `C-1M_only=12`, `route_delta = +0.0663`.
- **5 ca Hard vượt sạch ở `e2e_v1-500k`**:
  - `val/Hard/SCTXrCS/geom-14/env-5101`
  - `val/Hard/XTOCS/geom-14/env-5101`
  - `val/Hard/XTOCS/geom-18/env-5101`
  - `val/Hard/XTOCS/geom-4/env-5101`
  - `val/Hard/XTOCS/geom-9/env-5101`
- **`e2e_v1-500k` vs `V2-5.000`**: `both=30`, `e2e_v1-500k_only=5`, `V2-5.000_only=16`, `route_delta = -0.0511`. Ở tier Hard, `e2e_v1-500k` đạt cùng `5/24` clean nhưng có `mean_route` cao hơn (`0.5644` vs `0.5167`) và `0` `TIMEOUT` (so với `5` của `V2-5.000`).

## 3. Chẩn đoán suy giảm sau `500k` & đề xuất `e2e_sac_v2`
- Đỉnh `35/96` xuất hiện đúng tại `500k` (cuối Stage 2, khi buffer `500k` chưa bị ghi đè). Sau `550k`, Stage 3 đẩy `Hard+Extreme` lên `60%` đồng thời bắt đầu ghi đè dữ liệu `Easy/Medium` của Stage 1 → làm tụt Medium từ `13/24` xuống `6/24`.
- Đề xuất `e2e_sac_v2`: giữ nguyên kiến trúc `AutonomousDrivingFeaturesExtractor` + 818D temporal delta, mở rộng `capacity = 1.000.000`, giữ Stage 3 cân bằng (`Easy 25%, Medium 30%, Hard 30%, Extreme 15%`), và thêm cosine LR decay (`1e-4 -> 3e-5`).
