# Báo cáo `e2e_sac_v2` lượt `2M` bước (`cap=1.500.000`, `w=16`, `seed=101`)

- **Ngày**: 2026-12-07
- **Run**: `runs/e2e-sac-v2-2m-cap1.5m-w16-seed101/model` (`steps=2.000.000`, `capacity=1.500.000`, `workers=16`, `seed=101`, `device=cuda`, `lr: 1e-4 -> 2e-5`, `nominal_utd=0.5`, `physics_dt_s=0.02`, `decision_repeat=5`).
- **Thông lượng**: `2.000.000` decisions / `995.008` SAC updates trong `13.820,45s` (~3h50m, `144,71` decisions/s, `14,47x` RTF; `opt=8.319,9s`, `roll=5.499,2s`, `f09_disc=576`).

## 1. Kết quả `VALIDATION` Traffic `ON` (96 ca, `96/96` hợp lệ, `0` F09)

| Model / Mốc | Clean | Safety Fail (`CV/OOR/CS`) | TO | Mean Route | Easy | Medium | Hard | Extreme |
|---|---:|---|---:|---:|---|---|---|---|
| `2M-run — 1M` | `29/96` | `67` (`35/31/1`) | 0 | 0.5600 | `16/24` (`0.853`) | `11/24` (`0.717`) | `2/24` (`0.481`) | `0/24` (`0.189`) |
| `2M-run — 1.5M` | `40/96` | `56` (`44/12/0`) | 0 | 0.6484 | **`23/24` (`0.976`)** | `16/24` (`0.866`) | `1/24` (`0.535`) | `0/24` (`0.217`) |
| `2M-run — 2M` | `39/96` | `48` (`38/9/1`) | 9 | 0.6281 | `18/24` (`0.958`) | **`19/24` (`0.918`)** | `2/24` (`0.482`) | `0/24` (`0.155`) |
| **`1M-run — 1M` (đỉnh tổng)** | **`43/96`** | **`53` (`28/25/0`)** | **0** | 0.6362 | `22/24` (`0.966`) | `15/24` (`0.863`) | **`6/24` (`0.542`)** | `0/24` (`0.174`) |
| `V2-5.000` (baseline) | `46/96` | `31` (`8/22/1`) | 19 | 0.6697 | `22/24` (`0.961`) | `19/24` (`0.902`) | `5/24` (`0.517`) | `0/24` (`0.299`) |

## 2. Chẩn đoán trần hiệu năng
- Công thức pure SAC + `native_metadrive` reward (`e2e_v2`) chạm trần tổng thể quanh **`40–43/96`** (`0/24` Extreme).
- Bám làn đã gần hoàn thiện ở `1.5M–2M` (`OOR` giảm mạnh còn `9` ca ở `2M`; Easy đạt `23/24`, Medium đạt `19/24` ở `60,4 km/h`).
- Toàn bộ nút nghẽn còn lại tập trung vào **`CRASH_VEHICLE` (`28–38` ca)** tại các nút giao đông xe Hard/Extreme. Hướng tiếp theo hiệu quả nhất là bổ sung **Lá chắn An toàn TTC ngắn hạn** (Hướng B) hoặc fine-tune ngắn với tín hiệu phạt rủi ro va chạm/TTC.
