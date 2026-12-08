# Báo cáo Nghiệm thu Chính thức trên Tập Khóa `TEST` (`60` ca Traffic `ON`)

- **Ngày**: 2026-12-08
- **Ứng viên khóa từ `VALIDATION ON`**: `e2e_sac_v2` (`2M` bước, `cap=1.5M`, `w=16`, `seed=101`) + **2D TTC Longitudinal Safety Shield (`dense_speed_cap_mps=9.0`, 100% `AgentInputV1` công khai)**.
- **Checkpoint**: `runs/e2e-sac-v2-2m-cap1.5m-w16-seed101/model/step-2000000.zip`
- **Model SHA-256**: `008c990c358a950b64a78bd46ae281cdba96dee36394b901b3160654ea15e6db`
- **Giao thức**: Đánh giá 1 lần duy nhất sau khi khóa cấu hình trên `VALIDATION ON` (`51/96 = 53.1%`), `60/60` khớp tuyệt đối `case_id` với `results/stage5/final-sac-evaluation-recovery/test-on.csv`.

## 1. Kết quả tổng thể `TEST` Traffic `ON` (`60` ca)

| Model | Clean / Valid (`F09`) | Safety Fail (`CV/OOR/CS`) | TO | Mean Route |
|---|---:|---|---:|---:|
| **`v2-2m + TTC + cap9` (Mới)** | **`31/60` (`51.7%`, `0` F09)** | **`20` (`8 / 12 / 0`)** | 9 | **`0.7415`** |
| `V2-5.000` (Baseline sản phẩm) | `19/60` (`31.7%`, `0` F09) | `35` (`7 / 28 / 0`) | 6 | `0.5533` |

## 2. Chi tiết theo Tier (`15` ca / tier)

| Tier | `V2-5.000` (`Clean`, `Route`, `Spd`) | **`v2-2m + TTC + cap9` (`Clean`, `Route`, `Spd`)** |
|---|---|---|
| **Easy** | `12/15`, `0.8616`, `33.0 km/h` | **`13/15`, `0.9847`, `42.9 km/h`** (`CV=0, OOR=2, TO=0`) |
| **Medium** | `7/15`, `0.7080`, `33.4 km/h` | **`10/15`, `0.9021`, `43.0 km/h`** (`CV=2, OOR=3, TO=0`) |
| **Hard** | `0/15`, `0.3222`, `23.4 km/h` | **`8/15`, `0.7723`, `22.4 km/h`** (`CV=3, OOR=3, TO=1`) |
| **Extreme** | `0/15`, `0.3215`, `12.7 km/h` | `0/15`, `0.3069`, `11.9 km/h` (`CV=3, OOR=4, TO=8`) |

## 3. Đối chiếu ghép cặp (`60/60` ca)
- `both_clean = 17`
- **`NEW_only = 14`**
- `V2-5.000_only = 2`
- `neither = 27`
- **`mean_route_delta = +0.1882`**
- **8 ca `TEST Hard` vượt sạch**:
  - `test/Hard/SCTXrCS/geom-1/env-9102`
  - `test/Hard/SCTXrCS/geom-1/env-9104`
  - `test/Hard/SCTXrCS/geom-1/env-9105`
  - `test/Hard/SCXOCS/geom-2/env-9101`
  - `test/Hard/XTOCS/geom-19/env-9101`
  - `test/Hard/XTOCS/geom-19/env-9102`
  - `test/Hard/XTOCS/geom-19/env-9103`
  - `test/Hard/XTOCS/geom-19/env-9104`

## 4. Kết luận
- Mô hình mới đạt khả năng tổng quát hóa gần như không suy giảm từ `VALIDATION` (`53.1%`) sang `TEST` (`51.7%`), vượt `V2-5.000` `+12` ca clean (`+63%` tương đối), `+18.8` điểm % tiến tuyến, giảm `43%` lỗi an toàn và mở khóa `8/15` (`53.3%`) bản đồ Hard trên tập `TEST` chưa từng thấy (so với `0/15` của `V2-5.000`).
