# Roadster 4 vòi · DQN tự đáp & lộn vòng

```
Roadster_4_Voi_DQN.html      giao diện (giữ thiết kế gốc), nạp 4 file JS bên dưới
js/roadster_core.js          lõi mô phỏng: vật lý, tiếp xúc, quan sát 9 chiều, phần thưởng (không DOM)
js/roadster_policy.js        mạng Q chỉ suy luận (forward + argmax)
js/roadster_weights.js       SINH TỰ ĐỘNG bởi Python: trọng số + tham số train + lịch sử + kết quả test
js/roadster_weights.json     cùng nội dung, để nạp bằng nút "Nạp file trọng số"
js/roadster_ui.js            vẽ canvas, kéo đặt xe, van thủ công, hiển thị mạng/tham số, kiểm tra 100 lượt
python/roadster_env.py       bản sao NumPy vector hóa của roadster_core.js (phải giữ khớp 1-1)
python/train_dqn.py          Double DQN offline, chỉ cần NumPy
python/check_parity.py       so kết quả Python ↔ JS trên 100 ca test (cần Node.js)
tools/parity_check.js        phần JS của phép so khớp
```
https://ducphuoc2408.github.io/Autonomous-flying-car-landing-simulator-by-RL-/
## Quy trình huấn luyện

### 1. Chuẩn bị

1. Cài Python 3 và NumPy; Node.js cần thiết để kiểm tra khớp Python ↔ JavaScript.
2. Chạy lệnh từ thư mục gốc dự án.
3. Nếu thay đổi vật lý hoặc phần thưởng, sửa đồng thời `python/roadster_env.py` và
   `js/roadster_core.js`, rồi kiểm tra parity trước và sau khi train.

### 2. Chọn luồng train

**Train từ đầu**

```bash
cd python
pip install numpy
python train_dqn.py --steps 6000000 --seed 42 --out roadster_weights
```

Lệnh trên tạo mạng mới với seed 42 và huấn luyện tối đa 6 triệu bước. Không dùng
`--resume` khi muốn khởi tạo mạng ngẫu nhiên mới.

**Train tiếp từ mạng hiện có**

```bash
cd python
python train_dqn.py --resume ../js/roadster_weights.json --steps 14000000 --target 97 --out roadster_weights
```

Lệnh trên train tiếp tối đa 14 triệu bước bổ sung. Trainer dừng sớm khi test seed
20000 đạt ít nhất 97% cho cả:

- `success`: ca đạt yêu cầu;
- `safe`: ca đáp an toàn;
- `zone`: ca đáp trong vùng xanh `|x| ≤ 3 m`;
- `flip_success / flip_cases`: ca lộn vòng đạt yêu cầu.

`--steps` ở chế độ resume là giới hạn số bước **bổ sung**, không phải tổng bước
của mạng. Dùng `--out ten_khac` để ghi checkpoint ra file khác thay vì ghi đè
mạng đang dùng.

### 3. Theo dõi và chọn checkpoint

- 64 môi trường NumPy chạy song song; mỗi quyết định giữ tổ hợp van trong 12 bước
  vật lý, tương đương 0,1 s.
- Curriculum mở dần miền thả trong 35% bước đầu; ca bắt buộc lộn vòng xuất hiện
  từ nửa sau curriculum.
- Mỗi 100.000 bước, trainer đánh giá tham lam trên 100 ca validation seed 10000.
- Checkpoint được cập nhật theo tổng điểm
  `success + safe + zone + flip_success + 0,001 × avg_return`.
- Sau mỗi đánh giá, trainer kiểm tra test seed 20000. Khi đủ target, mạng hiện tại
  được làm tròn 6 chữ số có nghĩa, đánh giá lại và lưu nếu vẫn đạt target.

### 4. Kiểm tra kết quả

```bash
cd python
python check_parity.py
```

Lệnh này chạy cùng 100 ca test bằng Python và JavaScript, rồi báo số lượt cùng
kết cục/số bước và sai lệch lớn nhất. Chỉ dùng checkpoint khi Python/JS có cùng
kết quả và không có sai lệch kết cục.

### 5. Nạp checkpoint vào giao diện

1. Mở lại `Roadster_4_Voi_DQN.html`.
2. Trang tự nạp `js/roadster_weights.js`.
3. Có thể dùng nút **Nạp file trọng số** để nạp file `.json` hoặc `.js` khác.
4. Dùng **Kiểm tra 100 lượt** để chạy lại test seed 20000 bằng lõi JavaScript.

Trainer ghi `js/roadster_weights.json` và `js/roadster_weights.js` cùng nội dung,
kèm trọng số, tham số train, lịch sử, validation và test.

Checkpoint kèm theo là mạng train tiếp từ checkpoint 6 triệu bước, thêm 7,2 triệu bước,
dừng sớm tại 7.200.000 bước bổ sung. Test seed 20000: **99/100 thành công**, **99/100
đáp an toàn**, **98/100 vào vùng xanh**, **32/32 ca lộn vòng**.

## Nhiệm vụ

* Thả từ trọng tâm < 17 m: đáp an toàn trong **5 s**.
* Thả từ trọng tâm ≥ 17 m: **lộn đủ một vòng** (|θ tích lũy| ≥ 340°) rồi đáp an toàn trong **7 s**.
  (Với vòi nâng 9.000 N một vòng mất tối thiểu ≈ 1,9 s và xe mất ≈ 14 m/s, nên lộn + đáp trong 5 s
  gần như không khả thi; giới hạn 7 s cho ca lộn là lựa chọn đã thống nhất.)
* Đáp an toàn: |vy| < 1 m/s, |vx| < 0,5 m/s, |góc| < 5°, |ω| < 0,2 rad/s, chỉ bánh chạm đất.

## Mạng & thuật toán

* MLP **9 → 128 → 128 → 16**, ReLU, đầu ra tuyến tính = Q của 16 tổ hợp van (bit i = van i+1).
* Quan sát: `[x/10, h/15, vx/10, vy/10, sinθ, cosθ, ω/5, lộn vòng còn thiếu, t/T]`.
* Double DQN, Huber, Adam (lr 5e-4 → 5e-5), γ 0,99, 3-step return, batch 256, replay 1 triệu,
  target sao chép mỗi 2.000 cập nhật, ε 1 → 0,02 trong 40% số bước, 64 môi trường song song.
* Curriculum chỉ thay đổi **phân phối trạng thái thả** (35% bước đầu: gần, thấp, ít nghiêng → toàn miền;
  ca lộn vòng xuất hiện từ nửa sau). Không có bộ điều khiển mẫu, dữ liệu giáo viên hay luật viết tay.

## Phần thưởng (sửa trong `python/roadster_env.py` → `REWARD`, `SHAPING`)

| Thành phần | Giá trị |
|---|---|
| Đáp an toàn | +100 |
| Hai bánh trong vùng xanh \|x\| ≤ 3 m | +100 |
| Đáp ngoài vùng xanh | −5 × số mét vượt khỏi vùng |
| Đã lộn vòng (ca bắt buộc) / bỏ lộn | +100 / −60 |
| Đáp nhanh | +40 × (T − t)/T |
| Va chạm | −30 − 2(vx²+vy²) − 10(1−cosθ) − 5\|ω\| |
| Hết giờ / vượt biên | −150 / −150 |
| Mỗi giây bay / mỗi % khí | −2 / −0,1 |
| Shaping Φ | −5·khoảng cách − 3·\|v\| − [không lộn] (5\|ω\| + 20(1−cosθ)) + [bắt buộc] 60·tiến độ lộn |

Reward học = 0,01 × (r + γΦ(s′) − Φ(s)), Φ(kết thúc) = 0.

**Khi sửa vật lý hoặc phần thưởng, sửa đồng thời `roadster_env.py` và `roadster_core.js`, rồi chạy
`check_parity.py`.** Giao diện từ chối mô hình nếu T_MAX / H_FLIP không khớp lõi JS.

## Mở rộng vùng thả (đã đặt sẵn: x ±20 m, cao tới 24 m)

| Muốn đổi | Sửa ở đâu |
|---|---|
| Miền thả khi train (x, độ cao, góc, tỷ lệ ca lộn vòng) | `python/train_dqn.py` → `DEFAULT['starts']` |
| Biên ngang / trần (kết thúc lượt khi vượt) | `HALF_WIDTH`, `CEILING` trong **cả** `python/roadster_env.py` và `js/roadster_core.js` |
| Giới hạn kéo xe / thanh độ cao trên giao diện | `js/roadster_ui.js` (dòng `clamp(p.x - dragOffset.x …)`), `max` của `#height` trong HTML |
| Có bắt buộc bay về vùng xanh hay không | `REWARD['zone']` và `SHAPING['dist']` trong `roadster_env.py` (+ `roadster_core.js`) |

Biên phải rộng hơn miền thả (đang là ±24 m, trần 28 m) để xe thả ở x = ±20 m hoặc cao 24 m còn chỗ cơ động.
Miền rộng khó hơn nhiều: dùng `--resume` với `--steps 14000000 --target 97` để train tiếp
đến khi đạt mục tiêu, rồi chạy `check_parity.py`.
