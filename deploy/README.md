# Triển khai CV-Agent trên Linux

Dùng một tài khoản SSH có quyền chạy Docker và một máy có Git, Bash, flock,
Docker Engine, Compose v2 và systemd. Thư mục `~/cv-agent` chứa checkout ở `repo/`
và dữ liệu độc lập ở `shared/`. Thực hiện các lệnh dưới đây bằng cùng tài khoản sẽ chạy timer.

## Clone và chạy lần đầu

```bash
docker info --format '{{.ServerVersion}}'
docker compose version

umask 077
mkdir -p ~/cv-agent/shared/data
cd ~/cv-agent
git clone --branch main https://github.com/Luan1511/CV-Agent.git repo
touch shared/app.env
chmod 600 shared/app.env
nano shared/app.env
```

Thêm `NVIDIA_API_KEY=` và giá trị khóa vào `shared/app.env` để chạy phân tích và
lập kế hoạch. Có thể để trống file để thử giao diện minh họa.

Nếu repo riêng tư, dùng địa chỉ clone `git@github.com:Luan1511/CV-Agent.git`
với deploy key chỉ đọc đã lưu trên server. Chạy thử `git ls-remote origin HEAD`
từ `repo/` để xác nhận tài khoản chạy timer có thể fetch mà không cần nhập thông tin.

```bash
bash ~/cv-agent/repo/deploy/update.sh
curl -fsS http://127.0.0.1:8766/openapi.json >/dev/null
```

Ứng dụng lắng nghe trên loopback của server. Để mở giao diện, chạy lệnh này
trong terminal **trên máy cá nhân**, thay `user@server` bằng địa chỉ SSH của bạn.

```bash
ssh -N -L 8766:127.0.0.1:8766 user@server
```

Sau đó mở [Dataset Agent](http://127.0.0.1:8766/).

## Mở web cho máy khác trong LAN

Trên server, chạy `ip -4 -br addr show scope global` và chọn địa chỉ IPv4
trên card mạng mà máy khác truy cập được. Trong `shared/deploy.env`, lưu
cấu hình sau và thay địa chỉ ví dụ bằng IP của server.

```dotenv
CV_AGENT_BIND=192.168.1.50
CV_AGENT_PORT=8766
```

Chạy lại `bash repo/deploy/update.sh` từ thư mục chứa `repo/` và `shared/`.
Sau đó mở `http://192.168.1.50:8766/` trên máy cùng mạng. File
`shared/deploy.env` nằm ngoài checkout và được timer nạp lại khi cập nhật.
Đổi `CV_AGENT_BIND` về `127.0.0.1` để trở lại chế độ SSH tunnel.

Nếu cần truy cập từ Internet, đặt reverse proxy HTTPS có xác thực phía trước
web. Cấu hình phụ thuộc vào tên miền và khả năng mở cổng hoặc tạo tunnel
trên mạng của server.

## Chạy Lab bằng GPU NVIDIA

Chạy từ thư mục chứa `repo/` và `shared/` sau khi bản cập nhật đã được push.
Máy chủ cần driver NVIDIA và NVIDIA Container Toolkit cho Docker.

```bash
nvidia-smi
git -C repo pull --ff-only origin main
bash repo/deploy/update.sh --gpu
```

Lệnh chọn bản PyTorch CUDA theo driver và kiểm tra một phép tính trên GPU
trước khi thay container. Cấu hình được lưu ngoài repo sau khi deploy thành công
để timer dùng GPU cho những lần rebuild tiếp theo. Chạy
`bash repo/deploy/update.sh --cpu` nếu cần chuyển lại CPU.

Nếu Docker chưa thấy GPU, cấu hình
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
trên máy chủ trước khi chạy lại. Dữ liệu COCO và trọng số vẫn dùng chung
thư mục `shared/data/`.


## Tự cập nhật sau push hoặc merge

```bash
mkdir -p ~/.config/systemd/user
cp ~/cv-agent/repo/deploy/cv-agent-update.{service,timer} ~/.config/systemd/user/
sudo loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now cv-agent-update.timer
systemctl --user list-timers cv-agent-update.timer
```

Timer kiểm tra nhánh `main` khoảng mỗi phút, kể cả sau khi thoát SSH. Khi có
commit mới, script fast-forward checkout và build một image gắn với commit đó.
Web đang chạy trong lúc build. Sau khi build xong, Compose thay container và
kiểm tra HTTP. Nếu container mới không đạt và có bản trước, script khởi động lại
image trước. SQLite nằm ở `~/cv-agent/shared/data/phase1/requirements.sqlite3`.

Dùng các lệnh sau để chạy ngay một lượt và xem lỗi nếu có.

```bash
systemctl --user start cv-agent-update.service
journalctl --user -u cv-agent-update.service -n 70 --no-pager
```

Nếu cần chạy khi chưa có user systemd, có thể gọi trực tiếp
`bash ~/cv-agent/repo/deploy/update.sh` sau mỗi lần cập nhật.
