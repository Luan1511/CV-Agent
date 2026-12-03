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
