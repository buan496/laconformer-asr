# LAConformer-ASR CPU服务器部署说明

本部署包面向低配置Ubuntu服务器，用于毕业设计系统演示和网页推理，不用于模型训练。

## 服务器配置

- 操作系统：Ubuntu Server 24.04 LTS 64bit
- CPU：2核
- 内存：2GB
- 域名：`hjingm.cn`、`www.hjingm.cn`
- 推荐用途：上传短音频、展示识别结果、答辩演示

## 上传包

在本地PowerShell执行：

```powershell
scp H:\speech\server_upload\asr_web_cpu_deploy.tar.gz ubuntu@111.229.102.231:/tmp/
```

## 解压

在服务器执行：

```bash
sudo mkdir -p /opt/asr_web
sudo tar -xzf /tmp/asr_web_cpu_deploy.tar.gz -C /opt/asr_web
sudo chown -R ubuntu:ubuntu /opt/asr_web
cd /opt/asr_web/speech_recognition_system
```

## 安装运行环境

```bash
bash deploy/cpu/install_ubuntu24.sh
```

## 直接测试启动

```bash
bash deploy/cpu/start_server.sh
```

另开一个SSH窗口测试：

```bash
curl http://127.0.0.1:5000/api/status
```

## 配置systemd后台服务

```bash
sudo cp deploy/cpu/asr-web.service /etc/systemd/system/asr-web.service
sudo systemctl daemon-reload
sudo systemctl enable --now asr-web
sudo systemctl status asr-web --no-pager
```

查看日志：

```bash
journalctl -u asr-web -f
```

## 配置Nginx和域名

请先在域名解析中添加A记录：

- `@` 指向 `111.229.102.231`
- `www` 指向 `111.229.102.231`

服务器执行：

```bash
sudo cp deploy/cpu/nginx_hjingm.conf /etc/nginx/sites-available/hjingm.cn
sudo ln -sf /etc/nginx/sites-available/hjingm.cn /etc/nginx/sites-enabled/hjingm.cn
sudo nginx -t
sudo systemctl restart nginx
```

然后访问：

```text
http://hjingm.cn
http://www.hjingm.cn
```

## HTTPS可选配置

如果需要HTTPS，可在域名解析生效后执行：

```bash
sudo apt-get install -y certbot python3-certbot-nginx
sudo certbot --nginx -d hjingm.cn -d www.hjingm.cn
```

## 注意事项

- 2GB内存只适合单worker推理，不能开多个Gunicorn worker。
- 首次安装PyTorch耗时较长，请保持SSH连接稳定。
- 上传音频建议控制在20秒以内，便于CPU服务器快速返回结果。
- 如果服务异常，优先查看 `journalctl -u asr-web -f`。
