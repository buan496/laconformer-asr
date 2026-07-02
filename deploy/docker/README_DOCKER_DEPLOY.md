# LAConformer-ASR Docker部署说明

本方案适用于已安装Docker的Ubuntu服务器。服务器只用于CPU推理和网页演示，不用于训练。

## 上传

本地PowerShell：

```powershell
scp H:\speech\server_upload\asr_web_docker_deploy.tar.gz ubuntu@111.229.102.231:/tmp/
```

## 解压

服务器：

```bash
sudo mkdir -p /opt/asr_web
sudo tar -xzf /tmp/asr_web_docker_deploy.tar.gz -C /opt/asr_web
sudo chown -R ubuntu:ubuntu /opt/asr_web
cd /opt/asr_web/speech_recognition_system
```

## 构建并启动容器

如果服务器使用新版Docker：

```bash
docker compose -f deploy/docker/docker-compose.yml up -d --build
```

如果服务器只支持旧版docker-compose：

```bash
docker-compose -f deploy/docker/docker-compose.yml up -d --build
```

查看状态：

```bash
docker ps
docker logs -f laconformer-asr-web
curl http://127.0.0.1:5000/api/status
```

## 配置Nginx域名反代

如果服务器没有Nginx：

```bash
sudo apt-get update
sudo apt-get install -y nginx
```

复制配置：

```bash
sudo cp deploy/docker/nginx_hjingm.conf /etc/nginx/sites-available/hjingm.cn
sudo ln -sf /etc/nginx/sites-available/hjingm.cn /etc/nginx/sites-enabled/hjingm.cn
sudo nginx -t
sudo systemctl restart nginx
```

浏览器访问：

```text
http://hjingm.cn
http://www.hjingm.cn
```

## HTTPS可选

域名A记录生效后执行：

```bash
sudo apt-get install -y certbot python3-certbot-nginx
sudo certbot --nginx -d hjingm.cn -d www.hjingm.cn
```

## 常用维护命令

```bash
cd /opt/asr_web/speech_recognition_system
docker compose -f deploy/docker/docker-compose.yml ps
docker compose -f deploy/docker/docker-compose.yml logs -f
docker compose -f deploy/docker/docker-compose.yml restart
docker compose -f deploy/docker/docker-compose.yml down
```

## 小内存服务器注意事项

- 当前配置只启动1个Gunicorn worker。
- 首次构建镜像会下载CPU版PyTorch，耗时较长。
- 如果构建时内存不足，可以先创建2GB swap后重试。
