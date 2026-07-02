# Ubuntu 服务器训练命令

默认服务器路径为 `/data/asr`，项目路径为 `/data/asr/project/speech_recognition_system`。

## 1. 本地上传

服务器会预装 GPU 驱动、CUDA、PyTorch 和 torchaudio，因此默认只上传代码和已解压数据集。

在 Windows PowerShell 本地执行，把 `root@服务器IP` 改成真实服务器账号和 IP：

```powershell
powershell -ExecutionPolicy Bypass -File H:\speech\speech_recognition_system\server\upload_from_windows.ps1 -Server root@服务器IP -RemoteRoot /data/asr
```

## 2. 登录服务器

```bash
ssh root@服务器IP
cd /data/asr/project/speech_recognition_system
chmod +x server/*.sh
```

Ubuntu 22.04 可能只有 `python3`，没有 `python`。脚本默认使用 `python3`，如果要显式指定也可以加：

```bash
export PYTHON_BIN=python3
```

如果服务器要求先激活某个 Python 环境，请先按云厂商说明激活。只要下面命令能正常输出 `cuda available: True` 就可以继续。

```bash
bash server/check_server_ready.sh
```

## 3. 重写 manifest 路径

本地 manifest 中是 Windows 路径，服务器训练前必须改成 Linux 路径：

```bash
bash server/prepare_server_manifests.sh
```

看到 `missing 0` 才继续训练。

## 4. 先跑服务器冒烟训练

```bash
bash server/run_smoke_server.sh
```

这一步只验证服务器环境、数据路径、模型 forward 和保存 checkpoint 是否正常，不代表最终识别效果。

## 5. 启动正式训练

V100 32GB 建议先用：

```bash
EPOCHS=50 BATCH_SIZE=16 NUM_WORKERS=6 bash server/run_train_server.sh
```

如果只训练 20000 条样本，先生成 20k 清单，再启动 20k 训练：

```bash
bash server/make_20k_manifests.sh
EPOCHS=50 BATCH_SIZE=16 NUM_WORKERS=6 bash server/run_train_20k_server.sh
```

如果只训练 12000 条样本，先生成 12k 清单，再启动 12k 训练：

```bash
bash server/make_12k_manifests.sh
EPOCHS=50 BATCH_SIZE=16 NUM_WORKERS=6 bash server/run_train_12k_server.sh
```

如果显存不够，把 `BATCH_SIZE` 改成 `8`；如果显存充足，可以试 `24`。

## 6. 查看是否跑完

查看训练状态：

```bash
bash server/monitor_train.sh
```

查看 20k 训练状态：

```bash
bash server/monitor_train_20k.sh
tail -f /data/asr/project/speech_recognition_system/logs/train_20k_server.log
```

查看 12k 训练状态：

```bash
bash server/monitor_train_12k.sh
tail -f /data/asr/project/speech_recognition_system/logs/train_12k_server.log
```

持续看日志：

```bash
tail -f /data/asr/project/speech_recognition_system/logs/train_server.log
```

持续看 GPU：

```bash
nvidia-smi -l 5
```

训练结束后应出现：

```text
checkpoints/server_full/best_model.pt
checkpoints/server_full/latest_model.pt
checkpoints/server_full/train_summary.json
```

## 7. 测试集评估

```bash
bash server/evaluate_server.sh
```

结果保存在：

```text
results/test_eval.json
results/evaluate.log
```

## 8. 启动 Web 演示

```bash
bash server/start_app_server.sh
```

访问：

```text
http://服务器IP:5000/
```

如果打不开，需要在云控制台安全组放行 TCP 5000。

## 9. 可选离线依赖

这次默认不用准备 wheelhouse。只有当服务器没有可用 PyTorch/torchaudio 时，再使用：

```powershell
powershell -ExecutionPolicy Bypass -File H:\speech\speech_recognition_system\server\prepare_wheelhouse_windows.ps1
powershell -ExecutionPolicy Bypass -File H:\speech\speech_recognition_system\server\upload_from_windows.ps1 -Server root@服务器IP -RemoteRoot /data/asr -UploadWheelhouse
```
