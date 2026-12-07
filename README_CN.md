# rk1828-notebook（`rk3576` 分支）

[English](README.md) | 中文

> **分支说明：** 本分支以 **RK3576 aarch64 板端作为 PCIe 主机**，加速器仍是
> **RK1828**（RKNN3）。若主机是 x86_64 PC，请用 `master` 分支。

在 **Rockchip RK1828 AI 协处理器**（PCIe，20 TOPS NPU）上运行的 17 个交互式
Jupyter notebook demo，覆盖视觉、语音和多模态。模型均为 **RKNN3 格式**
（`.rknn` + `.weight`）。

## 环境安装

### 1. 硬件要求

- **RK3576** 板端（aarch64）作主机
- RK1820 / RK1828 AI 协处理卡（PCIe：SODIMM / M.2 2280 / M.2 2242）
- 磁盘：全量模型约 **25GB**（也可只下单个 notebook 所需）

### 2. 安装 RKNN3 驱动 / 固件 / 运行时（arm64）

若 DFRobot RK3576 镜像已内置 `rknn3-rk182x` + `pcie-rkep.ko`：

```bash
sudo modprobe pcie-rkep || true
sudo systemctl restart rknn3.service rknn-mdns.service
```

否则安装 **arm64** DEB（不要用 PC 上的 x86_64 包）：

```bash
sudo dpkg -i rknn3-rk182x-m2_v1.2.0_arm64.deb || sudo apt-get -f install -y
sudo modprobe pcie-rkep
sudo systemctl restart rknn3.service rknn-mdns.service
```

### 3. 验证设备

```bash
uname -m          # 应为 aarch64
sudo rknn-smi info
# 能看到 "RK1828" 且 Online
```

注意：固件未起来时 rknn-smi 也可能显示 Online，**以芯片名 RK182x 为准**。

### 4. 安装 Python 依赖

```bash
cd rk1828-notebook
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 5. 启动 Jupyter

```bash
bash start_jupyter.sh          # 0.0.0.0:8888
```

打开 notebook **自上而下运行**。

## 模型下载

第一步从 **huggingface.co**（`DFRobot`）下载；已存在则跳过。

```bash
bash download_models.sh
bash download_models.sh mirror
```

`ensure_files` 会按主机架构改写 `demo_*.tar.gz`（本分支为
`demo_rk3576_aarch64.tar.gz`）。

## 在 RK3576 主机上的状态

| # | Notebook | 本分支状态 |
|---|---|---|
| 01–05 | 分类 / YOLO / FastSAM / pose / seg | **可用** — 纯 Python（`rknn3.py`） |
| 06–17 | 双目 / 深度 / CLIP / VLM / ASR / TTS 等 | **可用** — 已用 model-zoo **V1.2.0** 交叉编译 `demo_rk3576_aarch64.tar.gz` |

06–17 仍跑 [rknn3-model-zoo](https://github.com/airockchip/rknn3-model-zoo)
预编译 C++ demo。HF 上仍是 PC 的 `demo_x86_64.tar.gz`；本分支下载时会改写成
`demo_rk3576_aarch64.tar.gz`。本地重编：

```bash
export RKNN3_MODEL_ZOO=/path/to/rknn3-model-zoo   # V1.2.0+
export GCC_COMPILER=/path/to/aarch64-none-linux-gnu
bash scripts/build_pack_demo_aarch64.sh
# 输出 demos/<slot>/demo_rk3576_aarch64.tar.gz（gitignore）
```

跑 06–17 前把包放到 `demos/<slot>/`，或上传到对应 HF 仓库的
`demo_rk3576_aarch64.tar.gz`。

## 目录结构

```
├── 01_….ipynb … 17_….ipynb
├── rknn3.py / nb_host.py / nb_download.py / nb_demo.py / vision_post.py
├── download_models.sh / _build_notebooks.py
├── models/  datasets/  demos/
```

## 常见问题

- **`librknn3_api.so` 加载失败**：未装 arm64 runtime 或未重启服务
- **找不到 RK1828**：`sudo rknn-smi info`；检查 `/dev/pcie-rkep-*`、`pcie-rkep`
- **`check_host` 失败**：当前不是 aarch64，请用 `master`（x86 PC）
- **缺少 demo_rk3576_aarch64.tar.gz**：预期情况；01–05 不受影响
- **core mask 报错**：RK1828 单核，用 `0x1`

## 模型来源与许可

与 `master` 相同：官方 `rknn3-model-zoo` 流程产物，上游许可不变。
