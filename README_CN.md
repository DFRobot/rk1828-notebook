# rk1828-notebook（`rk3576` 分支）

[English](README.md) | 中文

在 **RK3576 板端**（作 PCIe 主机）上，通过 **RK1828** 加速卡运行 17 个 Jupyter
demo，覆盖视觉、语音和多模态。模型为 **RKNN3**（`.rknn` + `.weight`）。

若主机是 x86 PC，请使用 `master` 分支。

## 获取仓库

在板端执行：

```bash
git clone -b rk3576 https://github.com/DFRobot/rk1828-notebook.git
cd rk1828-notebook
```

## 安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 下载模型

模型与板端 demo 包从 Hugging Face（`DFRobot`）下载，已存在的文件会跳过：

```bash
bash download_models.sh            # huggingface.co
bash download_models.sh mirror     # hf-mirror.com（国内）
```

## 启动

```bash
source .venv/bin/activate
bash start_jupyter.sh
```

浏览器打开 `http://<板子IP>:8888`，打开某个 notebook，**自上而下运行**即可。
