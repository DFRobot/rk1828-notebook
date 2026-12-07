# rk1828-notebook (`rk3576` branch)

English | [中文](README_CN.md)

Jupyter demos for the **RK1828** accelerator on an **RK3576** board (PCIe
host). 17 notebooks cover vision, speech, and multimodal models in **RKNN3**
format (`.rknn` + `.weight`).

For an x86 PC host, use the `master` branch.

## Clone

On the board:

```bash
git clone -b rk3576 https://github.com/DFRobot/rk1828-notebook.git
cd rk1828-notebook
```

## Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Download models

Models and board demo packages come from Hugging Face (`DFRobot`). Existing
files are skipped:

```bash
bash download_models.sh            # huggingface.co
bash download_models.sh mirror     # hf-mirror.com
```

## Start

```bash
source .venv/bin/activate
bash start_jupyter.sh
```

Open `http://<board-ip>:8888`, pick a notebook, and **run cells top to bottom**.
