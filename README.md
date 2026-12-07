# rk1828-notebook (`rk3576` branch)

English | [中文](README_CN.md)

> **Branch note:** this branch targets an **RK3576 aarch64 board as the PCIe
> host**. The accelerator is still the **RK1828** card (RKNN3). For an x86_64
> PC host, use the `master` branch.

17 interactive Jupyter notebook demos on the **Rockchip RK1828 AI
coprocessor** (PCIe, 20 TOPS NPU), covering vision, speech and multimodal
models. All models are in **RKNN3 format** (`.rknn` graph + `.weight`
weights).

## Environment Setup

### 1. Hardware requirements

- **RK3576** Linux board (aarch64) as host
- An RK1820 / RK1828 AI coprocessor card (PCIe: SODIMM, M.2 2280 or M.2 2242)
- Disk space: ~**25 GB** for all models (or download only what one notebook needs)

### 2. Install the RKNN3 driver / firmware / runtime (arm64)

On DFRobot RK3576 images that already bake in `rknn3-rk182x` + `pcie-rkep.ko`:

```bash
sudo modprobe pcie-rkep || true
sudo systemctl restart rknn3.service rknn-mdns.service
```

Otherwise install the **arm64** DEB from the Rockchip / board SDK (not the
x86_64 package used on PC):

```bash
sudo dpkg -i rknn3-rk182x-m2_v1.2.0_arm64.deb || sudo apt-get -f install -y
sudo modprobe pcie-rkep
sudo systemctl restart rknn3.service rknn-mdns.service
```

### 3. Verify the device

```bash
uname -m          # expect aarch64
sudo rknn-smi info
# You should see "RK1828" with Online status
```

Note: rknn-smi can show "Online" even before the firmware is up — always
check for the **RK182x chip name**.

### 4. Install Python dependencies

```bash
cd rk1828-notebook
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies: `numpy / matplotlib / pillow / opencv-python / soundfile /
ipywidgets / jupyter`.

### 5. Launch Jupyter

```bash
bash start_jupyter.sh          # listens on 0.0.0.0:8888 (LAN accessible)
```

Open any notebook and **run the cells top to bottom**.

## Model download

The first step of every notebook downloads models from **huggingface.co**
(`DFRobot`). Existing files are skipped. Proxy example:
`export https_proxy=http://<proxy>:<port>`.

```bash
bash download_models.sh            # default: huggingface.co
bash download_models.sh mirror     # hf-mirror.com
```

`ensure_files` remaps `demo_*.tar.gz` to the **host arch** name
(`demo_rk3576_aarch64.tar.gz` on this branch).

## Notebook status on RK3576 host

| # | Notebook | Status on this branch |
|---|---|---|
| 01–05 | classification / YOLO / FastSAM / pose / seg | **Ready** — pure Python (`rknn3.py`) |
| 06–17 | RAFT / depth / CLIP / VLM / ASR / TTS / … | **Ready** — C++ demos built as `demo_rk3576_aarch64.tar.gz` from model-zoo **V1.2.0** |

06–17 still call prebuilt C++ demos from
[rknn3-model-zoo](https://github.com/airockchip/rknn3-model-zoo). HF still
ships `demo_x86_64.tar.gz` for PC; this branch remaps downloads to
`demo_rk3576_aarch64.tar.gz`. Rebuild / repack locally:

```bash
export RKNN3_MODEL_ZOO=/path/to/rknn3-model-zoo   # V1.2.0+
export GCC_COMPILER=/path/to/aarch64-none-linux-gnu
bash scripts/build_pack_demo_aarch64.sh
# writes demos/<slot>/demo_rk3576_aarch64.tar.gz (gitignored)
```

Place the archives under `demos/<slot>/` before running 06–17 (or publish
them to the matching HF repos as `demo_rk3576_aarch64.tar.gz`).

## Repository layout

```
├── 01_….ipynb … 17_….ipynb
├── rknn3.py            # ctypes wrapper of librknn3_api.so
├── nb_host.py          # RK3576 host arch / demo archive helpers
├── nb_download.py      # model download + host-aware demo extract
├── nb_demo.py          # C++ demo runner / display helpers
├── vision_post.py      # YOLO/FastSAM pre/post
├── download_models.sh
├── scripts/build_pack_demo_aarch64.sh  # V1.2.0 cross-build + pack
├── _build_notebooks.py
├── models/  datasets/  demos/
```

## Troubleshooting

- **`librknn3_api.so` fails to load**: arm64 runtime not installed / services not restarted
- **No RK1828 device found**: `sudo rknn-smi info`; check `/dev/pcie-rkep-*` and `pcie-rkep` module
- **`check_host` fails**: you are not on aarch64 — use `master` on x86 PC
- **demo_rk3576_aarch64.tar.gz missing**: expected until model-zoo aarch64 packages are published; 01–05 still work
- **Core mask errors**: RK1828 has a single NPU core — use `0x1`

## Model sources and licenses

Same as `master`: RKNN3 conversions from official `rknn3-model-zoo` pipelines;
upstream licenses unchanged (YOLO AGPL-3.0, Qwen Apache-2.0, etc.).
