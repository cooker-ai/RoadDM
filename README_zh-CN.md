# RoadDM：多分辨率高速公路异常数据合成与掩码解码

本仓库依据论文 **RoadDM: Multi-resolution Highway Anomaly Dataset Synthesis
with Text-Guided Diffusion and Focus-Aware Mask Decoding** 构建，并严格对标
HFA-Mamba 的科研仓库范式：论文图示、结果摘要、轻量 overlay、核心模块、
消融配置、单元测试和一键集成脚本。

> 本仓库是**非官方、论文驱动的参考实现**，不是论文作者发布的原始代码。
> 它不会把论文未公开的数据划分、权重、特征抽取位置、过滤规则或实验脚本
> 冒充为官方实现。

## 论文对应模块

- 分辨率路由：`512/768 -> Stable Diffusion 2.1`，`1024 -> SDXL 1.0 Base`
- 结构化提示词：场景/异常描述、分辨率、异常类别、图像风格
- Road-Decoder：多尺度特征、交叉注意力、DFPQ、top-k HRCA
- 联合损失：Dice + BCE + CE
- 指标：Pixel Accuracy、F1、AP、IoU

## 快速开始

```bash
conda create -n roaddm -y python=3.11
conda activate roaddm
pip install -e ".[dev]"
pytest -q
```

查看路由与提示词：

```bash
python roaddm_generate.py \
  --request "车道中央有一个破损交通锥" \
  --category traffic_cones \
  --resolution 768 \
  --plan-only
```

CPU 冒烟训练：

```bash
python roaddm_train.py \
  --config configs/decoder.yaml \
  --smoke-test \
  --steps 2
```

## 重要说明

论文表格中的数值仅作为论文结果转录，不代表本仓库已经复现实验。论文仍缺少
完整的数据过滤过程、训练权重、精确 feature taps、全部随机种子和定量
DFPQ/HRCA 消融结果。详见 `docs/reproducibility.md`。

## GitHub 地址

```text
https://github.com/cooker-ai/RoadDM
```
