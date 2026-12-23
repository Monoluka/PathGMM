# 多视角 Path-GMM-VaDE 的双重对比学习

在仓库根目录执行命令。旧版入口仍为根目录 train.py。新版依赖原仓库的 gmm、HCL-VADE、pairs.py、objective.py 等文件，请保留整个仓库。

## 服务器快速运行

在仓库根目录激活 pathgmm 环境。使用新分支单独目录，勿在运行旧任务的目录中切换代码。

~~~bash
bash experiments_v2/run_c.sh smoke --gpus 0 1
bash experiments_v2/run_c.sh variants --dry-run
nohup bash experiments_v2/run_c.sh variants --gpus 0 1 > c_variants.log 2>&1 &
tail -f c_variants.log
~~~

smoke 使用 UCI6、种子 0 和 3 轮。variants 运行四个新组合，共 60 组。controls 可在 variants 完成后补齐 90 组对照，all 一次提交全部 150 组。每次结束后自动汇总同一输出目录。不要同时启动多个调度器。可用 --datasets UCI6 Caltech7 或 --seeds 0 缩小范围。自定义根目录使用环境变量 C_OUT。

默认只等空闲 GPU。实验室允许共享时可在命令末尾追加 --shared-min-free-mib 24576，表示只检查剩余显存至少 24 GiB。这个阈值不会预留显存，不能保证不会 OOM。每卡一个任务，先完成的卡领取下一个任务。

## 两种新方案

- C1 是针对预训练模型的改编。每个视图将 10 维均值、10 维方差和隐藏层映射出的额外特征拼成 128 维。跨视图自注意力按样本产生权重，融合特征同时用于实例对比和共享高斯参数头。共享头在融合均值和对数方差上加可学习残差。查询和残差层初始化为零，保留预训练起点。各视图 MLP 与融合表示进行批内对比，用归一化向量的单位带宽 RBF 核计算 MMD²，按 softmax(-MMD²) 加权。--projection-dim 必须大于 20。
- C2 直接对比各视图均值和融合均值，采用余弦相似度与批内交叉熵，保持预训练网络及 10 维潜空间，无额外投影头。融合均值包含当前视图自身。
- 正式训练中两种实例损失都从第 51 轮启用，温度 0.5，权重 0.1。C1 的融合网络从首轮参与训练。初始化和配对校验以共同的预训练模型、路径先验、采样噪声和批次顺序为准。每轮日志的 native_clusters 记录原生预测的非空簇数。
- 在 contributions.csv 中比较 E8_C2 减 E7_C1 和 E10_BC2 减 E9_BC1。要分离融合结构与实例损失的作用，补齐 controls，比较 E7_C1 减 E11_F，以及 E9_BC1 减 E12_BF。各组使用同一数据集与种子，报告末轮百分点差。

## 环境

建议使用 Linux、Python 3.11 和兼容服务器驱动的 CUDA 版 PyTorch 2.6 或更高版本。以下示例使用已装好 CUDA 版 PyTorch 的实验室环境。

~~~bash
python -m pip install -r experiments_v2/requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.device_count()); assert torch.cuda.is_available()"
nvidia-smi
python experiments_v2/test_smoke.py
~~~

最后一项使用 CPU 合成样本检查数学逻辑和恢复一致性，不产生实验分数。请勿使用 python -O。

## 数据和权重

从 [DMVCVAE](https://github.com/whytin95/DMVCVAE) 获取官方数据和 AE 权重。文件名区分大小写，未下载完成的文件不可用。训练缺文件时会失败，批处理会报告并继续其他数据集。

| 配置 | data/dataset/ | data/MVCVAE_pretrain/ | 视图 | 归一化和输出 |
|---|---|---|---|---|
| UCI6 | handwritten.mat | UCI6.h5 | 1–6 | [0,1] sigmoid |
| ORL3 | ORL_mtv.mat | ORL3.h5 | 1–3 转置 | [-1,1] linear |
| Caltech7 | Caltech101-7.mat | caltech7.h5 | 1–6 | [-1,1] linear |
| Cal2 | Caltech101-7.mat | Cal2.h5 | 5、6 | [-1,1] linear |
| NUS5 | NUSWIDEOBJ.mat | NUS5.h5 | 1–5 | [0,1] sigmoid |

训练只需要上表中的数据和预训练权重。UCI6 使用旧代码 float32 归一化以保持一致。其他配置遵循官方预处理。预训练检查将 PyTorch 编解码输出和直接用 HDF5 核权重计算的 NumPy 输出对照。

~~~bash
python experiments_v2/check_data.py
python experiments_v2/run_all.py --dry-run
python experiments_v2/run_all.py --smoke --seeds 0 --gpus 0 1
python experiments_v2/summarize.py --out results/c_variants/smoke
~~~

可用 --dataset UCI6 单独检查数据。短测使用 3 轮，B 和 C 从第 2 轮开始。默认正式输出为 results/c_variants，短测位于其下的 smoke 子目录。历史结果保留在原目录。新旧版本配置不同，请勿将旧断点复制进新目录。

## 正式运行

~~~bash
# 单项，直接入口使用当前环境可见 GPU 编号，启动前自行检查资源
python experiments_v2/train.py --dataset UCI6 --experiment E6_BC --seed 0 --gpu 0 --epochs 300

# 单卡全量
python experiments_v2/run_all.py --gpus 0

# 双卡全量，和上一条任选其一
nohup python -u experiments_v2/run_all.py --gpus 0 1 > batch.log 2>&1 &
tail -f batch.log
tail -f results/c_variants/UCI6/s0/E6_BC/train.log

# 子集
python experiments_v2/run_all.py --datasets Cal2 ORL3 --experiments E0 E2 --seeds 0 1 --gpus 1
~~~

批处理使用 nvidia-smi 物理编号，要求无计算进程、显存低于 1024 MiB 且利用率低于 5%。每卡一个子进程，忙时等待 60 秒再查。检查无法预留设备，请只指定实验室已分配给你的卡，并避免同时启动多个调度器。若服务器通过作业系统分配 GPU，请遵循服务器资源规则。

中断后重跑原命令即可。默认每 20 轮及末轮保存 latest.pt，包含模型、优化器、投影头、评价噪声和随机数状态。只加载自己生成的可信断点。完成标记和配置匹配时跳过。改变配置请指定新 --out。5 个数据集、10 种配置、3 个种子共 150 个任务，各自保存一个含 Adam 状态的完整断点和每轮预测。

## 实验定义

| 组别 | 附加模块 |
|---|---|
| E0 | 无 |
| E2 | B |
| E4 | C |
| E6_BC | B+C |
| E7_C1 / E9_BC1 | 特征融合对比 C1，分别关闭和开启 B |
| E8_C2 / E10_BC2 | 后验均值对比 C2，分别关闭和开启 B |
| E11_F / E12_BF | 与 C1 相同的融合网络，关闭实例损失，分别关闭和开启 B |

- 固定种子 0、1、2，每组独立从 AE 初始化。10 维隐变量，批大小 200，保留尾批。按本轮实验要求统一训练 300 轮，Adam eps 1e-4，网络学习率 1e-4、路径学习率 0.002，前 100 轮每 10 轮乘 0.9，梯度裁剪 100，VaDE 权重 0.1。官方数据集各自的训练轮数和学习率不用于本轮消融。
- 路径网格依次为 2×5、2×20、2×4、2×4、2×16。偶数类复用旧版初始化。奇数类使用最小权最大匹配，未配对的中心独占最后一列，第二行末路径排除在概率、采样和损失外。
- B 从第 51 轮开始，使用轮初 P 和原始视图 Top-5 严格多数投票，无共识回退到批内当前预测。均值锚点，1 个正例，每条其他路径 4 个负例，温度 0.05，固定尺度 1，权重 1，端到端优化。
- 原版 C 按项目给定的 [DCL-MVC](https://proceedings.mlr.press/v306/liu26ay.html) 适配公式实现。每视图末层隐藏特征经独立 Linear–ReLU–Linear 投影，默认中间层和输出均为 128 维。视角权重加权后做单向批内 InfoNCE。默认第 51 轮启用、温度 0.5、权重 0.1。可通过 --projection-dim、--temperature-ins、--weight-ins、--delay-ins 调整。关闭时无投影头。
- 真实标签只由离线汇总脚本加载。历史 97.817% 使用了其他种子，不能作为本轮实验结论。

## 原版实例对比的数据流

[DCL-MVC](https://proceedings.mlr.press/v306/liu26ay.html) 图 1 和式（8）至（18）中，每个视图的隐藏特征同时参与跨视图融合和实例对比。每个视图另有独立的高斯参数头。最终共享后验从对齐的融合特征得到。图中的箭头表示前向计算，训练时损失沿计算图反向传播。

```mermaid
flowchart TD
    X["各视图输入"] --> H["独立编码器输出 h_v"]
    H --> F["跨视图自注意力加权隐藏特征 H"]
    H --> R["各视图 MLP 投影 r_v"]
    R --> C["实例对比 · 按 MMD 加权各视图损失"]
    F --> C
    F --> G["共享高斯参数头"]
    G --> Z["采样 z → 聚类与重构"]
```

E4 和 E6_BC 保留预训练的各视图高斯参数头。两个分支共享编码器隐藏层和可学习的全局视图权重。C 的融合向量只进入对比损失。损失反向传播到编码器隐藏层、视图权重和投影头。

```mermaid
flowchart TD
    X["各视图输入"] --> H["独立编码器输出 h_v · 2000 维"]
    H --> G["各视图高斯参数头"]
    G --> F["均值、方差分别加权融合 · 各 10 维"]
    F --> Z["采样 z → Path-GMM 与重构"]
    H --> R["各视图 MLP 投影 r_v · 128 维"]
    R --> T["加权融合投影 · 128 维"]
    T --> C["实例对比 · 各视图损失等权"]
    R --> C
    W["全局视图权重"] --> F
    W --> T
```

两种方法都以同一样本的视图和融合表示组成正对。当前实现以批内其他样本的融合表示作为负例。比较 C 的效果时，用同一种子的 E4 减 E0，以及 E6_BC 减 E2。

## 离线评估

~~~bash
python experiments_v2/summarize.py --out results/c_variants
~~~

主结果使用第 300 轮 native。P 保存解析后验预测轨迹，KMeans 仅在末轮用融合均值诊断。seconds 包括该轮训练和轮末读出，不含初始化与断点写盘。损失按批平均。

汇总前校验配对初始化、批次和噪声。history.csv 和 final.csv 保存轨迹及末轮明细，summary.csv 给出百分制均值、样本标准差和实际种子数。检查 n 是否为 3。gains.csv 为同种子相对 E0 的百分点差，contributions.csv 另含 E6_BC 相对 E2、E4 的增量。collapse.csv 和各组 curve.png 展示非空簇、最大簇占比、损失等。请勿根据标签选择种子、轮次或超参数。
