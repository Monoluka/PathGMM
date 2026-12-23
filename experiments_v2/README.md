# 多视角 Path-GMM-VaDE 配对消融

在仓库根目录执行命令。旧版入口仍为根目录 train.py。新版依赖原仓库的 gmm、HCL-VADE、pairs.py、objective.py 等文件，请保留整个仓库。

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

将旧版 raw_unaligned.npz、graph_support2.npz 放在 data/reference/UCI6/。两者仅用于核对。新版按数据集和输入文件摘要生成独立缓存。UCI6 使用旧代码 float32 归一化以保持一致。其他配置遵循官方预处理。预训练检查将 PyTorch 编解码输出和直接用 HDF5 核权重计算的 NumPy 输出对照。

~~~bash
python experiments_v2/check_data.py
python experiments_v2/check_reference.py
python experiments_v2/run_all.py --dry-run
python experiments_v2/run_all.py --smoke --seeds 0 --gpus 0 1
python experiments_v2/summarize.py --out results/smoke
~~~

可用 --dataset UCI6 单独检查数据。短测输出在 results/smoke，使用 3 轮，B、C 和第一次纠错从第 2 轮开始，邻域纠错从第 3 轮开始。先检查日志、梯度和对照结果。真实数据与旧版对照通过后再启动正式任务。

## 正式运行

~~~bash
# 单项，直接入口使用当前环境可见 GPU 编号，启动前自行检查资源
python experiments_v2/train.py --dataset UCI6 --experiment E5 --seed 0 --gpu 0 --epochs 300

# 单卡全量
python experiments_v2/run_all.py --gpus 0

# 双卡全量，和上一条任选其一
nohup python -u experiments_v2/run_all.py --gpus 0 1 > batch.log 2>&1 &
tail -f batch.log
tail -f results/UCI6/s0/E5/train.log

# 子集
python experiments_v2/run_all.py --datasets Cal2 ORL3 --experiments E0 E2 --seeds 0 1 --gpus 1
~~~

批处理使用 nvidia-smi 物理编号，要求无计算进程、显存低于 1024 MiB 且利用率低于 5%。每卡一个子进程，忙时等待 60 秒再查。检查无法预留设备，请只指定实验室已分配给你的卡，并避免同时启动多个调度器。若服务器通过作业系统分配 GPU，请遵循服务器资源规则。

中断后重跑原命令即可。默认每 20 轮及末轮保存 latest.pt，包含模型、优化器、投影头、评价噪声和随机数状态。只加载自己生成的可信断点。完成标记和配置匹配时跳过。改变配置请指定新 --out。保留充足空间，90 个任务会各自保存一个含 Adam 状态的完整断点和每轮预测。

## 实验定义

| 组别 | 附加模块 |
|---|---|
| E0 | 无 |
| E1 | A |
| E2 | B |
| E3 | A+B |
| E4 | C |
| E5 | A+B+C |

- 固定种子 0、1、2，每组独立从 AE 初始化。10 维隐变量，批大小 200，保留尾批。按本轮实验要求统一训练 300 轮，Adam eps 1e-4，网络学习率 1e-4、路径学习率 0.002，前 100 轮每 10 轮乘 0.9，梯度裁剪 100，VaDE 权重 0.1。官方数据集各自的训练轮数和学习率不用于本轮消融。
- 路径网格依次为 2×5、2×20、2×4、2×4、2×16。偶数类复用旧版初始化。奇数类使用最小权最大匹配，未配对的中心独占最后一列，第二行末路径排除在概率、采样和损失外。
- A 每轮重建正负图并求 R。原有负边留一视图稳定性从 5/6 推广为至少 max(V−1, floor(V/2)+1)。第 101 轮开启原始输入严格多数纠错及 0.5 KL(R||P)，第 201 轮增加可靠邻域纠错。未开 A 的组用重构采样 z 的路径责任概率。NUS5 使用稀疏边和分块搜索，精确近邻与负边打分仍可能耗时。
- B 从第 51 轮开始，使用轮初 P 和原始视图 Top-5 严格多数投票，无共识回退到批内当前预测。均值锚点，1 个正例，每条其他路径 4 个负例，温度 0.05，固定尺度 1，权重 1，端到端优化。
- C 按项目给定的 [DCL-MVC](https://proceedings.mlr.press/v306/liu26ay.html) 适配公式实现。每视图末层隐藏特征经独立 Linear–ReLU–Linear 投影，默认中间层和输出均为 128 维。视角权重加权后做单向批内 InfoNCE。默认第 51 轮启用、温度 0.5、权重 0.1。可通过 --projection-dim、--temperature-ins、--weight-ins、--delay-ins 调整。关闭时无投影头。
- 真实标签只由离线汇总脚本加载。历史 97.817% 使用了其他种子，不能作为本轮实验结论。

## 离线评估

论文对照说明：DCL-MVC 第 3.4 节式 (14) 给出单视图到融合表示的对比目标。原文式 (15) 用 MMD 确定视图损失权重，式 (16) 加权求和。本实验按预定消融方案对视图损失取等权平均，融合表示仍由模型可学习的视图权重计算。论文及本地参考文件放在 reference/ 或 references/，均不提交到 Git。

~~~bash
python experiments_v2/summarize.py --out results
~~~

主结果使用第 300 轮 native。P 和启用 A 时的 R 保存轨迹，KMeans 仅在末轮用融合均值诊断。每轮 R 是该轮结束后重算的下一步目标，边数和纠错计数对应实际训练该轮使用的目标。seconds 包括该轮训练和轮末读出，不含首次建缓存与断点写盘。损失按批平均。

汇总前校验配对初始化、批次和噪声。history.csv 和 final.csv 保存轨迹及末轮明细，summary.csv 给出百分制均值、样本标准差和实际种子数。检查 n 是否为 3。gains.csv 为同种子相对 E0 的百分点差，contributions.csv 另含 E3 相对 E1/E2、E5 相对 E3 的增量。缺少 A+C 和 B+C，无法分离所有交互。collapse.csv 和各组 curve.png 展示非空簇、最大簇占比、损失等。请勿根据标签选择种子、轮次或超参数。
