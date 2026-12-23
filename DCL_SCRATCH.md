# 从随机初始化训练 DCL-MVC 和 Path-GMM

依据 [Liu 等，ICML 2026](https://proceedings.mlr.press/v306/liu26ay.html) 图 1、算法 1、公式（8）至（26）和附录 A 独立实现。论文没有公开全部运行细节，结果需要独立验证。保留原实验入口与输出。

## 运行

在现有 PathGMM-C 根目录解压增量包，复用 pathgmm 环境、path_gmm.py 和 data/dataset。指定实验室分配给你的可见 GPU 编号。脚本会立即使用指定的卡，每卡一个进程，不会检查其他进程。

~~~bash
conda activate pathgmm
# 单卡用 bash run_dcl.sh 0，双卡用以下命令
nohup bash run_dcl.sh 0 1 > dcl.log 2>&1 &
tail -f dcl.log
~~~

先做 4 轮短测，接着独立初始化开始正式实验。双卡分别训练普通 GMM 和 Path-GMM，单卡串行。四组各用种子 0、1、2。结束后自动离线评分。中断后重复原命令，已完成组跳过，每 20 轮和末轮保存模型、优化器、洗牌和采样状态。更改协议或代码后请使用新目录，例如 DCL_OUT=results/dcl_v2 bash run_dcl.sh 0。

~~~bash
# 以下命令适合手动分步运行
python test_dcl_scratch.py
python dcl_scratch.py --gpu 0 --smoke --arms gmm path gmm_noins path_noins
python dcl_scratch.py --gpu 0 --arms gmm path --seeds 0
python dcl_scratch.py --evaluate
~~~

短测和正式结果分别放在 results/dcl_scratch/smoke 和 results/dcl_scratch/full。每个数据集的 final.csv 和 summary.csv 给出末轮百分制 ACC、NMI、ARI、PUR，标准差使用样本标准差。只汇总已完成的组，检查 n。比较同种子 gmm 与 gmm_noins、path 与 path_noins 以分离实例对比的增益。比较 gmm 与 path 以检查改动先验的影响。训练只读 X，离线评价才读标签。

## 数据与训练步骤

- 默认 HandWritten 对应 handwritten.mat 第 1、2、5 个视图 PIX、FOU、KAR，维度为 240、76、64，共 2000 个样本、10 类。原文表 3 的完整模型 ACC 为 90.35%。表 4 的消融来自 MSRC-V1，本地目前没有该数据集。
- 可用 DATASET=UCI6、ORL3、Caltech7、Cal2、NUS5 运行扩展实验。Caltech7 用本地 1474 个样本和 6 个视图，与原文的 1400 个样本和 5 个视图有差异。
- 全新初始化编码器、解码器、注意力、实例投影、共享后验头和先验。混合权重均匀，普通 GMM 均值随机、初始协方差为单位阵。路径变换从单位阵开始，两层偏置随机。无 AE 权重、无 KMeans、无延迟开启或额外的生成样本对比。
- 每个批次先独立编码，再通过视图间自注意力计算视图权重，得到融合特征 H。实例投影与 H 计算余弦 InfoNCE，以 MMD² 的负值经 softmax 加权各视图损失。H 直接经共享头给出后验参数。各视图独立参数头按式（9）计算，原文后续公式未指定其独立损失或通向共享后验的连线，故这些辅助输出不参与反传。图中的 H′ 按受到对比约束的 H 理解。
- 每个样本只采样一个 z，用于重构、簇后验及原型对比。簇中心对比排除自身。原型监督前 30% 全软，中间 40% 对前两名后验差至少为 θ 的样本用硬标签，最后 30% 将阈值改为 θ/2。其余样本保留可微的软目标。每轮末固定评估噪声，按后验最大值预测。
- gmm 使用原文球形高斯分量，path 只替换为路径结构的全协方差分量。带 _noins 的对照只关闭实例损失，保留注意力和边界目标。

## 实现选择

为明确优化方向，最小化负 ELBO + β × 实例对比 + γ ×（中心对比 + 原型对比）。重构采用单位方差高斯负对数似然，舍去常数。按样本平均混合软硬目标。每列缩放到 [0,1]，编码器为输入维度 → 500 → 128，隐变量 10 维，解码器为 10 → 500 → 输出维度并用 sigmoid。MMD 采用单位归一化特征、带宽 1 的 RBF 核与有偏估计。超参数采用可复现的起始配置，未按标签选优。默认 Adam 学习率 0.001，批量 200，训练 300 轮，β=1，γ=1，τ=0.5，θ=0.4。可用 python dcl_scratch.py --help 查看设置。
