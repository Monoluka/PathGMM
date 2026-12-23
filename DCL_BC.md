# 从随机初始化比较两种聚类损失

在 PathGMM-C 根目录运行。需要现有的 experiments_v2、gmm、path_gmm.py、objective.py、settings.py、consensus.py、pairs.py 和 data/dataset。使用原 pathgmm 环境。训练只读 X，无需 AE 权重。

两组都保留 DCL 前端、实例对比 C、Path-GMM 先验与负 ELBO。对照用中心和原型损失，替换组完全移除这两项以及软硬目标课程，改用现有共识生成式对比 B。B 和 C 从第 1 轮开启，权重均为 1。B 的温度为 0.05，C 的温度为 0.5。轮初用各视图原始特征的 5 个邻居对解析后验投票，严格多数决定正路径，无共识时使用批内预测。均值作锚点，从正路径抽 1 个正样本，从每条其他路径抽 4 个负样本，固定尺度 1。

HandWritten 取本地 handwritten.mat 的第 1、2、5 视图，共 2000 个样本。Caltech7 用 Caltech101-7.mat 的 6 个视图，共 1474 个样本。保留本地配置，不能与论文的 1400 样本五视图直接比较。

## 复跑

每次指定一张可用 GPU。下列命令依次训练两个数据集的两组实验，每组使用种子 0、1、2，各 300 轮。把 0 换成 cpu 可复现本机的运行方式。中断后重新执行，自动从最近 20 轮的断点恢复。

~~~bash
for ds in HandWritten Caltech7
do
  python dcl_bc.py --dataset "$ds" --gpu 0
  python dcl_scratch.py --dataset "$ds" --arms path --gpu 0 --out results/dcl_bc_control
done
python compare_dcl_bc.py
~~~

仅跑替换组时，使用 python dcl_bc.py --dataset HandWritten --evaluate 对完成的任务做离线评分。Caltech7 同理。单独运行 python test_dcl_bc.py 检查投票、梯度、损失组成和断点恢复。

## 指标

results/dcl_bc/comparison.csv 给出末轮百分制指标均值和样本标准差。per_seed.csv 记录各次运行。macro_recall_at_ACC 使用使 ACC 最大的簇与真实类别一对一匹配，再对各类召回率等权平均。last_full_epoch 为最后一次所有簇都非空的轮次。consensus_pct 是最后一轮满足多数投票的样本比例，不能代表伪标签准确率。图中实线表示三次均值，阴影表示最大最小范围。
