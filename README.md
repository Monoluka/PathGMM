# UCI 六视图 Path-GMM-VaDE 服务器实验

本包只针对 UCI handwritten 六视图、10 类、10 维、2×5 路径。使用已有 UCI6.h5 预训练网络，从路径初始化开始训练，不加载历史训练终点。默认组合是新实验，历史 97.817% 属于无生成对比的增强基线，不能当作新组合的成绩。

## Linux 单 GPU

建议 Python 3.11、支持 CUDA 的 PyTorch 2.6 或更新版本。先按服务器驱动配置匹配的 CUDA 版 PyTorch。进入解压后的 PathGMM 目录。

~~~bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); assert torch.cuda.is_available()"
OUT=smoke bash run.sh --seeds 7 --epochs 3 --delay 1 --variant both
CUDA_VISIBLE_DEVICES=0 nohup bash run.sh > console.log 2>&1 &
tail -f console.log
~~~

默认 full 顺序运行 6、5、7 三个历史种子，每个 300 轮。要做配对消融，正式启动命令改为以下命令。两组共享每个种子的初始化，独立保存断点。

~~~bash
CUDA_VISIBLE_DEVICES=0 OUT=paired nohup bash run.sh --variant both --seeds 6 5 7 > paired.log 2>&1 &
~~~

只跑第一部分用 --variant graph，只跑两部分合并用 --variant full。可用 --seeds 7 指定单种子。改配置时用新的 OUT。相同命令重启从 latest.pt 继续，每 20 轮和末轮保存，已完成组自动跳过。不要同时写同一输出目录。只加载自己生成的可信断点。不要使用 python -O。

## 训练流程

- train.py 使用 Repro-97817 的动态图 E 步和 M 步。每轮重建潜空间正负图，解出独立软分布 R。重构加 0.1 倍 VaDE(R)。从第 101 轮开始启用原始视图 GMM 四票纠错和 0.5 倍 KL(R||P)，第 201 轮开始追加可靠输入邻居纠错，anchor 阈值 0.95。data/raw_unaligned.npz 和 graph_support2.npz 是当前数据行顺序对应的固定输入缓存，动态图仍每轮更新。inputs.json 校验缓存、数据和预训练权重。
- full 从第 51 轮起额外加入 VaDE-Contrast 的端到端共识生成对比。consensus.py 使用每个输入视图的 5 个近邻，对轮初解析后验 P 投票。至少四票指定生成正例的分量，否则采用本批预测。pairs.py 和 objective.py 使用均值锚点、1 个正例、每个其他分量 4 个负例、固定尺度 1、温度 0.05、权重 1。对比构对不用纠错后的 R。可调 --delay、--weight、--temperature。
- gmm 和 HCL-VADE 为历史依赖，直接运行根目录入口即可。无 DMVC-CSG、DCL-MVC 或其他新损失。训练只读取 X，evaluate.py 单独读取 Y 做全数据集评分。历史种子经过筛选，不代表无偏随机重复。

## 输出与检查

runs/s7/full 等目录含 config.json、mNNN.json（训练损失）、pNNN.npz（轮末预测）、pNNN.json（下一 E 步边数与纠错计数）、latest.pt 和 done.json。run.sh 在所有指定组完成后生成 history.csv、final.csv，ACC、NMI、ARI 单位均为百分数。独立评分用 python evaluate.py --out runs。native 是固定评价噪声采样的原生路径预测，P 是解析后验，R 是图与纠错后分布。主结果优先报告 native，分开列 P 和 R。

本地 Windows CUDA 验证过短程配对、训练恢复和离线评分。第 101、201 轮纠错代码用短测模型单独调用验证，尚未完成组合模型的 300 轮训练或 Linux 实机验证。
