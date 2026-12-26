# 从实验文件复核论文中的数字

[回到首页](../README.md) · [模型设置](model.md) · [数据字段](expert.md)

## 证据索引

| 要回答的问题 | 文件 | 复核办法 |
|---|---|---|
| 早期哪些控制方案改善了门角？ | [pilots.csv](../results/pilots.csv) | 按 experiment 分成 14 组，每组 10 次。用 peak_deg 求均值，按 success 计数。不同组可能重复使用场景 |
| 历史模型如何划分训练与测试？ | [split.json](../results/split.json) | 按环境与 seed 联合识别。训练列表是 122 个编号的并集，标准去掉 300、301，复杂去掉 270、285。每组各 120 训练、20 验证、10 测试 |
| 旧版三相机是否提升开门角度？ | [pairs.csv](../results/pairs.csv) 与 [validation.csv](../results/validation.csv) | 对齐 scene、seed 和 model_id。peak 为最大角度，final 为终角。dual 为旧检测器的累计双指接触秒数。验证损失另外统计 |
| 新专家采集通过率如何？ | [合格清单](../results/expert.csv) 和 [拒绝清单](../results/rejections.csv) | 标准 50/57，复杂 50/59。12 条接触中断，4 条未夹稳。结果受收满 50 条即停止的规则影响 |
| 能否重查每个物理步？ | [终检](../results/audit.json) 与 [示例轨迹](../results/pull_example.csv) | 汇总覆盖入选的 100,000 个拉动步。公开明细只覆盖复杂种子 11。全量接触复查需原始文件 |
| 训练何时结束？ | [mixed.json](../results/mixed.json) | phase 为 complete，completed 为 5，末轮 step 为 870。每轮 435 次参数更新，共 2,175 次。总计时还包含初始化与保存 |
| 模型是否正确接入三路？ | [遮挡测试](../results/verified.json)、[显存探针](../results/training_memory.json) 和 [延时](../results/latency.json) | 分开检查张量分段、训练峰值和推理时延。探针只用于资源估算 |

历史 300 条示范曾用于早期对照，后续只保留其中标准和复杂各 50 条。新版 100 条采用新的专家和执行节拍，划分与历史实验独立。即使种子编号相同，也不要把两批样本合并统计。

## 代码与环境

实验记录中的环境包括 Python 3.11、SAPIEN 3.0.0b1、mplib 0.2.1、PyTorch 2.8.0+cu128 和 Transformers 5.0.0rc0。另用到 OpenCV、NumPy、SciPy、h5py、OmegaConf、PyYAML 和 imageio-ffmpeg。以下链接固定上游基线版本，项目另有本地修改。

- [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) 提供任务和仿真框架。[PIPER-X 描述文件](https://github.com/agilexrobotics/agx_arm_urdf/tree/680fa925cd00db7e2628563d2edc5540963045de) 是机械臂迁移的参考。
- [LiLa-WAM](https://github.com/teee000/LiLa-WAM/tree/339860f65d5cde9e229c037b672889bc4f70497c) 提供动作模型与训练封装。预训练来源为 `yangfan97/LiLa-WAM_RoboTwin2_0` 和 `facebook/dinov3-vitl16-pretrain-lvd1689m`。请遵循各上游的获取及使用条件。

### 采集端

[episode.py](../capture30/episode.py) 包含轨迹规划与接触判定，[video.py](../capture30/video.py) 同步保存视频和训练帧，[audit.py](../capture30/audit.py) 复查接触、时间轴与文件。三份源文件均与原实验机 SHA-256 一致。代码依赖原工程目录中的 mapping、wrist、定制任务、机器人资产和场景配置。终检还会检查历史数据保留数量。单独克隆本仓库无法启动该仿真。

### 训练端

1. 将上游 LiLa-WAM 源码目录加入 PYTHONPATH，确保可导入 train 与 models.model_runner。使用 Linux 和支持 BF16 的 CUDA 设备。
2. 在 methods/lila 下准备可信的 checkpoint.pt、dino 目录和 repo/data-500-taskcond/open_microwave/task_cond.npy。具体路径见 [config.yaml](../methods/config.yaml)。[stats.json](../methods/stats.json) 只保留运行时读取的全局动作与状态范围及元信息。
3. 在 capture30 下恢复原始 audit.json、manifest.json 及 dataset。清单每行对象包含 group、seed、frames 与相对 path 等字段，例如 `dataset/open_microwave/demo_clean/data/episode0000.hdf5`。公开 CSV 仅供统计。检查三路 JPEG 的通道顺序和帧号，避免重复交换红蓝通道。
4. [mixed100.py](../methods/mixed100.py) 沿用原训练循环。公开版将初始化和图像标准化拆入 [build_model.py](../methods/build_model.py)，使用相对路径和受限权重加载。依赖就绪后在仓库根目录运行 `python3 methods/mixed100.py`。输出到 methods/mixed100，已有 latest.pt 时停止。检查点只保存模型和历史，未保存优化器状态。
5. 在原始检查点目录下用 `sha256sum -c /path/to/results/checkpoints.sha256` 核对首轮和末轮文件。校验值只识别原始文件。按时间预算训练会随硬件速度改变完成轮数，复现实验应另记实际轮数和更新次数。

公开版做了静态检查和统计复核，未在独立 GPU 环境重跑。复核统计时使用 `python3 scripts/report.py`，不要开启会跳过断言的优化模式。

## 毕设写作建议

方法章节可按“旧版角度达标但抓持短暂 → 引入把手级接触约束 → 统一动作时间轴 → 学习三视角融合与联合未来目标”组织。结果章节分开报告专家通过率、训练损失、推理开销和学习策略闭环指标。引用本项目时记录仓库链接、提交 SHA、结果文件名和统计单位。模型原理请同时引用 [LiLa-WAM 原论文](https://arxiv.org/abs/2608.03701) 和对应上游版本。

下一轮建议预先固定未见场景，按环境与型号分层。对每种策略记录峰值角、终角、首次失去双指接触的时刻、持续夹持比例和严格成功率。对没有建立双指接触的轨迹单列失败，避免只在已抓稳样本上计算成功率。先固定训练窗口和更新次数，对比仅头部、三视角输入配头部未来、三视角输入配联合未来。若增加触觉，另做同条件的有无触觉对照。上述实验尚待开展。
