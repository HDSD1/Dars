# DARS 代码与实验说明

本项目仿真多无人机辅助移动边缘计算。无人机移动并为地面用户处理卸载任务，同时在飞行和计算的能量约束下利用无线充电。策略输出无人机运动和用户卸载比例，环境计算用户关联、资源分配、任务时延和电量变化。训练、评估、扫参和出图统一由 [experiment.py](../experiment.py) 调度。

## 代码结构

| 文件或目录 | 职责 |
|---|---|
| [experiment.py](../experiment.py) | 命令行入口，根据实验矩阵依次启动独立进程，管理批次、补跑和报告。 |
| [config.py](../config.py) | 场景物理量与算法默认值，派生时隙数、状态维度、动作维度及充电站位置。 |
| [UAV_env.py](../UAV_env.py) | 仿真环境，包括用户任务、无人机运动、无线充电、资源分配、动作约束检查和奖励。 |
| [state_normalization.py](../state_normalization.py) | 按当前场景对电量、坐标和任务量等状态量归一化。 |
| [DARS.py](../DARS.py) | DARS 的用户注意力、SAC 策略、双优先级经验回放和多步回报。 |
| [src/dars/agents.py](../src/dars/agents.py) | 算法注册表。根据命令行算法名构建对应策略并指定资源分配方式。 |
| [src/dars/configuration.py](../src/dars/configuration.py) | 读取 YAML、校验参数、计算有效配置、展开运行组合。 |
| [src/dars/training.py](../src/dars/training.py) | 各算法共用的训练循环，负责环境交互、经验收集、模型更新和检查点。 |
| [src/dars/evaluation.py](../src/dars/evaluation.py) | 按指定评估种子运行策略，记录逐回合指标和首个评估回合的轨迹。 |
| [src/dars/records.py](../src/dars/records.py) | 子进程入口及记录器，写入有效配置、运行状态、环境版本和逐回合数据。 |
| [src/dars/reporting.py](../src/dars/reporting.py) | 从已保存数据生成索引、汇总表和 PNG、PDF 图。 |
| `configs/` | 场景、算法和实验矩阵的 YAML 预设。 |
| `results/` | 本说明中统一使用的结果目录，包含新批次、索引、图表和历史格式的结果。 |
| `runs/` | 省略 `--runs-dir` 时的默认输出目录。本机原有批次继续写在这里，也可从 `results/` 的同名目录链接访问。 |
| `paper/` | 论文相关文件。 |

每一个**场景组合 × 算法 × 训练种子**对应一个独立运行。入口在启动子进程前写好 `config.resolved.json`。子进程通过 `DARS_RUN_CONFIG` 指定该文件，`config.py` 在环境与算法导入前读取快照。环境、状态归一化和模型因此共享同一组 `K`、`M` 和派生维度。

## 单个时隙怎么计算

1. `UAVEnv.reset()` 初始化无人机位置、电量、用户位置和任务。用户属于固定的四个空间簇，位置每时隙围绕各自簇中心重新采样。
2. 环境观测由无人机电量与位置、用户位置与任务量、任务活跃标记、充电站相对信息、时隙进度组成，状态维度为 `6*K + 4*M + 1`。
3. 策略给出每架无人机的两个方向分量及速度分量、每个用户的卸载分量，动作维度为 `3*K + M`。环境把卸载分量映射到 `[0, 1]`。
4. 环境根据飞行后的位置做距离优先关联，给受服务的活跃卸载用户分配带宽和边缘算力。主对比方法共享 KKT 闭式分配，均分消融使用等额分配。
5. 环境检查飞行阶段能量、悬停计算阶段能量和边缘任务的完成期限。原动作不可行时，安全层从有限候选集中选取距离最近的可行动作。训练回放保存策略提出的动作，环境当步返回的 `info` 提供实际执行动作和干预状态。
6. 环境扣除能耗、计入充电、生成时隙奖励和下一时隙状态。达到回合时隙上限或触发环境终止条件时结束回合。

DARS 的共享运动头根据每架机的电量、最近充电站的相对位置、两个尺度的未覆盖需求和队友相对几何生成动作。整体平移用户、无人机与充电站，运动输出保持一致。共享卸载头使用含最近无人机距离的逐用户注意力表示。重新编号无人机或用户时，对应动作随之重排，双 Q 估值保持一致。DARS 默认采用六步回报，经验回放优先级同时考虑 TD 误差和奖励对移动平均值的偏差，后者的默认权重为 `LAMBDA_SURPRISE=0.3`。

## 场景与配置

默认场地为 **500 m × 500 m**，有 **2 架无人机、30 个用户、4 个无线充电站**。无人机固定飞行高度 **100 m**，每架初始电量 **40 kJ**。一个回合最多 **50 个时隙**，每个时隙包含 **1 秒飞行和 7 秒悬停计算**。

| 场景预设 | 生效的任务模式 | 无线充电 |
|---|---|---|
| `hotspot` | 默认热簇 0.9、冷簇 0.1，每回合分三阶段轮转 | 开启 |
| `uniform` | 每个用户每时隙统一按 0.5 概率产生任务 | 开启 |
| `hotspot-nowct` | 默认热簇 0.9、冷簇 0.1，分三阶段轮转 | 关闭 |

主对比和地面用户数扫描显式覆盖热簇和冷簇概率为 **0.5 / 0.5**，因此保持四簇空间分布，各簇具有相同的任务到达率。消融预设继承 `hotspot` 的 **0.9 / 0.1**。对照不同批次时，以各自的 `config.resolved.json` 为准。

| 改动 | 位置 |
|---|---|
| 无人机数、用户数、充电站数 `N_WCT`、场地、热点概率、电池容量 | `configs/scenarios/*.yaml` 的 `parameters`，或实验 YAML 的 `cases`。单次训练可用 `--set N_WCT=0` 运行无站场景。 |
| 热点和无线充电开关 | 场景 YAML 的 `environment`，字段为 `use_hotspot`、`disable_wct`。 |
| 学习率、批量大小、预热步数等共用参数 | 实验 YAML 的 `training`，或单次命令的 `--hparam`。 |
| 单个算法的参数，如 DARS 的 `N_STEP` | `configs/algorithms/<预设名>.yaml` 的 `parameters`。 |
| 场景组合、训练种子、评估种子、回合数 | `configs/experiments/*.yaml`。 |

覆盖顺序从低到高为 **代码默认值 → 场景预设 → 实验组合 → 共用训练参数 → 算法预设**。实验中的 `episodes` 和 `seeds` 决定训练预算和种子。解析器完成参数校验后才计算状态与动作维度，增加用户数时直接设置 `M` 即可。

下面的 YAML 在两个用户规模下比较两种算法，训练种子固定为 42。省略 `eval_seeds` 时，使用 10000–10049 共 50 个评估种子。

```yaml
name: compare-user-count
scenario: hotspot
algorithms: [dars, sac_cvx]
seeds: [42]
episodes: 15000
sweep_axis: M
cases:
  users-15: {M: 15, HOTSPOT_HOT_PROB: 0.5, HOTSPOT_COLD_PROB: 0.5}
  users-20: {M: 20, HOTSPOT_HOT_PROB: 0.5, HOTSPOT_COLD_PROB: 0.5}
```

`cases` 也可以为每个组合指定 `scenario` 和 `parameters`，例如 [scenario-comparison.yaml](../configs/experiments/scenario-comparison.yaml) 中的热点、均匀任务和无充电场景。

## 算法入口

| 算法 | `--algo` 值 | 实现 |
|---|---|---|
| 完整 DARS | `dars` | [DARS.py](../DARS.py) |
| ESAC-PER | `esac_per_cvx` | [esac_per_agent.py](../esac_per_agent.py) |
| SAC | `sac_cvx` | [sac_agent.py](../sac_agent.py) |
| TD3 | `td3_cvx` | [td3_agent.py](../td3_agent.py) |
| MADDPG | `maddpg_cvx` | [maddpg_agent.py](../maddpg_agent.py) |
| 去掉用户注意力 | `no_atten` | [no_atten.py](../no_atten.py) |
| 去掉奖励偏差优先级 | `per_sac_cvx_no_surprise` | `DARS.py`，设 `LAMBDA_SURPRISE=0` |
| 单步回报 | `per_sac_cvx_1step` | `DARS.py`，设 `N_STEP=1` |
| 均分资源下重新训练 DARS | `per_sac_no_cvx` | `DARS.py` 和 `UAV_env.py`，关闭 KKT 分配 |

`experiment.py algorithms` 还会列出 TP-DRL、随机策略、DDPG、PPO、贪心等可用名称。新增实现时，在 [agents.py](../src/dars/agents.py) 注册工厂，返回策略对象、是否需要训练和环境选项。共用训练器调用 `select_action`，需要训练的方法还提供 `store`、`buffer.ready`、`learn` 和 `save`。通过算法 YAML 可以给同一个实现配置多个超参数预设。

固定模型的资源分配对照可用 [eval_resource_ablation.py](../eval_resource_ablation.py)。它加载同一个 DARS 检查点，分别评估 KKT 和均分资源，可用 `--model` 指定权重路径。模型的状态与动作维度须匹配脚本载入的环境配置。

## 在 Windows 上运行

命令从仓库根目录运行。[requirements.txt](../requirements.txt) 列出了 NumPy、PyTorch、Matplotlib 和 PyYAML。本机已经验证可用的 CUDA 环境是 `D:\PythonEnvs\torch\python.exe`。确认 CUDA 可用后，用同一解释器启动实验。

```powershell
$Python = 'D:\PythonEnvs\torch\python.exe'
& $Python -c "import numpy, torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
& $Python experiment.py algorithms
```

内置强化学习算法在 PyTorch 检测到 CUDA 时把模型放在 GPU 上。环境仿真和部分经验回放运算仍在 CPU 上执行。实际模型设备记录在单次运行的 `run.json` 中，可查看 `runtime.device`。

| 预设 | 用途 |
|---|---|
| [smoke.yaml](../configs/experiments/smoke.yaml) | 用较短预算检查训练、模型更新、评估和出图流程。 |
| [comparison.yaml](../configs/experiments/comparison.yaml) | DARS 与四个主基线，30 用户，种子 42、43、44，每组 15,000 回合。 |
| [ablation.yaml](../configs/experiments/ablation.yaml) | 完整 DARS 和四个算法消融变体。 |
| [hotspot-sweep.yaml](../configs/experiments/hotspot-sweep.yaml) | 扫描热簇任务概率 0.6 至 1.0，冷簇概率取 `1 - 热簇概率`。 |
| [scenario-comparison.yaml](../configs/experiments/scenario-comparison.yaml) | 比较热点、均匀任务和无无线充电场景。 |
| [user-count-sweep.yaml](../configs/experiments/user-count-sweep.yaml) | 扫描 15、20、25、30、35 个用户，五个方法共 25 组，种子 42，每组 15,000 回合。 |

```powershell
# 预览和运行地面用户数实验
& $Python experiment.py plan configs/experiments/user-count-sweep.yaml
& $Python experiment.py --runs-dir results run configs/experiments/user-count-sweep.yaml

# 单独运行算法，并覆盖场景和学习率
& $Python experiment.py --runs-dir results train --algo td3_cvx --scenario uniform --episodes 5000 --seed 42 --set M=25 --hparam LR_ACTOR=0.0002
```

`plan` 只校验和展开组合。每次 `run` 或 `train` 会建立新的批次，组合按 YAML 中的顺序串行运行。命令输出的 `BATCH` 值就是批次目录名。

## 训练记录与评估口径

使用 `--runs-dir results` 时，每次运行写入 `results/<批次>/<组合>/<算法>/seed-<训练种子>/attempt-<编号>/`。训练过程中逐回合写入 `train.csv`，评估完成后写入 `eval.csv`。

| 文件 | 内容与用途 |
|---|---|
| `experiment.json` | 批次级文件，保存输入定义、所有展开组合和源码版本。 |
| `config.resolved.json` | 单次运行的实际参数和环境开关，包括状态、动作维度及是否使用 KKT 分配。 |
| `run.json` | 状态、时间、Python 与 PyTorch 版本、设备、Git 提交及源码摘要。 |
| `train.log`、`train.csv` | 终端日志、训练回合、累计环境步数、回合指标、更新次数及安全层统计。 |
| `checkpoint.pth`、`model.pth` | 可训练方法每 250 回合保存一次检查点，训练结束保存最终模型。 |
| `eval.csv` | 关闭探索噪声的逐回合评估。对比方法在同一场景下使用相同的评估种子。 |
| `traces.npz` | 首个评估回合的无人机与用户位置、电量、关联、阶段以及可用的注意力分数。 |

时延以秒计。对每个活跃用户，以全本地计算时延为基准，时延缩减比例 `rho` 等于 `1 - 实际时延 / 全本地时延`。环境先在每个时隙对活跃用户取平均，训练器和评估器再对回合中记录的时隙取平均。

常规时隙的服务收益为 `M × rho`。设 `b_k` 为第 k 架无人机在时隙结束时的剩余电量比例，低电量扣分为 `(5 × M / 15) × Σ max(0, 0.30 - b_k)²`。当有 20 个用户、一架无人机剩余 15% 电量且其他无人机均高于阈值时，该时隙扣 0.15 分。配置快照中的 `REWARD_BATTERY_PENALTY` 是 15 用户时的参考系数，`REWARD_BATTERY_PENALTY_EFFECTIVE` 是实际使用的系数。

默认配置下，护盾成功修正动作的额外扣分为 0。搜索失败时，该步奖励为 `-M` 并结束回合。跨用户数比较时一并查看时延、`rho` 和回合完成率。

`eval.csv` 中的 `completed` 在回合达到时隙上限且无安全层搜索失败时为 1，其均值即评估回合完成率。`survival_steps` 记录实际经历的时隙数，`shield_interventions` 和 `shield_failures` 分别记录安全层干预和搜索失败次数。

`min_battery_j` 取所有无人机在时隙开始、飞行后和服务结束时的最低电量。`min_battery_ratio` 为该值除以单机初始电量。首步触发安全层搜索失败时，两列使用当时的实际电量。

## 进度、出图和补跑

1. 用 `python experiment.py --runs-dir results list` 刷新本地 [结果索引](../results/index.html)。索引可按批次、场景、算法、种子、状态和参数筛选。长训练的即时进度写在当前运行的 `train.csv` 尾行，`run.json` 的时间字段记录状态切换。
2. 批次结束后会生成 `summary.csv`、`aggregate.csv`、`report.json` 和 `figures/`。需要提前查看已完成组合时，可通过 `report` 从磁盘记录生成一次当前汇总。
3. `summary.csv` 每个计划组合一行，包含状态和运行路径。报告先对各评估回合求均值，再按训练种子聚合到 `aggregate.csv`。误差线表示训练种子之间的样本标准差。只有一个训练种子时，标准差栏为空。
4. `figures/evaluation.png` 和同名 PDF 存放评估对比。每个场景的训练曲线以累计环境步数作横轴，并按配置使用滑动平均。单次运行的轨迹、电量和可用注意力图位于它自己的 `figures/`。重画图表直接读取保存的数据。

```powershell
$Batch = '替换为控制台输出的批次名'
& $Python experiment.py --runs-dir results list
& $Python experiment.py --runs-dir results report $Batch
```

补跑已有批次时，使用原来的实验 YAML，并在原进程停止后启动 `--resume`。参数解析结果和 Python 源码摘要须与原批次一致。完成的组合会跳过，未完成组合会从第 1 回合开始并写入新的 `attempt` 目录。现有模型文件提供权重保存和加载，完整续训还需要保存优化器、经验回放和随机数状态。

```powershell
& $Python experiment.py --runs-dir results run configs/experiments/user-count-sweep.yaml --resume $Batch
```

Windows 进入睡眠时训练暂停，恢复后仍由原进程继续执行。确认长任务进度时，优先查看最新的训练行和后台进程。

## 旧入口与代码检查

| 入口或文件 | 用途 |
|---|---|
| [train_unified.py](../train_unified.py) | 历史命令行，复用统一训练循环，按旧格式输出到 `results/`。 |
| [run_sensitivity.py](../run_sensitivity.py) | 旧扫参命令将新批次写入 `runs/`，`--plot_only` 读取 `results/` 的历史格式。要在 `results/` 启动新批次，可用上面的 `experiment.py` 命令。 |
| [run_multiseed.py](../run_multiseed.py)、[run_ablation.py](../run_ablation.py)、[train.py](../train.py) | 历史实验入口，已有结果可配合根目录的 `plot_*.py` 和 `verify_*.py` 查看。 |
| [test_energy_shield.py](../test_energy_shield.py) | 检查安全层候选预演、分阶段能量、期限、边界反射等行为。 |
| [tests/test_experiment_workflow.py](../tests/test_experiment_workflow.py) | 检查配置解析、场景切换、维度派生和独立环境种子。 |
| [tools/user_order_permutation_test.py](../tools/user_order_permutation_test.py) | 对指定的 DARS 检查点诊断用户排列改变后策略输出的行为。 |
| [tools/model_complexity_and_permutation_report.py](../tools/model_complexity_and_permutation_report.py) | 在多组 `K/M` 下检验用户与无人机置换，并测量各算法的参数量和单步策略推理耗时。 |

```powershell
& $Python -m unittest test_energy_shield -q
& $Python -m unittest discover -s tests -q
```
