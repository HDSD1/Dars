# DARS 多无人机 MEC 实验

代码结构、仿真逻辑、配置优先级、GPU 启动和结果字段见[代码与实验说明](docs/code-guide.md)。

在仓库根目录运行命令。当前环境若已安装 NumPy、PyTorch、Matplotlib 和 PyYAML，可以直接开始。

```powershell
python -m pip install -r requirements.txt
python experiment.py --runs-dir results run configs/experiments/smoke.yaml
Start-Process .\results\index.html
```

`smoke.yaml` 是流程检查，包含 DARS、SAC、两组 `K/M` 和两个训练种子。它缩短了回合并降低了预热和批量大小，以验证模型更新和出图。

本机正式 GPU 实验使用 `D:\PythonEnvs\torch\python.exe`。启动长任务前，用[GPU 检查命令](docs/code-guide.md#在-windows-上运行)确认当前解释器可以使用 CUDA。

## 运行算法

```powershell
# 运行 DARS
python experiment.py --runs-dir results train --algo dars --scenario hotspot --episodes 5000 --seed 42 --name dars-main

# 临时修改场景参数和通用训练参数
python experiment.py --runs-dir results train --algo dars --scenario uniform --episodes 5000 --set K=3 --set M=25 --hparam LR_ACTOR=0.0002 --name uniform-k3-m25

python experiment.py algorithms
```

脚本启动时打印 `BATCH=...`，完成时打印结果目录和索引位置。训练默认使用方法原有的超参数和设备选择方式。

## 对比算法

论文主对比的四个基线都有独立预设，与完整 DARS 共用 KKT 资源分配。

| 算法 | `--algo` 名称 | 实现 |
|---|---|---|
| ESAC-PER | `esac_per_cvx` | [esac_per_agent.py](esac_per_agent.py) |
| SAC | `sac_cvx` | [sac_agent.py](sac_agent.py) |
| TD3 | `td3_cvx` | [td3_agent.py](td3_agent.py) |
| MADDPG | `maddpg_cvx` | [maddpg_agent.py](maddpg_agent.py) |

```powershell
python experiment.py plan configs/experiments/comparison.yaml
python experiment.py --runs-dir results run configs/experiments/comparison.yaml
```

主对比预设使用 2 架无人机、30 个用户、热簇和冷簇到达概率各 0.5。每个方法运行 42、43、44 三个种子，每个种子训练 15000 回合。可以在相应的 `configs/algorithms/<算法名>.yaml` 中设置单个基线的超参数。补充基线可选 `tp_drl`、`random`、`ppo_cvx`、`ddpg_cvx`、`greedy_cvx` 等，完整清单由 `python experiment.py algorithms` 列出。

## DARS 消融实验

| `--algo` 名称 | 配置含义 |
|---|---|
| `dars` | 完整方法 |
| `no_atten` | 去掉用户注意力 |
| `per_sac_cvx_no_surprise` | 去掉奖励偏差优先级，保留 TD-error PER |
| `per_sac_cvx_1step` | 使用单步回报 |
| `per_sac_no_cvx` | 用均分资源替换 KKT 分配，并重新训练策略 |

```powershell
# 在同一热点场景下批量对比完整方法和四个消融变体
python experiment.py --runs-dir results run configs/experiments/ablation.yaml

# 单独训练去掉注意力的变体
python experiment.py --runs-dir results train --algo no_atten --scenario hotspot --episodes 5000 --seed 42
```

上表各方法在 `configs/algorithms/` 都有独立预设。比较关闭无线充电前后的表现时，可以用 `--scenario hotspot-nowct` 或批量运行 `configs/experiments/scenario-comparison.yaml`。

## 配置批量实验

```powershell
python experiment.py plan configs/experiments/hotspot-sweep.yaml
python experiment.py --runs-dir results run configs/experiments/hotspot-sweep.yaml
python experiment.py --runs-dir results run configs/experiments/scenario-comparison.yaml
python experiment.py plan configs/experiments/user-count-sweep.yaml
```

- `configs/scenarios/` 存放场景预设。内置 `hotspot`、`uniform` 和 `hotspot-nowct`。在预设的 `parameters` 中添加 `K`、`M`、`E_BATTERY_INIT` 或其他场景参数。场地大小、时隙数和网络维度会随相关参数重新计算。
- `configs/algorithms/` 存放超参数预设。可以新建 `dars-n5.yaml`，将下面的内容写进去，再用 `--algo dars-n5` 或加到实验文件的 `algorithms`。新增算法实现后，在 `src/dars/agents.py` 注册工厂。
- `configs/experiments/` 定义实验矩阵。组合可以直接覆盖参数，也可以使用 `scenario` 和 `parameters` 引用不同场景。单轴扫参设置 `sweep_axis` 即可用参数值作图。实验文件可以指定共同的 `eval_seeds`，默认为 10000 到 10049。

```yaml
agent: dars
parameters:
  N_STEP: 5
  LAMBDA_SURPRISE: 0.2
```

参数优先级依次是代码默认值、场景预设、组合覆盖、实验的通用训练参数、算法预设。传统的 `run_sensitivity.py` 训练命令也会使用新批次目录，`--plot_only` 仍用于重画历史结果。

## 找结果、补跑和重画

从 [results/index.html](results/index.html) 按批次、场景、算法、种子、参数和状态筛选。上面的命令通过全局选项 `--runs-dir results` 将新批次写入 `results/`。省略该选项时，程序默认使用 `runs/`。本机已有批次在 `results/` 中有同名目录链接，运行中的训练会继续更新原始文件。

每批次的 `summary.csv` 一行对应一个计划组合，`aggregate.csv` 按训练种子聚合，`figures/` 存放批次对比图。单次运行的文件结构如下。

```text
results/<批次>/<组合>/<算法>/seed-<种子>/attempt-001/
  config.resolved.json   生效参数与环境开关
  run.json               状态、运行耗时、Git 版本、源码摘要和运行环境
  train.csv / train.log  逐回合训练指标和终端日志
  eval.csv               共享评估种子的逐回合指标
  traces.npz             首个评估种子的轨迹、电量、关联和可用的注意力
  model.pth              可训练算法的模型权重
  figures/               轨迹、电量和可用的注意力图，均有 PNG 和 PDF
```

```powershell
# 将下方字符串替换为控制台打印的 BATCH 值
$Batch = '你的批次名'
python experiment.py --runs-dir results report $Batch
python experiment.py --runs-dir results run configs/experiments/hotspot-sweep.yaml --resume $Batch
python experiment.py --runs-dir results list
```

用原实验配置补跑，已完成的组合会跳过，未完成的组合从头训练并保留各次尝试。重画直接读取保存的 CSV 和 NPZ。图中的误差范围为训练种子间的样本标准差。跨用户数比较优先看 `rho`、评估时延和回合完成率，因为原奖励含用户总数因子。`results/` 中的模型、日志和图属于本地实验产物，由 Git 忽略。
