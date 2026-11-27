# NoiseBank

NoiseBank 探索冻结 flow-matching 机器人策略的一个问题。**根据当前观测选择初始噪声，能否超过在开发集上选出一份噪声并始终使用的 Golden Ticket？** 选中的张量直接传入动作生成器。每次重规划只生成一个动作块，策略参数保持冻结。

在 SmolVLA 的 LIBERO-Spatial 抓放任务上，NoiseBank 成功 **9/16**，Golden Ticket 成功 **10/16**。两者的配对成功率差为 **−6.25 个百分点**，按 8 个父模板聚类的 bootstrap 95% 区间为 **[−25.0, +12.5] 个百分点**。开发分支观察到了候选排序翻转，留出布局上的结果尚未显示条件选噪声优于固定票。

## 实验结果

### LIBERO-Spatial

任务是将桌中央的黑碗放到盘上。饼干盒放到黑碗两侧，标称横向距离在开发布局上为 14 cm，在测试布局上为 15.5 cm。开发使用模板 0–2，测试使用模板 6–13。策略每次输出 50 步动作块，执行前 5 步，单回合最多 280 步。四个候选噪声张量形状为 `(1, 50, 32)`，由 CPU PyTorch 随机种子 1020–1023 生成。

- **固定票搜索。** 四个候选各跑 6 个完整开发回合。`z1` 成功 4/6，其余各 0/6。
- **单次替换分支。** 每个开发布局重放到同一抓取前状态，替换一个动作块的噪声，随后用高斯噪声续跑。每组候选共享 3 套后续噪声序列，共 72 个分支。−侧的 `z0` 成功 6/9，+侧的 `z2` 成功 5/9，分别为该侧最佳。模板 2 上，`z0` 在 −侧优于 `z2`（3/3 对 2/3），`z2` 在 +侧优于 `z0`（3/3 对 2/3）。
- **闭环测试。** 8 个留出模板各跑两个侧别，每个布局配对运行四组方法。NoiseBank 在首个合格抓取前时刻用 32 × 32 图像和两侧原型检索，只替换一次噪声。其余重规划使用 `z1`。反向匹配交换两侧候选，沿用相同触发规则。触发器使用仿真提供的碗坐标与高度。

| 方法 | 放到盘上 | 成功率 | 曾抬起碗 |
| --- | ---: | ---: | ---: |
| 每次重新采高斯噪声 | 4/16 | 25.00% | 8/16 |
| Golden Ticket | 10/16 | 62.50% | 10/16 |
| NoiseBank | 9/16 | 56.25% | 11/16 |
| 反向匹配 | 8/16 | 50.00% | 9/16 |

| NoiseBank 配对比较 | 胜／负／平 | 差值（百分点） | 95% 区间（百分点） |
| --- | ---: | ---: | ---: |
| 对 Golden Ticket | 2／3／11 | −6.25 | [−25.00, +12.50] |
| 对反向匹配 | 2／1／13 | +6.25 | [−12.50, +25.00] |
| 对默认高斯 | 5／0／11 | +31.25 | [+6.25, +56.25] |

侧别检索在 16 个留出布局上全部正确。替换以后，开发分支用高斯续跑，闭环用 `z1` 续跑，这会影响抓牢、搬运和最终放置。NoiseBank 还使用了额外的 72 个开发分支，因此两种方法的开发交互预算不同。下一轮可先用 `z1` 统一两阶段的续跑策略，再用更多独立父模板复核单次干预价值。

### 二维避障

脚本在无障碍示范上训练一个小型条件 flow 并冻结，再检验障碍几何是否足以选择绕行噪声。模型观察目标位置，NoiseBank 检索还使用障碍的位置。每个测试分布包含 200 个父布局、每个两侧，在 5 个候选池上评估。每个池含 12 份噪声。

| 分布 | 默认高斯 | Golden Ticket | 打乱匹配 | NoiseBank |
| --- | ---: | ---: | ---: | ---: |
| 留出布局 | 50.80% | 59.95% | 54.75% | 100.00% |
| 障碍更靠近直线路径 | 64.45% | 89.90% | 79.90% | 100.00% |

该诊断可直接读到障碍几何，每个受测布局的候选池都恰好有可行轨迹。不同候选池复用了父布局与同一个模型，表中的 2,000 条每分布是评估记录数。

## 从原始记录重算表格

以下命令从仓库根目录运行。统计与二维实验使用 Python 3.10 和 NumPy 1.26.4，可在 CPU 上完成。逐回合 CSV 位于 `results/`。

```bash
git clone https://github.com/ProgrammerLeo3/noisebank.git
cd noisebank
python3.10 -m venv .venv-cpu
.venv-cpu/bin/python -m pip install numpy==1.26.4
(
  cd results
  ../.venv-cpu/bin/python ../summarize_libero.py
  ../.venv-cpu/bin/python ../summarize_planar.py
)
```

`summarize_libero.py` 把同一父模板的两侧一起重抽样，使用随机种子 34 进行 50,000 次 bootstrap。`results/libero_branch.csv` 中的 `continuation` 取值为 0–2，`success` 是官方终局条件，`lift` 表示执行过程中目标碗连续至少 5 步超过起始高度 3.5 cm。

## 从头运行二维实验

```bash
mkdir -p runs/planar
(
  cd runs/planar
  OPENBLAS_NUM_THREADS=1 ../../.venv-cpu/bin/python ../../planar.py
  ../../.venv-cpu/bin/python ../../summarize_planar.py
)
cmp results/planar_results.csv runs/planar/planar_results.csv
```

脚本从随机种子 `20261127` 开始训练 2,500 步，生成两种测试分布的 4,000 条评估记录。训练所得的权重和 CSV 写入 `runs/planar/`。原始 CSV 可用于逐行比较。

## 从头运行 LIBERO 实验

### 1. 安装依赖并准备模型和仿真资源

正式实验使用 Ubuntu 22.04 x86_64、Python 3.10.12、RTX 5090、PyTorch 2.8.0+cu128、LeRobot 0.4.3、hf-libero 0.1.5、robosuite 1.4.0 和 MuJoCo 3.8.1。机器需要兼容 CUDA 12.8 的 NVIDIA 驱动，并支持 EGL 渲染。模型约 1.22 GB，仿真资源约 422 MB，另需为 Python 和 CUDA 依赖预留空间。

```bash
sudo apt-get update
sudo apt-get install -y libegl1 libgl1 libglib2.0-0 libglfw3
nvidia-smi
uv venv --python 3.10 .venv-libero
uv pip install --python .venv-libero/bin/python --no-deps \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match -r requirements-libero.txt
.venv-libero/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
.venv-libero/bin/python prepare_libero.py
```

`requirements-libero.txt` 固定了原实验环境中的版本。LeRobot 0.4.3 的依赖声明给 PyTorch 和 torchvision 设置了低于本次运行版本的上限，因此按原实验组合安装完整清单并使用 `--no-deps`。`uv` 可按官方文档安装。[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)

`prepare_libero.py` 会把资源写入 `runs/libero/`，生成适合当前机器的 LIBERO 配置，并校验完整策略权重的 SHA-256。SmolVLM 只下载配置与分词文件，其动作策略权重随 SmolVLA 检查点加载。若 Hugging Face 连接受限，可仅在下载这一步设置 `HF_ENDPOINT` 为可用的兼容端点。

| 资源 | 固定版本 |
| --- | --- |
| [SmolVLA LIBERO 检查点](https://huggingface.co/HuggingFaceVLA/smolvla_libero/tree/6721902bc4d61e50a3bfdb11dfb4cb626f05d102) | `6721902bc4d61e50a3bfdb11dfb4cb626f05d102` |
| [SmolVLM 配置与分词器](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad) | `4cde9d208e19519c36917aa170fffc7e381aa0ad` |
| [LIBERO 仿真资源](https://huggingface.co/datasets/lerobot/libero-assets/tree/0b3ea86be5fe169d0fd036ae63d1070ec09e90f6) | `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6` |

### 2. 自检、建库和闭环评测

从仓库根目录运行以下命令。正式阶段的 CSV 使用追加写入。重复跑某阶段前，把已有的同名输出移出 `runs/libero/`。如重跑 `branch`，图像参考会同时重新生成。

```bash
bash run_libero.sh smoke
bash run_libero.sh fixed
bash run_libero.sh branch
TEST_IDS=6,7,8,9,10,11,12,13 bash run_libero.sh baseline
TEST_IDS=6,7,8,9 RESULT_PATH=libero_closed_a.csv bash run_libero.sh closed
TEST_IDS=10,11,12,13 RESULT_PATH=libero_closed_b.csv bash run_libero.sh closed
(
  cd runs/libero
  ../../.venv-libero/bin/python ../../summarize_libero.py
)
```

- `smoke` 检查同一观测与噪声的动作一致性，并输出布局截图。日志应出现 `SMOKE_OK`。
- `fixed` 写入 24 条完整开发回合，`branch` 写入 72 条分支并生成 6 份图像参考数组。
- `baseline` 输出 32 条闭环记录，两个 `closed` 文件各包含 16 条闭环记录。统计脚本在 `runs/libero/` 运行时读取新结果，在 `results/` 运行时读取首轮记录。

复核时，首轮的两个统计脚本已在本机执行，二维实验从头生成的 CSV 与原始 CSV 逐字节一致。新的 GPU 安装、下载和启动流程尚未在第二台 Linux GPU 机器上完整跑通。渲染、浮点和模拟器行为可能随驱动与平台变化，首轮 CSV 提供了可比较的逐回合结果。

## 代码位置

| 文件 | 作用 |
| --- | --- |
| `libero_run.py` | 候选噪声注入、快照前缀重放、视觉匹配与闭环评测 |
| `prepare_libero.py`、`run_libero.sh` | 下载固定版本资源并启动仿真 |
| `planar.py` | 二维 flow 训练与避障诊断 |
| `summarize_libero.py`、`summarize_planar.py` | 从逐回合 CSV 计算统计量 |
| `results/` | 首轮实验的原始 CSV |

相关工作包括 Golden Ticket 的固定噪声选择与 LIBERO 仿真基准。[Golden Ticket](https://arxiv.org/abs/2603.15757) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
