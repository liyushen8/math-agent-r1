# Math Agent R1

受 [Agent-R1](https://github.com/AgentR1/Agent-R1) 启发的单机工具调用智能体后训练项目。支持多步数学和模拟订单库存任务，可以用规则轨迹做 SFT 冷启动，再用 REINFORCE 或 GRPO 做强化学习。

订单场景的本地对照使用同一份 Qwen2.5-0.5B SFT 检查点和 12 道保留题。开启自动结算后，完成订单数从 11 提升到 12，模型调用从 60 降到 36。[查看实验细节](#订单自动结算)

| 数学题型 | 示例 |
| --- | --- |
| `classic` | `(7 + 3) × 4` |
| `precedence` | `7 + 3 × 4` |
| `nested` | `(7 + 3) × (8 - 4)` |
| `division` | `((7 + 3) × 12) ÷ 4` |
| `gcd` | `gcd(18, 24) + 5` |

默认使用 `mixed` 轮换这五种题型。计算器支持加、减、乘、整除和最大公因数，非法调用会收到错误反馈。嵌套题允许交换两个括号的计算顺序，最终结果也可以直接提交。

## 自测和演示

在 VS Code 终端的仓库根目录中运行。自测和演示只用 Python 标准库。

```bash
python3 -m math_agent test
python3 -m math_agent demo --task nested --eval-size 2 --trace --report demo.json
python3 -m math_agent demo --task orders --eval-size 3 --compare-auto-allocate
```

演示使用规则策略，`--trace` 会在 JSON 报告中保存每步动作和工具反馈。使用不同报告文件名可保留多次实验结果。

## 训练和评估

推荐 Python 3.12。训练和评估需要 PyTorch、Transformers 和本地 Qwen2.5-Instruct 模型目录，例如 Hugging Face 缓存中包含 `config.json` 的 snapshot。已有依赖的虚拟环境可以直接使用。

```bash
python3 -m pip install -e '.[train]'
BASE_MODEL=/absolute/path/to/Qwen2.5-0.5B-Instruct

python3 -m math_agent train --model "$BASE_MODEL" --algorithm reinforce \
  --seed 42 --steps 20 --group-size 4 --output checkpoints/reinforce --report reinforce-train.json

python3 -m math_agent train --model "$BASE_MODEL" --algorithm grpo \
  --seed 42 --steps 20 --group-size 4 --output checkpoints/grpo --report grpo-train.json

python3 -m math_agent eval --baseline "$BASE_MODEL" --model checkpoints/grpo \
  --seed 42 --eval-size 50 --trace --report grpo-eval.json
```

用相同的 `--seed`、`--task`、`--eval-size` 和 `--max-turns` 可以复用同一批评估题。评估会汇报正确率、JSON 对象率、工具调用成功率、工具使用率、平均轮数、截断率和分题型结果。训练报告包含每组奖励、损失和跳过更新的比例。性能数字取决于使用的模型和训练规模。

两种算法都使用组内标准化奖励，只更新最后一层注意力的 `q_proj`，并只对生成的 token 计算损失。默认 REINFORCE 每组更新一次。GRPO 增加了旧策略概率比裁剪、同批多轮更新和相对起始策略的 KL 正则；用 `--epochs`、`--clip-eps`、`--kl-beta` 调节。详见 [DeepSeekMath 论文](https://arxiv.org/abs/2402.03300)。

正确答案给主要奖励，错误轨迹中算到目标值有少量奖励，非法动作和工具调用有小额成本。组内奖励都相同时会跳过；至少更新一组才保存模型。设备默认自动选择，亦可指定 `--device cpu` 或 `--device cuda`。

## 项目结构

| 模块 | 职责 |
| --- | --- |
| `environment.py`、`prompting.py` | 安全整数工具、回合和 JSON 协议 |
| `data.py` | 多题型生成及固定训练和评估切分 |
| `policy.py`、`rollout.py` | Qwen 采样和多轮轨迹 |
| `rewards.py`、`trainer.py` | 轨迹奖励、组内优势和策略更新 |
| `evaluation.py`、`cli.py` | 分题型指标、基线对比及 JSON 报告 |

GitHub Actions 会在推送和拉取请求时运行标准库自测。

## 订单与库存实验

`--task orders` 使用本地模拟数据。模型先查订单，再查两仓库存，可以调用 `allocate` 试算。最终完成率要求订单和两仓查询齐全，且可发数量、缺货数量都正确。评估报告单列查询完整率，训练与评估使用不同的订单 ID 和数量组合。

```bash
python3 -m math_agent demo --task orders --eval-size 3 --trace
```

下面是基础模型、SFT 和 SFT 加 GRPO 的对照流程。先按上文设置 `BASE_MODEL`。SFT 从规则策略生成训练轨迹，只对助手动作计算损失，和 GRPO 一样仅更新最后一层的 `q_proj`。

```bash
python3 -m math_agent sft --task orders --model "$BASE_MODEL" --steps 40 \
  --epochs 2 --lr 0.001 --output checkpoints/orders-sft --report orders-sft.json
python3 -m math_agent train --task orders --model checkpoints/orders-sft --algorithm grpo \
  --seed 43 --steps 10 --group-size 4 --lr 0.00005 --output checkpoints/orders-rl --report orders-train.json
python3 -m math_agent eval --task orders --model checkpoints/orders-sft --baseline "$BASE_MODEL" \
  --eval-size 30 --trace --report orders-sft-eval.json
python3 -m math_agent eval --task orders --model checkpoints/orders-rl \
  --eval-size 30 --trace --report orders-rl-eval.json
```

两条评估命令使用相同的种子和题数。GRPO 报告分别记录采样、参考策略和优化更新耗时，以及生成吞吐和 CUDA 峰值分配显存。旧策略概率在第一次更新的前向中缓存，后续优化轮次复用，省去独立的一遍旧策略前向。参考策略的 KL 计算仍保留。实际节省的总耗时需要用同配置的实验测量。

### 小规模实测

本地 Qwen2.5-0.5B-Instruct 使用 40 条订单演示做两轮 SFT，之后以 2 组、每组 3 条轨迹运行 GRPO。其中 1 组有效，完成 2 次优化器更新。同一批 5 道保留题上，基础模型完成 0 道，仅 SFT 和 SFT 加 GRPO 均完成 5 道。这个样本用于验证流程，规模不足以估计更广的泛化能力或 GRPO 的增益。

该次 GRPO 的采样、参考策略与更新分别耗时 15.98、0.44、1.10 秒。阶段耗时受硬件、模型与生成长度影响。

### 订单自动结算

启用 `--auto-allocate` 后，模型仍负责正确查询订单和两个仓库。查询齐全时，环境使用工具返回的真实模拟记录计算可发和缺货数量，直接结束本轮。缺少查询时，模型猜中数值也无法通过。报告会标记答案来自模型还是结算规则。

下面的对照使用同一个检查点、同一批订单，并交替运行两种方式。报告给出总模型调用次数、完成率和评估耗时，计时不含模型加载。

```bash
python3 -m math_agent eval --task orders --model checkpoints/orders-sft \
  --eval-size 12 --seed 104 --compare-auto-allocate --trace --report orders-auto-eval.json
```

本地使用同一个 Qwen2.5-0.5B SFT 检查点，在 12 道保留订单上对比。逐轮结算完成 11 道，自动结算完成 12 道。模型调用从 60 次降到 36 次，评估耗时从 30.39 秒降到 18.72 秒。两种方式的前三步查询动作一致。这是单次本地推理实验，耗时会随硬件和运行负载变化。
