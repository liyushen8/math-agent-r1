# Math Agent R1

受 [Agent-R1](https://github.com/AgentR1/Agent-R1) 启发的单机数学智能体后训练项目。模型看到题目和工具接口，自行决定计算顺序、是否调用工具，以及何时提交答案。

| 题型 | 示例 |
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
