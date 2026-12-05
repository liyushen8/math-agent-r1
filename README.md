# Math Agent R1

一个受 [Agent-R1](https://github.com/AgentR1/Agent-R1) 启发的单机数学智能体后训练项目。Qwen2.5-Instruct 每轮输出一个 JSON 动作，调用计算器完成加法、乘法，再提交整数答案。训练时对同题采样多条完整轨迹，用组内标准化奖励做单次策略梯度更新。

## 快速验证

在 VS Code 里打开仓库目录，在终端中运行以下命令。自测只使用 Python 标准库，覆盖工具调用、错误恢复、轮数限制、奖励与题集切分。

```bash
python -m math_agent test
```

## 训练和评估

推荐使用 Python 3.12。训练和评估需要 PyTorch、Transformers 和本地 Qwen2.5-Instruct 模型目录，例如 Hugging Face 缓存中包含 `config.json` 的 snapshot。已经有这两个依赖的虚拟环境可以直接使用。

```bash
python -m pip install -e '.[train]'
BASE_MODEL=/absolute/path/to/Qwen2.5-0.5B-Instruct
python -m math_agent train --model "$BASE_MODEL" --steps 10 --group-size 4
python -m math_agent eval --baseline "$BASE_MODEL" --model checkpoints/math-agent --eval-size 32
```

设备默认自动选择，也可以指定 `--device cpu` 或 `--device cuda`。训练只更新最后一层注意力的 `q_proj`，工具反馈和题目只作为上下文，损失只计入模型生成的 token。组内奖励全相同时会跳过更新；至少更新一次才保存检查点。重复训练时用 `--output` 指定一个新目录。

评估用确定性解码。固定的题库切分会把交换加数后的同一道题留在同一侧，不同种子也不会造成训练题与评估题重叠。`--baseline` 会在同一组保留题上分别运行基础模型和训练后模型，并给出准确率差值。

## 模块

| 文件 | 职责 |
| --- | --- |
| `environment.py` | 计算器、动作校验和回合状态 |
| `prompting.py`、`policy.py` | JSON 协议、提示词和本地模型采样 |
| `rollout.py` | 执行多轮交互并记录每步轨迹 |
| `rewards.py` | 过程奖励、终局奖励和组内优势 |
| `trainer.py` | 采样、策略梯度更新和检查点保存 |
| `data.py`、`evaluation.py` | 题集切分和准确率评估 |
| `cli.py` | 自测、训练、基线对比的统一入口 |

GitHub Actions 会在推送和拉取请求时运行标准库自测；本地模型权重由运行者提供。
