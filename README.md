# Bigram Language Model

基于 Andrej Karpathy 的 **Neural Networks: Zero to Hero** 课程实现的双 gram 语言模型。

## 项目简介

本项目实现了一个简单的双 gram（Bigram）语言模型，使用 PyTorch 框架构建。该模型能够学习文本序列的模式，并生成新的文本内容。

## 课程来源

- **课程名称**: Neural Networks: Zero to Hero
- **讲师**: Andrej Karpathy
- **相关博客**: [The Effectiveness of RNNs](http://karpathy.github.io/2015/05/21/rnn-effectiveness/)

## 模型架构

模型包含以下核心组件：

- **词元嵌入层** (Token Embedding): 将输入词元映射到低维向量空间
- **位置嵌入层** (Position Embedding): 编码序列中词元的位置信息
- **多头自注意力机制** (Multi-Head Self-Attention): 并行处理多个注意力头，捕捉序列内的依赖关系
- **线性输出层** (Linear Output Layer): 将隐藏状态投影到词汇表大小

## 主要功能

- 使用 Tiny Shakespeare 数据集进行训练
- 支持 GPU/CPU 自动切换
- 可配置的超参数（批次大小、序列长度、学习率等）
- 训练过程损失监控
- 文本生成能力

## 安装依赖

```bash
pip install -r requirements.txt
```

**requirements.txt** 内容：
```
torch
```

## 使用方法

### 训练模型

```bash
python index.py
```

运行后将自动：
1. 加载并预处理 Tiny Shakespeare 数据集
2. 训练模型 3000 次迭代
3. 每 300 次迭代输出训练集和验证集的损失
4. 训练完成后生成 500 个字符的文本示例

### 超参数配置

在 [index.py](file://j:\workspace\gpt\index.py) 中可调整以下参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `train_test_split` | 0.9 | 训练集比例 |
| `batch_size` | 32 | 批次大小 |
| `block_size` | 8 | 序列长度 |
| `max_iters` | 3000 | 最大迭代次数 |
| `learning_rate` | 1e-2 | 学习率 |
| `n_embd` | 32 | 嵌入维度 |

## 项目结构

```
gpt/
├── index.py              # 主程序文件
├── requirements.txt      # 依赖列表
├── README.md            # 项目说明文档
└── data/
    └── tiny-shakespeare.txt  # 训练数据集
```

## 输出示例

训练过程中会输出类似以下的日志：

```
Iter    0 | Train Loss 2.5063 | Val Loss 2.4987
Iter  300 | Train Loss 1.8234 | Val Loss 1.8456
Iter  600 | Train Loss 1.5123 | Val Loss 1.5342
...
```

## 技术特点

- **PyTorch 实现**: 使用现代深度学习框架
- **自注意力机制**: 实现 Transformer 架构的核心组件
- **高效训练**: 支持批量处理和 GPU 加速
- **可扩展性**: 代码结构清晰，易于扩展和改进

## 参考资源

- [Neural Networks: Zero to Hero 课程](https://karpathy.ai/zero-to-hero.html)
- [PyTorch 官方文档](https://pytorch.org/docs/)
- [Attention Is All You Need 论文](https://arxiv.org/abs/1706.03762)

## 许可证

本项目仅供学习和研究使用。
