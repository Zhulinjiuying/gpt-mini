import torch
import torch.nn as nn
from torch.nn import functional as F

# 超参数
train_test_split = 0.9
batch_size = 32
block_size = 8
max_iters  = 3000
eval_interval = 300
learning_rate = 1e-2
n_embd = 32

device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200


torch.manual_seed(1337)

# 加载 Tiny Shakespeare 数据集
# (也可参考 Andrej Karpathy 的博客：http://karpathy.github.io/2015/05/21/rnn-effectiveness/)
with open(r'./data/tiny-shakespeare.txt', 'r') as f:
    text = f.read()

# 找出文本中所有不重复的字符
chars = sorted(list(set(text)))
vocab_size = len(chars)

# 创建字符到索引以及索引到字符的映射
stoi = { ch: i for i, ch in enumerate(chars) }
itos = { i: ch for i, ch in enumerate(chars) }
encode = lambda s: [stoi[ch] for ch in s]        # 输入字符串，返回索引/整数列表
decode = lambda l: ''.join([itos[i] for i in l]) # 输入索引/整数列表，返回字符串

# 训练集和验证集数据
data = torch.tensor(encode(text), dtype=torch.long).to(device)
n = int(train_test_split * len(data)) # 前 n 个字符用于训练
train_data = data[:n]
val_data = data[n:]

# 数据加载
def get_batch(split, batch_size):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,)) # 生成形状为 (batch_size,) 的张量，包含 0 到 len(data) - block_size 之间的随机序列起始索引
    x = torch.stack([data[i:i+block_size] for i in ix])       # 将这个批次的所有 (ix 包含 batch_size 个) 序列按行堆叠形成张量
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])   # 与 x 相同但向右偏移一个 token
    x, y = x.to(device), y.to(device)
    return x, y  # x 是 batch_size x block_size，y 是 batch_size x block_size


@torch.no_grad() # 禁用此函数的梯度计算
def evaluate_loss():
    out = {}
    model.eval() # 设置模型为评估模式
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters, device=device)
        for k in range(eval_iters):
            X, Y = get_batch(split, batch_size)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train() # 恢复模型为训练模式
    return out


class BigramLM(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)      # 词元嵌入表，每个独立的词元由大小为 vocab_size 的向量表示
        self.position_embedding_table = nn.Embedding(block_size, n_embd)    # 位置嵌入表，序列中每个位置由大小为 n_embd 的向量表示
        self.sa_heads = MultiHeadAttention(4, n_embd//4) # 4 个头的多头自注意力，每个头 8 维
        self.lm_head = nn.Linear(n_embd, vocab_size)                        # 线性层，将嵌入投影到词汇表大小

    def forward(self, idx, targets=None):
        B, T = idx.shape
        token_emb = self.token_embedding_table(idx)                            # 嵌入输入索引，形状变为 (batch_size, block_size, n_embd) (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # 嵌入位置索引，形状变为 (block_size, n_embd) (T, C)
        x = token_emb + pos_emb                                                # 逐元素相加词元嵌入和位置嵌入，形状变为 (batch_size, block_size, n_embd) (B, T, C)
        x = self.sa_heads(x)                                                  # 将每个自注意力头应用于输入 x，形状变为 (batch_size, block_size, n_embd) (B, T, C)
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)                       # 将 logits 转置为 (B, C, T) (B=batch_size, T=block_size, C=vocab_size)
            targets = targets.view(B*T)                        # 将 targets 转置为 (B, T)
            loss = F.cross_entropy(logits, targets)                # 计算整个批次所有 token 的交叉熵损失
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx)                              # 前向传播（这是 forward 函数），输入当前字符序列 idx，输出 (B, T, C)
            logits = logits[:, -1, :]                          # 关注 logits 的最后一个 token (B, T, C) -> (B, C)
            probs = F.softmax(logits, dim=-1)                  # 根据最后一个 token 计算下一个 token 的概率分布，输出 (B, C)
            idx_next = torch.multinomial(probs, num_samples=1) # 采样下一个 token (B, 1)，概率最高的 token 被采样的可能性最大
            idx = torch.cat((idx, idx_next), dim=1)            # 将新 token 添加到序列中 (B, T+1) 用于下一次迭代
        return idx  


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)   # (B, T, C)
        q = self.query(x) # (B, T, C)
        # 计算注意力分数（"亲和力"）
        wei = q @ k.transpose(-2, -1) * C**-0.5 # (B, T, C) @ (B, C, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        # 执行加权聚合值
        v = self.value(x) # (B, T, C)
        out = wei @ v # (B, T, T) @ (B, T, C) -> (B, T, C)
        return out
    
class MultiHeadAttention(nn.Module):
    """ 并行的多头自注意力 """
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return out

# 模型
model = BigramLM()
m = model.to(device)         # 将模型参数移动到设备

# 创建 PyTorch 优化器
opt = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# 训练
for iter in range(max_iters):
    xb, yb = get_batch('train', batch_size) # 获取批次
    logits, loss = m(xb, yb)                # 前向传播
    loss.backward()                         # 反向传播
    opt.step()                        # 更新参数
    opt.zero_grad(set_to_none=True)   # 重置梯度

    if iter % eval_interval == 0:
        losses = evaluate_loss()
        print(f'Iter {iter:4d} | Train Loss {losses["train"]:6.4f} | Val Loss {losses["val"]:6.4f}')

# 从模型生成文本
context = torch.zeros((1, 1), dtype=torch.long, device=device) # 从零上下文开始
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))