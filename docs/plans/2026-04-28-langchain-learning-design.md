# LangChain 基础学习示例 - 设计文档

## 项目目标

创建一个 LangChain 1.0 基础学习项目，通过多个独立可运行的示例，帮助理解 LangChain 的核心概念和工作原理。

## 学习目标

- 理解 LangChain 的作用和价值
- 掌握核心组件：Models、Prompts、Chains、Output Parsers、Memory
- 学会编写基本的 LangChain 应用
- 使用本地 Ollama + gemma4 模型进行实践

---

## 项目结构

```
test-lc/
├── examples/
│   ├── 01_hello_langchain.py    # 最简单的模型调用
│   ├── 02_prompt_template.py    # 使用提示词模板
│   ├── 03_simple_chain.py       # 将提示词和模型链接
│   ├── 04_output_parser.py      # 解析结构化输出
│   └── 05_memory_chain.py       # 带记忆的对话（可选进阶）
├── docs/
│   └── plans/
│       └── 2026-04-28-langchain-learning-design.md
├── README.md                      # 完整学习指南
└── pyproject.toml                 # 依赖配置
```

---

## 每个示例的内容

### 01_hello_langchain.py
**学习目标**：理解最基本的 LLM 调用

- 直接使用 Ollama 的 gemma4 模型
- 发送一个简单问题，获取回答
- 打印原始响应，理解返回格式

---

### 02_prompt_template.py
**学习目标**：使用提示词模板实现参数化

- 创建 PromptTemplate，定义变量占位符
- 注入不同变量值生成完整提示词
- 展示模板复用的好处

---

### 03_simple_chain.py
**学习目标**：理解 Chain 的核心概念——链接

- 将 PromptTemplate + LLM 组合成 LLMChain
- 一次调用完成"填模板 → 调模型"的流程
- 理解为什么需要 Chain（简化代码、可组合）

---

### 04_output_parser.py
**学习目标**：结构化输出

- 要求模型返回 JSON/列表等格式
- 使用 OutputParser 自动解析
- 处理解析错误和重试

---

### 05_memory_chain.py（可选进阶）
**学习目标**：添加对话记忆

- ConversationBufferMemory 保存历史
- 理解有状态 vs 无状态的 Chain

---

## 依赖配置

```toml
[project]
name = "test-lc"
version = "0.1.0"
description = "LangChain 基础学习示例"
readme = "README.md"
requires-python = ">=3.12"

dependencies = [
    "langchain>=1.0.0",
    "langchain-community>=0.4.0",
]
```

**选择说明：**
- `langchain>=1.0.0` - 核心包，2025年10月发布的第一个稳定版本
- `langchain-community>=0.4.0` - 社区集成，包含 Ollama 支持

---

## README 结构

```markdown
# LangChain 基础学习示例

## 什么是 LangChain？
[简短介绍 LangChain 的价值：简化 LLM 应用开发、提供可组合的抽象、处理复杂性等]

## 核心概念
### 1. Models（模型）
- LLM：大语言模型
- Chat Models：聊天模型
- Embeddings：嵌入模型

### 2. Prompts（提示词）
- PromptTemplate：提示词模板
- ChatPromptTemplate：聊天提示词模板
- Few-shot examples：少样本示例

### 3. Chains（链）
- LLMChain：最基础的链
- 链式组合：将多个组件串联

### 4. Memory（记忆）
- ConversationBufferMemory：对话缓冲
- 有状态 vs 无状态

### 5. Output Parsers（输出解析器）
- 结构化输出
- 自动解析和验证

## 前置准备
- 安装 Ollama
- 拉取 gemma4 模型：`ollama pull gemma4`

## 安装依赖
```bash
uv add langchain langchain-community
```

## 运行示例
按顺序运行：
```bash
uv run examples/01_hello_langchain.py
uv run examples/02_prompt_template.py
uv run examples/03_simple_chain.py
uv run examples/04_output_parser.py
uv run examples/05_memory_chain.py
```

## 每个示例讲解
[对每个文件：学习目标、核心代码解析、预期输出]

## 下一步学习
- [LangChain 官方文档](https://docs.langchain.com/)
- LangChain 表达式语言 (LCEL)
- RAG（检索增强生成）
- Agents（智能体）
```

---

## 代码风格

- 每个示例文件独立可运行
- 超详细的中文注释，解释"为什么这样做"
- 清晰的打印输出，展示中间步骤
- 代码简洁，每个文件约 30-50 行

---

## 验收标准

- [ ] 每个示例可以独立运行成功
- [ ] 输出清晰，便于理解
- [ ] 注释详细，易于学习
- [ ] README 完整，包含所有必要信息
