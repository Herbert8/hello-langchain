# LangChain 基础学习示例

这是一个 LangChain 1.0 基础学习项目，通过多个独立可运行的示例，帮助你理解 LangChain 的核心概念和工作原理。

## 什么是 LangChain？

LangChain 是一个用于开发由大语言模型（LLM）驱动的应用程序的框架。它提供了一套可组合的抽象和工具，帮助开发者更容易地构建复杂的应用。

### LangChain 的核心价值

1. **可组合性** - 将不同的组件（提示词、模型、解析器等）像搭积木一样组合
2. **简化复杂度** - 处理 LLM 应用的复杂逻辑（记忆、链式调用、数据连接等）
3. **标准化接口** - 统一的 API 设计，方便切换不同的底层实现
4. **丰富的集成** - 支持各种 LLM 提供商、向量数据库、工具等

## 核心概念

### 1. Models（模型）

LangChain 支持三种类型的模型：

- **LLM** - 纯文本输入输出的语言模型
- **Chat Models** - 专门为对话优化的模型，接受消息列表
- **Embeddings** - 将文本转换为向量表示

### 2. Prompts（提示词）

管理与模型交互的提示词：

- **PromptTemplate** - 带变量占位符的提示词模板
- **ChatPromptTemplate** - 聊天场景的提示词模板
- **Few-shot examples** - 在提示词中包含示例

### 3. Chains（链）

将多个组件串联起来：

- **LLMChain** - 最基础的链：提示词 → 模型
- **链式组合** - 将多个链连接起来
- **LCEL** (LangChain Expression Language) - 使用 `|` 操作符的简洁语法

### 4. Memory（记忆）

为对话添加历史记录：

- **ConversationBufferMemory** - 保存所有对话历史
- **有状态 vs 无状态** - 决定链是否能记住之前的交互

### 5. Output Parsers（输出解析器）

将模型的文本输出解析为结构化数据：

- **CommaSeparatedListOutputParser** - 解析逗号分隔的列表
- **PydanticOutputParser** - 解析为 Pydantic 对象
- **自动验证和重试** - 处理解析错误

## 前置准备

### 1. 安装 Ollama

Ollama 是一个本地运行大模型工具。访问 [ollama.com](https://ollama.com) 下载安装。

### 2. 拉取 gemma4 模型

```bash
ollama pull gemma4:26b-a4b-it-q4_K_M
```

### 3. 验证 Ollama 运行

```bash
ollama run gemma4:26b-a4b-it-q4_K_M "你好"
```

## 安装依赖

本项目使用 `uv` 作为包管理器：

```bash
# 安装依赖
uv sync

# 或者使用 pip
pip install langchain langchain-community langchain-ollama
```

## 运行示例

按数字顺序运行示例，每个都是独立可执行的：

```bash
# 最基础的模型调用
uv run examples/01_hello_langchain.py

# 提示词模板
uv run examples/02_prompt_template.py

# 简单链
uv run examples/03_simple_chain.py

# 输出解析器
uv run examples/04_output_parser.py

# 记忆组件
uv run examples/05_memory_chain.py
```

## 每个示例讲解

### 01_hello_langchain.py

**学习目标**：理解最基本的 LLM 调用

**核心代码**：
```python
from langchain_ollama import OllamaLLM

llm = OllamaLLM(base_url="http://localhost:11434", model="gemma4:26b-a4b-it-q4_K_M")
response = llm.invoke("什么是 LangChain？")
```

**关键点**：
- `OllamaLLM` 连接到本地 Ollama 服务
- `invoke()` 是标准的调用方法
- 返回的是纯文本字符串

**预期输出**：看到模型对问题的回答

---

### 02_prompt_template.py

**学习目标**：使用提示词模板实现参数化

**核心代码**：
```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template(
    "请用{tone}的语气，给我介绍{topic}。"
)
filled = prompt.format(tone="轻松幽默", topic="Python")
```

**关键点**：
- `{变量名}` 定义占位符
- `format()` 或 `invoke()` 填充变量
- 模板可以复用

**预期输出**：看到各种填充后的提示词

---

### 03_simple_chain.py

**学习目标**：理解 Chain 的核心概念——链接

**核心代码**：
```python
chain = prompt | llm  # LCEL 语法
response = chain.invoke({"role": "Python 专家", "question": "什么是生成器？"})
```

**关键点**：
- `|` 操作符串联组件
- 数据流向：prompt → llm
- 一次调用完成多步操作

**预期输出**：看到链式调用的效果

---

### 04_output_parser.py

**学习目标**：结构化输出

**核心代码**：
```python
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

class Recommendation(BaseModel):
    title: str = Field(description="标题")
    reason: str = Field(description="理由")

parser = PydanticOutputParser(pydantic_object=Recommendation)
chain = prompt | llm | parser
```

**关键点**：
- Pydantic 定义输出结构
- Parser 自动解析文本为对象
- 类型安全，自动验证

**预期输出**：看到解析后的结构化数据

---

### 05_memory_chain.py

**学习目标**：添加对话记忆

**核心代码**：
```python
from langchain_classic.memory import ConversationBufferMemory

memory = ConversationBufferMemory(return_messages=True)
# 保存用户消息
memory.chat_memory.add_user_message("你好")
# 保存 AI 回复
memory.chat_memory.add_ai_message("你好！")
```

**关键点**：
- Memory 保存对话历史
- 有记忆的链能记住上下文
- 注意 token 消耗

**预期输出**：看到有记忆和无记忆对话的区别

## 下一步学习

掌握了基础后，你可以探索：

1. **LCEL 深入** - 更复杂的链式组合、并行调用、条件分支
2. **RAG (检索增强生成)** - 结合向量数据库构建知识问答
3. **Agents (智能体)** - 让 LLM 能使用工具自主完成任务
4. **LangGraph** - 构建复杂的有状态应用

## 有用资源

- [LangChain 官方文档](https://docs.langchain.com/)
- [LangChain 中文文档](https://python.langchain.ac.cn/)
- [Ollama 官网](https://ollama.com)
- [Ollama 模型库](https://ollama.com/library)

## 许可

本项目仅用于学习目的。
