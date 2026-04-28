# LangChain 基础学习示例实现计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 创建一个 LangChain 1.0 基础学习项目，通过 5 个递进的独立示例，帮助理解 LangChain 的核心概念。

**架构:** 每个示例文件独立可运行，按数字顺序从简单到复杂递进。代码包含超详细中文注释，运行时有清晰输出。依赖 LangChain 1.0 和 langchain-community（用于 Ollama 集成）。

**Tech Stack:** Python 3.12, LangChain 1.0, langchain-community 0.4+, Ollama (本地运行 gemma4)

---

## Task 1: 更新项目依赖配置

**Files:**
- Modify: `pyproject.toml`

**Step 1: 更新 pyproject.toml 添加依赖**

将 `dependencies = []` 替换为：

```toml
dependencies = [
    "langchain>=1.0.0",
    "langchain-community>=0.4.0",
]
```

**Step 2: 安装依赖**

Run: `uv sync`

**Step 3: 验证安装**

Run: `uv pip list | grep langchain`
Expected: 看到 langchain 和 langchain-community 已安装

**Step 4: 提交**

```bash
git add pyproject.toml uv.lock
git commit -m "deps: 添加 LangChain 1.0 和 langchain-community 依赖"
```

---

## Task 2: 创建示例目录结构

**Files:**
- Create: `examples/` 目录

**Step 1: 创建 examples 目录**

Run: `mkdir -p examples`

**Step 2: 创建占位文件**

Run: `touch examples/.gitkeep`

**Step 3: 提交**

```bash
git add examples/.gitkeep
git commit -m "chore: 创建 examples 目录"
```

---

## Task 3: 实现 01_hello_langchain.py

**Files:**
- Create: `examples/01_hello_langchain.py`

**Step 1: 编写最基础的模型调用示例**

```python
#!/usr/bin/env python3
"""
LangChain 最基础的示例：直接调用 Ollama 的 gemma4 模型

学习目标：
- 理解如何创建一个 LLM 实例
- 理解如何使用 invoke() 方法调用模型
- 看到模型返回的原始响应格式
"""

from langchain_community.llms import OllamaLLM


def main():
    # 创建一个 LLM 实例，连接到本地的 Ollama 服务
    # base_url: Ollama 的默认地址是 http://localhost:11434
    # model: 使用 gemma4 模型（需要先用 ollama pull gemma4 下载）
    llm = OllamaLLM(
        base_url="http://localhost:11434",  # 本地 Ollama 服务地址
        model="gemma4"                       # 指定使用的模型
    )

    # 打印正在使用的模型信息
    print(f"正在使用模型: {llm.model}")
    print(f"Ollama 服务地址: {llm.base_url}")
    print("-" * 50)

    # 调用模型，传入问题
    # invoke() 是 LangChain 的标准调用方法，会返回一个字符串响应
    question = "什么是 LangChain？请用一句话回答。"
    print(f"问题: {question}")
    print("-" * 50)

    # 发送问题到模型并获取回答
    response = llm.invoke(question)

    # 打印模型的回答
    print(f"回答: {response}")


if __name__ == "__main__":
    main()
```

**Step 2: 运行验证**

Run: `uv run examples/01_hello_langchain.py`
Expected: 看到模型对 "什么是 LangChain？" 的回答

**Step 3: 提交**

```bash
git add examples/01_hello_langchain.py
git commit -m "feat: 添加 01_hello_langchain.py - 最基础的模型调用示例"
```

---

## Task 4: 实现 02_prompt_template.py

**Files:**
- Create: `examples/02_prompt_template.py`

**Step 1: 编写提示词模板示例**

```python
#!/usr/bin/env python3
"""
LangChain 提示词模板示例

学习目标：
- 理解 PromptTemplate 的作用
- 学会定义变量占位符
- 学会注入变量值生成完整提示词
- 理解模板复用的好处
"""

from langchain_core.prompts import PromptTemplate


def main():
    print("=" * 60)
    print("示例 1: 基础提示词模板")
    print("=" * 60)

    # 创建一个提示词模板
    # template: 提示词模板字符串，使用 {变量名} 作为占位符
    # input_variables: 声明模板中有哪些变量
    prompt = PromptTemplate(
        template="请用{tone}的语气，给我介绍{topic}。",
        input_variables=["tone", "topic"]
    )

    # 打印模板信息
    print(f"模板: {prompt.template}")
    print(f"变量: {prompt.input_variables}")
    print("-" * 60)

    # 方式1: 使用 format() 方法手动填充变量
    prompt_value = prompt.format(tone="轻松幽默", topic="Python 编程")
    print(f"方式1 - 填充后的提示词:\n{prompt_value}")
    print("-" * 60)

    # 方式2: 使用 invoke() 方法（更常用，返回 PromptValue 对象）
    prompt_value_2 = prompt.invoke({"tone": "专业严肃", "topic=": "机器学习"})
    print(f"方式2 - 填充后的提示词:\n{prompt_value_2.to_string()}")
    print()

    print("=" * 60)
    print("示例 2: 模板复用 - 同一个模板，不同输入")
    print("=" * 60)

    # 模板复用的好处：定义一次，多次使用
    review_template = PromptTemplate(
        template="请作为{role}，对{movie}这部电影进行简短评价。",
        input_variables=["role", "movie"]
    )

    # 生成不同的提示词
    inputs = [
        {"role": "普通观众", "movie": "《星际穿越》"},
        {"role": "专业影评人", "movie": "《星际穿越》"},
        {"role": "科幻迷", "movie": "《星际穿越》"},
    ]

    for inp in inputs:
        filled = review_template.format(**inp)
        print(f"\n{filled}")

    print("\n" + "=" * 60)
    print("示例 3: 使用 from_template() 简化创建")
    print("=" * 60)

    # 更简洁的创建方式 - LangChain 会自动推断变量名
    simple_prompt = PromptTemplate.from_template(
        "用{language}写一个函数，实现{functionality}。"
    )

    print(f"自动推断的变量: {simple_prompt.input_variables}")
    print(f"填充示例:\n{simple_prompt.format(language='Python', functionality='计算斐波那契数列')}")


if __name__ == "__main__":
    main()
```

**Step 2: 运行验证**

Run: `uv run examples/02_prompt_template.py`
Expected: 看到各种提示词模板的填充结果

**Step 3: 提交**

```bash
git add examples/02_prompt_template.py
git commit -m "feat: 添加 02_prompt_template.py - 提示词模板示例"
```

---

## Task 5: 实现 03_simple_chain.py

**Files:**
- Create: `examples/03_simple_chain.py`

**Step 1: 编写简单链示例**

```python
#!/usr/bin/env python3
"""
LangChain 简单链示例

学习目标：
- 理解 Chain 的核心概念：将多个组件串联起来
- 学会创建 LLMChain（PromptTemplate + LLM）
- 理解为什么需要 Chain：简化调用、可组合、可重用
"""

from langchain_community.llms import OllamaLLM
from langchain_core.prompts import PromptTemplate


def main():
    print("=" * 60)
    print("方式1: 手动组合 PromptTemplate + LLM")
    print("=" * 60)

    # 创建模型
    llm = OllamaLLM(base_url="http://localhost:11434", model="gemma4")

    # 创建提示词模板
    prompt = PromptTemplate.from_template(
        "作为一个{role}，请回答以下问题：{question}"
    )

    # 手动两步调用
    print("\n步骤1: 填充提示词模板")
    prompt_value = prompt.format(role="Python 专家", question="什么是装饰器？")
    print(f"填充后的提示词:\n{prompt_value}")

    print("\n步骤2: 调用模型")
    response = llm.invoke(prompt_value)
    print(f"模型回答:\n{response}")

    print("\n" + "=" * 60)
    print("方式2: 使用 LLMChain - 一步完成")
    print("=" * 60)

    # 在 LangChain 1.0 中，推荐使用 LCEL (LangChain Expression Language)
    # 使用管道操作符 | 来连接组件

    # 创建链：prompt | llm
    # 这表示：先执行 prompt 填充，然后将结果传给 llm
    chain = prompt | llm

    print("\n一次调用完成两个步骤：")
    print(f"输入: role='Python 专家', question='什么是生成器？'")

    # invoke() 会自动完成：填充模板 → 调用模型
    response = chain.invoke({
        "role": "Python 专家",
        "question": "什么是生成器？"
    })

    print(f"输出:\n{response}")

    print("\n" + "=" * 60)
    print("方式3: 链的可组合性 - 添加输出处理")
    print("=" * 60)

    # 定义一个简单的输出处理函数
    def extract_answer(text: str) -> str:
        """提取回答中的核心内容"""
        # 简单处理：移除多余空白，取前200字
        return "【核心回答】\n" + text.strip()[:200] + "..."

    # 创建更复杂的链：prompt | llm | output_parser
    complex_chain = prompt | llm | extract_answer

    response = complex_chain.invoke({
        "role": "数据科学家",
        "question": "什么是 pandas？"
    })

    print(f"处理后输出:\n{response}")

    print("\n" + "=" * 60)
    print("总结：Chain 的价值")
    print("=" * 60)
    print("1. 简化代码：将多个步骤封装为一个接口")
    print("2. 可组合：像搭积木一样组合不同组件")
    print("3. 可重用：定义一次，多次调用")
    print("4. 易于测试：每个组件可以独立测试")


if __name__ == "__main__":
    main()
```

**Step 2: 运行验证**

Run: `uv run examples/03_simple_chain.py`
Expected: 看到链式调用的效果

**Step 3: 提交**

```bash
git add examples/03_simple_chain.py
git commit -m "feat: 添加 03_simple_chain.py - 简单链示例"
```

---

## Task 6: 实现 04_output_parser.py

**Files:**
- Create: `examples/04_output_parser.py`

**Step 1: 编写输出解析器示例**

```python
#!/usr/bin/env python3
"""
LangChain 输出解析器示例

学习目标：
- 理解为什么需要输出解析器
- 学会使用 CommaSeparatedListOutputParser 解析列表
- 学会使用 PydanticOutputParser 解析结构化数据
- 理解解析错误和重试机制
"""

from typing import List
from langchain_community.llms import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


def main():
    llm = OllamaLLM(base_url="http://localhost:11434", model="gemma4")

    print("=" * 60)
    print("示例 1: CommaSeparatedListOutputParser - 解析逗号分隔列表")
    print("=" * 60)

    # 创建解析器
    list_parser = CommaSeparatedListOutputParser()

    # 获取格式说明
    format_instructions = list_parser.get_format_instructions()
    print(f"\n格式说明:\n{format_instructions}")

    # 创建包含格式说明的提示词
    prompt = PromptTemplate(
        template="列出3个{topic}相关的关键词。\n{format_instructions}\n关键词: ",
        input_variables=["topic"],
        partial_variables={"format_instructions": format_instructions}
    )

    # 创建链
    chain = prompt | llm | list_parser

    # 调用
    print(f"\n输入: topic = 'Python 编程'")
    result = chain.invoke({"topic": "Python 编程"})
    print(f"\n解析结果 (列表类型):")
    for i, item in enumerate(result, 1):
        print(f"  {i}. {item}")

    print("\n" + "=" * 60)
    print("示例 2: PydanticOutputParser - 解析结构化数据")
    print("=" * 60)

    # 定义输出数据结构
    class BookRecommendation(BaseModel):
        """书籍推荐"""
        title: str = Field(description="书籍标题")
        author: str = Field(description="作者")
        reason: str = Field(description="推荐理由，不超过50字")

    # 创建解析器
    pydantic_parser = PydanticOutputParser(pydantic_object=BookRecommendation)

    print(f"\n期望的数据结构:")
    print(f"  - title: {BookRecommendation.model_fields['title'].description}")
    print(f"  - author: {BookRecommendation.model_fields['author'].description}")
    print(f"  - reason: {BookRecommendation.model_fields['reason'].description}")

    format_instructions = pydantic_parser.get_format_instructions()
    print(f"\n格式说明:\n{format_instructions}")

    # 创建提示词
    prompt = PromptTemplate(
        template="推荐一本关于{topic}的书。\n{format_instructions}\n推荐: ",
        input_variables=["topic"],
        partial_variables={"format_instructions": format_instructions}
    )

    # 创建链
    chain = prompt | llm | pydantic_parser

    # 调用
    print(f"\n输入: topic = '人工智能'")
    result = chain.invoke({"topic": "人工智能"})

    print(f"\n解析结果 (结构化对象):")
    print(f"  书名: {result.title}")
    print(f"  作者: {result.author}")
    print(f"  理由: {result.reason}")

    print("\n" + "=" * 60)
    print("示例 3: 处理解析错误")
    print("=" * 60)

    # 当模型输出不符合预期格式时，可以捕获异常
    prompt = PromptTemplate.from_template(
        "用一句话回答: {question} （不需要 JSON 格式）"
    )
    chain = prompt | llm

    raw_output = chain.invoke({"question": "什么是 Python?"})
    print(f"\n原始输出: {raw_output}")
    print(f"\n尝试用 Pydantic 解析器解析 (会失败):")

    try:
        # 这会失败，因为输出不是有效的 JSON
        parsed = pydantic_parser.parse(raw_output)
        print(f"解析成功: {parsed}")
    except Exception as e:
        print(f"解析失败 (符合预期): {type(e).__name__}")
        print(f"提示: 生产环境可以添加重试机制或提示模型重新生成")

    print("\n" + "=" * 60)
    print("总结：输出解析器的价值")
    print("=" * 60)
    print("1. 结构化输出: 将非结构化的文本转为结构化数据")
    print("2. 类型安全: 使用 Pydantic 确保数据类型正确")
    print("3. 自动验证: 不符合格式时会报错，便于发现问题")
    print("4. 易于集成: 解析后的数据可以直接用于后续处理")


if __name__ == "__main__":
    main()
```

**Step 2: 运行验证**

Run: `uv run examples/04_output_parser.py`
Expected: 看到列表和结构化数据的解析效果

**Step 3: 提交**

```bash
git add examples/04_output_parser.py
git commit -m "feat: 添加 04_output_parser.py - 输出解析器示例"
```

---

## Task 7: 实现 05_memory_chain.py

**Files:**
- Create: `examples/05_memory_chain.py`

**Step 1: 编写带记忆的链示例**

```python
#!/usr/bin/env python3
"""
LangChain 记忆组件示例

学习目标：
- 理解为什么需要 Memory
- 学会使用 ConversationBufferMemory
- 理解有状态 vs 无状态的 Chain
- 实现一个简单的多轮对话
"""

from langchain_community.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.memory import ConversationBufferMemory


def main():
    llm = OllamaLLM(base_url="http://localhost:11434", model="gemma4")

    print("=" * 60)
    print"示例 1: 无记忆的对话 - 每次都是独立的")
    print("=" * 60)

    # 创建一个简单的提示词模板
    prompt = PromptTemplate.from_template("用户说: {input}\n请回复:")

    # 创建链（无记忆）
    chain_without_memory = prompt | llm

    # 模拟多轮对话
    conversations = [
        "我叫张三",
        "我叫什么名字？",
        "我喜欢什么颜色？"
    ]

    print("\n无记忆的对话:")
    for user_input in conversations:
        response = chain_without_memory.invoke({"input": user_input})
        print(f"\n用户: {user_input}")
        print(f"AI: {response}")

    print("\n" + "=" * 60)
    print("示例 2: 有记忆的对话 - 能记住历史")
    print("=" * 60)

    # 创建记忆组件
    memory = ConversationBufferMemory(
        return_messages=True,  # 返回完整消息对象（更现代的方式）
        memory_key="chat_history"  # 历史记录在 prompt 中的变量名
    )

    # 创建带记忆的提示词模板
    # MessagesPlaceholder 会自动插入历史消息
    prompt_with_memory = ChatPromptTemplate.from_messages([
        ("system", "你是一个友好的助手，能记住之前的对话内容。"),
        MessagesPlaceholder(variable_name="chat_history"),  # 历史消息插入点
        ("human", "{input}")  # 当前用户输入
    ])

    print("\n创建带记忆的链...")

    # 模拟多轮对话（手动管理记忆）
    chat_history = []

    conversations = [
        "我叫张三",
        "我叫什么名字？",
        "我喜欢蓝色",
        "我刚才说我喜欢什么颜色？"
    ]

    print("\n有记忆的对话:")
    for user_input in conversations:
        # 创建输入字典
        inputs = {
            "input": user_input,
            "chat_history": chat_history
        }

        # 调用模型
        response = llm.invoke(prompt_with_memory.invoke(inputs))

        # 更新历史
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=response))

        # 打印对话
        print(f"\n用户: {user_input}")
        print(f"AI: {response}")

    print("\n" + "=" * 60)
    print("示例 3: 使用 ConversationBufferMemory 简化管理")
    print("=" * 60)

    # 重置记忆
    memory = ConversationBufferMemory(return_messages=True)

    # 创建一个包装函数来处理带记忆的对话
    def chat_with_memory(user_input: str, memory: ConversationBufferMemory) -> str:
        """带记忆的对话函数"""

        # 获取历史
        history = memory.chat_memory.messages

        # 构建提示词
        prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个友好的助手。"),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}")
        ])

        # 调用
        response = llm.invoke(prompt.invoke({
            "history": history,
            "input": user_input
        }))

        # 保存到记忆
        memory.chat_memory.add_user_message(user_input)
        memory.chat_memory.add_ai_message(response)

        return response

    # 多轮对话
    print("\n使用 ConversationBufferMemory 管理的对话:")
    for user_input in ["我是李四", "记住了吗，我叫什么？", "我刚才说了什么？"]:
        response = chat_with_memory(user_input, memory)
        print(f"\n用户: {user_input}")
        print(f"AI: {response}")

    # 打印记忆内容
    print("\n" + "-" * 60)
    print("记忆中的所有消息:")
    for msg in memory.chat_memory.messages:
        msg_type = "用户" if isinstance(msg, HumanMessage) else "AI"
        print(f"  [{msg_type}] {msg.content}")

    print("\n" + "=" * 60)
    print("总结：Memory 的价值")
    print("=" * 60)
    print("1. 上下文保持: AI 能记住之前的对话")
    print("2. 多轮对话: 实现真正的对话体验")
    print("3. 灵活管理: 不同 Memory 类型适应不同场景")
    print("4. 注意事项: 历史越长，消耗 token 越多")


if __name__ == "__main__":
    main()
```

**Step 2: 运行验证**

Run: `uv run examples/05_memory_chain.py`
Expected: 看到有记忆和无记忆对话的区别

**Step 3: 提交**

```bash
git add examples/05_memory_chain.py
git commit -m "feat: 添加 05_memory_chain.py - 记忆组件示例"
```

---

## Task 8: 编写完整的 README.md

**Files:**
- Modify: `README.md`

**Step 1: 编写完整的 README**

```markdown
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
ollama pull gemma4
```

### 3. 验证 Ollama 运行

```bash
ollama run gemma4 "你好"
```

## 安装依赖

本项目使用 `uv` 作为包管理器：

```bash
# 安装依赖
uv sync

# 或者使用 pip
pip install langchain langchain-community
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
from langchain_community.llms import OllamaLLM

llm = OllamaLLM(base_url="http://localhost:11434", model="gemma4")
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
response = chain.invoke({"tone": "专业", "topic": "AI"})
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
from langchain.memory import ConversationBufferMemory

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
```

**Step 2: 提交**

```bash
git add README.md
git commit -m "docs: 添加完整的 README.md 学习指南"
```

---

## Task 9: 最终验证

**Step 1: 按顺序运行所有示例**

```bash
uv run examples/01_hello_langchain.py
uv run examples/02_prompt_template.py
uv run examples/03_simple_chain.py
uv run examples/04_output_parser.py
uv run examples/05_memory_chain.py
```

**Step 2: 检查代码质量**

```bash
# 检查语法
python -m py_compile examples/*.py

# 或者使用 ruff 检查（如果安装了）
ruff check examples/
```

**Step 3: 最终提交**

```bash
# 如果有修改
git add -A
git commit -m "chore: 完成所有示例，最终验证"
```

---

## 验收标准

完成所有任务后，应该有：

- [ ] 5 个独立的 Python 示例文件
- [ ] 每个示例都可以独立运行成功
- [ ] 输出清晰，便于理解
- [ ] 注释详细，解释了"为什么"
- [ ] README.md 完整，包含所有必要信息
- [ ] 代码符合 Python 规范

---

## 附录：常见问题

### Q: Ollama 连接失败？
A: 确保 Ollama 正在运行：`ollama serve`

### Q: 模型响应慢？
A: 这是正常的，本地模型推理速度取决于硬件

### Q: 输出解析失败？
A: 模型输出可能不稳定，可以尝试调整提示词或增加示例
