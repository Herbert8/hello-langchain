#!/usr/bin/env python3
"""
LangChain 简单链示例

学习目标：
- 理解 Chain 的核心概念：将多个组件串联起来
- 学会创建 LLMChain（PromptTemplate + LLM）
- 理解为什么需要 Chain：简化调用、可组合、可重用
"""

from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate


def main():
    print("=" * 60)
    print("方式1: 手动组合 PromptTemplate + LLM")
    print("=" * 60)

    # 创建模型
    llm = OllamaLLM(
        base_url="http://localhost:11434",
        model="gemma4:26b-a4b-it-q4_K_M",
        reasoning=False  # 禁用深度思考模式
    )

    # 创建提示词模板
    prompt = PromptTemplate.from_template(
        "作为一个{role}，请回答以下问题：{question}"
    )

    # 手动两步调用
    print("\n步骤1: 填充提示词模板")
    prompt_value = prompt.format(role="Python 专家", question="什么是装饰器？")
    print(f"填充后的提示词:\n{prompt_value}")

    print("\n步骤2: 调用模型（需要 Ollama 运行中）")
    print("注意: 如果 Ollama 未运行或没有 gemma4 模型，此步骤会失败")
    try:
        response = llm.invoke(prompt_value)
        print(f"模型回答:\n{response}")
    except Exception as e:
        print(f"调用失败: {e}")
        print("(这是正常的，请确保 Ollama 正在运行并已安装 gemma4 模型)")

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

    try:
        # invoke() 会自动完成：填充模板 → 调用模型
        response = chain.invoke({
            "role": "Python 专家",
            "question": "什么是生成器？"
        })
        print(f"输出:\n{response}")
    except Exception as e:
        print(f"调用失败: {e}")
        print("(这是正常的，请确保 Ollama 正在运行并已安装 gemma4 模型)")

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

    print(f"输入: role='数据科学家', question='什么是 pandas？'")
    try:
        response = complex_chain.invoke({
            "role": "数据科学家",
            "question": "什么是 pandas？"
        })
        print(f"处理后输出:\n{response}")
    except Exception as e:
        print(f"调用失败: {e}")
        print("(这是正常的，请确保 Ollama 正在运行并已安装 gemma4 模型)")

    print("\n" + "=" * 60)
    print("总结：Chain 的价值")
    print("=" * 60)
    print("1. 简化代码：将多个步骤封装为一个接口")
    print("2. 可组合：像搭积木一样组合不同组件")
    print("3. 可重用：定义一次，多次调用")
    print("4. 易于测试：每个组件可以独立测试")


if __name__ == "__main__":
    main()
