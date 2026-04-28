#!/usr/bin/env python3
"""
LangChain 最基础的示例：直接调用 Ollama 的 gemma4 模型

学习目标：
- 理解如何创建一个 LLM 实例
- 理解如何使用 invoke() 方法调用模型
- 看到模型返回的原始响应格式
"""

from langchain_ollama import OllamaLLM


def main():
    # 创建一个 LLM 实例，连接到本地的 Ollama 服务
    # base_url: Ollama 的默认地址是 http://localhost:11434
    # model: 使用 gemma4 模型（需要先用 ollama pull gemma4 下载）
    # 创建一个 LLM 实例，连接到本地的 Ollama 服务
    # base_url: Ollama 的默认地址是 http://localhost:11434
    # model: 使用 gemma4 模型（需要先用 ollama pull gemma4 下载）
    llm = OllamaLLM(
        base_url="http://localhost:11434",  # 本地 Ollama 服务地址
        model="gemma4:26b-a4b-it-q4_K_M"                       # 指定使用的模型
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
