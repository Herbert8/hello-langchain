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
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


def main():
    llm = OllamaLLM(
        base_url="http://localhost:11434",
        model="gemma4:26b-a4b-it-q4_K_M",
        reasoning=False  # 禁用深度思考模式
    )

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
    print("注意: 需要 Ollama 运行中并有 gemma4 模型")
    try:
        result = chain.invoke({"topic": "Python 编程"})
        print(f"\n解析结果 (列表类型):")
        for i, item in enumerate(result, 1):
            print(f"  {i}. {item}")
    except Exception as e:
        print(f"调用失败: {e}")
        print("(这是正常的，请确保 Ollama 正在运行并已安装 gemma4 模型)")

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
    try:
        result = chain.invoke({"topic": "人工智能"})
        print(f"\n解析结果 (结构化对象):")
        print(f"  书名: {result.title}")
        print(f"  作者: {result.author}")
        print(f"  理由: {result.reason}")
    except Exception as e:
        print(f"调用失败: {e}")
        print("(这是正常的，请确保 Ollama 正在运行并已安装 gemma4 模型)")

    print("\n" + "=" * 60)
    print("示例 3: 处理解析错误")
    print("=" * 60)

    # 当模型输出不符合预期格式时，可以捕获异常
    prompt = PromptTemplate.from_template(
        "用一句话回答: {question} （不需要 JSON 格式）"
    )
    chain = prompt | llm

    print(f"\n输入: question = '什么是 Python?'")
    try:
        raw_output = chain.invoke({"question": "什么是 Python?"})
        print(f"原始输出: {raw_output}")
    except Exception as e:
        print(f"获取原始输出失败: {e}")
        raw_output = "Python 是一种编程语言。"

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
