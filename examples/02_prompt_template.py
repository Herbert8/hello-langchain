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
    prompt_value_2 = prompt.invoke({"tone": "专业严肃", "topic": "机器学习"})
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
