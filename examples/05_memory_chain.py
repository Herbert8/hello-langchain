#!/usr/bin/env python3
"""
LangChain 记忆组件示例

学习目标：
- 理解为什么需要 Memory
- 学会使用 ConversationBufferMemory
- 理解有状态 vs 无状态的 Chain
- 实现一个简单的多轮对话
"""

from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_classic.memory import ConversationBufferMemory


def main():
    llm = OllamaLLM(
        base_url="http://localhost:11434",
        model="gemma4:26b-a4b-it-q4_K_M",
        reasoning=False  # 禁用深度思考模式
    )

    print("=" * 60)
    print("示例 1: 无记忆的对话 - 每次都是独立的")
    print("=" * 60)

    # 创建一个简单的提示词模板
    from langchain_core.prompts import PromptTemplate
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
    print("注意: 需要 Ollama 运行中并有 gemma4 模型")
    for user_input in conversations:
        try:
            response = chain_without_memory.invoke({"input": user_input})
            print(f"\n用户: {user_input}")
            print(f"AI: {response}")
        except Exception as e:
            print(f"\n用户: {user_input}")
            print(f"AI (调用失败): {e}")
            break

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

        try:
            # 调用模型
            response = llm.invoke(prompt_with_memory.invoke(inputs))

            # 更新历史
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=response))

            # 打印对话
            print(f"\n用户: {user_input}")
            print(f"AI: {response}")
        except Exception as e:
            print(f"\n用户: {user_input}")
            print(f"AI (调用失败): {e}")
            break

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

        try:
            # 调用
            response = llm.invoke(prompt.invoke({
                "history": history,
                "input": user_input
            }))

            # 保存到记忆
            memory.chat_memory.add_user_message(user_input)
            memory.chat_memory.add_ai_message(response)

            return response
        except Exception as e:
            return f"调用失败: {e}"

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
