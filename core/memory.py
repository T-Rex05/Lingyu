"""
core/memory.py — 智能记忆管理（近期原内容 + 长期摘要）

生产策略：
- 近期对话：保持原内容，保留完整上下文
- 长期记忆：使用摘要形式，控制 Token 成本
- 线程安全：使用 RLock 避免并发写入冲突
"""

from __future__ import annotations

import threading
from typing import Dict, List

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

_lock = threading.RLock()
_store: Dict[str, ChatMessageHistory] = {}
_summary_store: Dict[str, str] = {}  # 存储长期摘要
_facts_store: Dict[str, Dict[str, str]] = {}  # 存储关键事实（订单号、地址、电话等）

RECENT_WINDOW = 6  # 近期保留的对话轮数
SUMMARY_THRESHOLD = 12  # 超过这个轮数时生成摘要


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """获取会话历史，如果不存在则创建新的。"""
    with _lock:
        if session_id not in _store:
            _store[session_id] = ChatMessageHistory()
            _summary_store[session_id] = ""  # 初始化摘要
        return _store[session_id]


def _extract_key_facts(text: str) -> Dict[str, str]:
    """从文本中提取关键事实（订单号、地址、电话等）。

    生产环境建议：
    1. 使用 LLM + 结构化输出提取更精准
    2. 使用正则表达式 + 规则引擎
    3. 结合业务知识库优化识别
    """
    import re
    facts = {}

    # 订单号模式（常见格式）
    order_patterns = [
        r'订单[号编号]?[:：]?\s*([A-Za-z0-9]{8,20})',
        r'order[:\s]*([A-Za-z0-9]{8,20})',
        r'([A-Za-z0-9]{12,20})',  # 12-20位字母数字组合
    ]
    for pattern in order_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            facts['order_id'] = match.group(1)
            break

    # 电话号码模式
    phone_patterns = [
        r'1[3-9]\d{9}',  # 中国手机号
        r'\d{3,4}[-\s]?\d{7,8}',  # 座机
        r'\+86[\s-]?1[3-9]\d{9}',  # 带国际区号
    ]
    for pattern in phone_patterns:
        match = re.search(pattern, text)
        if match:
            facts['phone'] = match.group(0)
            break

    # 地址模式（简单识别）
    address_keywords = ['地址', '收货地址', '配送地址', '送货地址']
    for keyword in address_keywords:
        if keyword in text:
            # 提取关键词后的内容作为地址（简化版）
            idx = text.find(keyword)
            if idx != -1:
                address_part = text[idx + len(keyword):].strip('：: ')
                if len(address_part) > 5:
                    facts['address'] = address_part[:100]  # 限制长度
                    break

    return facts


def _generate_summary(messages: List, llm=None) -> str:
    """使用 LLM 生成高质量对话摘要（生产级实现）。

    摘要策略：
    1. 提取关键信息（订单号、地址、问题类型）
    2. 保留用户偏好和重要决策
    3. 压缩对话内容，控制 Token 成本
    4. 保持可读性和结构化
    """
    if not messages:
        return ""

    # 如果没有提供 LLM，使用简化版（兼容性）
    if llm is None:
        return _generate_simple_summary(messages)

    # 准备对话文本
    conversation_parts = []
    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            conversation_parts.append(f"用户:{msg.content}")
        elif isinstance(msg, AIMessage):
            conversation_parts.append(f"AI:{msg.content}")

    conversation_text = "\n".join(conversation_parts)

    # 使用 LLM 生成摘要
    summary_prompt = ChatPromptTemplate.from_messages([
        ("system", """你是对话摘要专家。请将以下对话内容压缩成简洁的摘要，要求：

1. 提取关键信息：订单号、地址、电话、问题类型等
2. 保留重要决策和用户偏好
3. 控制长度在 200 字以内
4. 使用结构化格式，便于后续检索
5. 只输出摘要内容，不要解释

输出格式示例：
[摘要] 用户查询订单12345的物流状态，AI告知已发货，地址为北京市朝阳区，用户要求改地址为上海市浦东新区。"""),
        ("human", "以下是需要摘要的对话内容：\n\n{conversation}")
    ])

    try:
        chain = summary_prompt | llm
        result = chain.invoke({"conversation": conversation_text})
        summary = result.content.strip()

        # 清理输出，确保以 [摘要] 开头
        if not summary.startswith("[摘要]"):
            summary = f"[摘要] {summary}"

        return summary

    except Exception as e:
        # LLM 调用失败时，回退到简化版
        return _generate_simple_summary(messages)


def _generate_simple_summary(messages: List) -> str:
    """简化版摘要生成（回退方案）。"""
    summary_parts = []
    for i, msg in enumerate(messages[:8]):  # 只看前8轮
        if isinstance(msg, HumanMessage):
            content = msg.content[:50] + "..." if len(msg.content) > 50 else msg.content
            summary_parts.append(f"用户:{content}")
        elif isinstance(msg, AIMessage):
            content = msg.content[:50] + "..." if len(msg.content) > 50 else msg.content
            summary_parts.append(f"AI:{content}")

    return f"[摘要] {' | '.join(summary_parts)}"


def prepare_memory_for_llm(session_id: str) -> List:
    """为 LLM 准备记忆：关键事实 + 长期摘要 + 近期对话。

    返回格式：
    [关键事实] + [摘要消息] + [近期对话]
    """
    with _lock:
        history = get_session_history(session_id)
        messages = history.messages

        result = []

        # 1. 添加关键事实（如果存在）
        facts = _facts_store.get(session_id, {})
        if facts:
            facts_text = " | ".join([f"{k}:{v}" for k, v in facts.items()])
            result.append(AIMessage(content=f"[关键事实] {facts_text}"))

        if len(messages) <= RECENT_WINDOW * 2:
            # 对话较少，全部返回
            return result + messages

        # 对话较多，需要摘要 + 近期内容

        # 2. 添加长期摘要（如果存在）
        summary = _summary_store.get(session_id, "")
        if summary:
            result.append(AIMessage(content=f"[长期对话摘要] {summary}"))

        # 3. 添加近期原内容
        recent_messages = messages[-(RECENT_WINDOW * 2):]
        result.extend(recent_messages)

        return result


def trim_history(messages: list, window_size: int = RECENT_WINDOW) -> list:
    """兼容性函数：保持原有接口，内部调用新的记忆管理逻辑。

    注意：新架构建议使用 prepare_memory_for_llm() 替代此函数
    """
    return messages[-(window_size * 2):]


def add_user_message(session_id: str, message: str, llm=None) -> None:
    """添加用户消息，提取关键事实，并检查是否需要更新摘要。"""
    with _lock:
        history = get_session_history(session_id)
        history.add_user_message(message)

        # 提取并更新关键事实
        new_facts = _extract_key_facts(message)
        if new_facts:
            if session_id not in _facts_store:
                _facts_store[session_id] = {}
            _facts_store[session_id].update(new_facts)

        # 检查是否需要生成/更新摘要
        messages = history.messages
        if len(messages) > SUMMARY_THRESHOLD * 2:
            # 生成新的摘要（基于所有历史）
            # 传入 LLM 实例以生成高质量摘要
            summary = _generate_summary(messages, llm=llm)
            _summary_store[session_id] = summary

            # 可选：清理过期的原内容，只保留近期 + 摘要
            # 这里不清理，让 prepare_memory_for_llm 动态处理


def add_ai_message(session_id: str, message: str, llm=None) -> None:
    """添加 AI 消息，并检查是否需要更新摘要。"""
    with _lock:
        history = get_session_history(session_id)
        history.add_ai_message(message)

        # 检查是否需要生成/更新摘要
        messages = history.messages
        if len(messages) > SUMMARY_THRESHOLD * 2:
            # 生成新的摘要（基于所有历史）
            # 传入 LLM 实例以生成高质量摘要
            summary = _generate_summary(messages, llm=llm)
            _summary_store[session_id] = summary


def get_key_facts(session_id: str) -> Dict[str, str]:
    """获取会话的关键事实（供外部调用）。"""
    with _lock:
        return _facts_store.get(session_id, {}).copy()


def update_key_facts(session_id: str, facts: Dict[str, str]) -> None:
    """手动更新关键事实（供外部调用）。"""
    with _lock:
        if session_id not in _facts_store:
            _facts_store[session_id] = {}
        _facts_store[session_id].update(facts)


def clear_key_facts(session_id: str) -> None:
    """清除会话的关键事实。"""
    with _lock:
        if session_id in _facts_store:
            del _facts_store[session_id]