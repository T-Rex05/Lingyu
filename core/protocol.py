"""
core/protocol.py — 统一请求/响应数据结构

好处：Streamlit / HTTP API / 企业微信 Bot 都用同一套协议，
     只需要各自把参数映射成 ChatRequest，其余不变。
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class ChatRequest:
    session_id: str    # 会话 ID，区分不同用户
    message_id: str    # 消息 ID（前端生成，用于幂等去重）
    trace_id: str      # 追踪 ID（前端生成，贯穿整条日志链路）
    user_input: str    # 用户原始输入
    api_key: str       # DashScope API Key（可选，不填则走关键词 Demo）


@dataclass(frozen=True)
class ChatResponse:
    session_id: str
    message_id: str
    trace_id: str
    answer: str        # 最终回复文本