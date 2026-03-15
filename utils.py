"""
utils.py — Facade 层

为什么保留这个文件：
- UI 层习惯 from utils import ...，改入口成本高
- utils.py 本身只做"接收参数 → 组装 Request → 调用 ChatService → 返回字符串"
- 真正的业务逻辑都在 core/ 目录下，utils.py 不堆任何实现细节
"""

from __future__ import annotations
from chat_service import ChatService  # 核心服务，移到根目录避免循环导入
from core.protocol import ChatRequest

# 单例，避免重复初始化（整个进程共享一个 ChatService 实例）
_service = ChatService()


def get_chat_response(*, user_input: str, api_key: str, session_id: str, message_id: str, trace_id: str) -> str:
    """唯一对外函数：UI / API 层统一调用这里。

    注意：message_id 和 trace_id 都必须由前端生成。
    - message_id：用于幂等去重，前端负责重试
    - trace_id：用于链路追踪，方便日志排查

    执行步骤（面试时可以说清楚）：
    1️⃣ 组装请求：把前端参数封装成 ChatRequest
    2️⃣ 委托给 ChatService.handle() 处理（核心业务逻辑）
    3️⃣ 返回纯文本：UI 层只需要字符串，不需要复杂对象
    """
    # 第一步：组装请求（参数校验与封装）
    req = ChatRequest(
        session_id=session_id,
        message_id=message_id,  # 前端生成的消息唯一 ID（用于幂等去重）
        trace_id=trace_id,  # 前端生成的链路追踪 ID（方便日志排查）
        user_input=user_input,
        api_key=api_key,
    )
    # 第二步：委托给核心服务处理（所有业务逻辑都在 ChatService）
    resp = _service.handle(req)
    # 第三步：返回纯文本（UI 层只需要最终答案）
    return resp.answer