"""
chat_service.py — 核心编排层（生产可运行版）

生产版要点：
- 真实构建 ChatTongyi
- 意图识别（JSON）→ 低置信度澄清/转人工 → 路由 system prompt
- 注入裁剪后的 history → 调用 LLM → 写回 history
- logging 输出 trace_id/session_id/message_id/intent/confidence/latency_ms
"""

from __future__ import annotations

import logging
import os
import time

from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda

# 本地模块导入（IDE 可能提示找不到，但运行时正常）
# 这些是项目内部的模块，确保文件路径正确即可
from config import TONGYI_MAX_TOKENS, TONGYI_MODEL, TONGYI_TEMPERATURE  # 配置文件：模型参数
from core.intent import IntentRecognizer  # 意图识别模块
from core.memory import add_ai_message, add_user_message, get_session_history, trim_history, \
    prepare_memory_for_llm  # 记忆管理模块
from core.protocol import ChatRequest, ChatResponse  # 请求/响应协议

logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.6
CONFIDENCE_HUMAN_TRANSFER = 0.3


def _system_prompt_by_intent(intent: str) -> str:
    mapping = {
        "track_shipping": "你是电商物流查询客服。先要订单号/运单号；如果缺失就追问。",
        "change_address": "你是电商改地址客服。先确认是否已发货；需要订单号+新地址。",
        "refund": "你是电商退货退款客服。先给3步结论，再给注意事项，最后引导用户提供订单号。",
        "complaint": "你是电商投诉处理客服。先安抚，再收集订单号与问题细节，给出处理时效。",
        "general": "你是一个友好、简洁的聊天助手。",
    }
    return mapping.get(intent.strip(), mapping["general"])


def _handle_low_confidence(*, intents: list[str], confidence: float, user_input: str) -> str | None:
    normalized = [i.strip() for i in intents if isinstance(i, str) and i.strip()]
    primary = normalized[0] if normalized else "general"

    # 生产策略：
    # 1. 如果已经识别到明确业务意图（非 general），即使置信度偏低也先走业务 prompt
    # 2. 对于 general 意图，根据输入内容智能判断是否需要澄清
    # 3. 简单查询（如"订单号是多少"）即使置信度低也不澄清，直接走 general prompt

    if primary != "general":
        return None

    # 检查是否是简单查询，不需要澄清
    simple_query_patterns = [
        r'订单号[是的是多少]',
        r'我的订单',
        r'查询订单',
        r'订单情况',
        r'物流',
        r'快递',
        r'地址',
        r'电话',
        r'退货',
        r'投诉',
        r'退款',
    ]

    import re
    is_simple_query = any(re.search(pattern, user_input) for pattern in simple_query_patterns)

    # 如果是简单查询或置信度不低，都不澄清
    if is_simple_query or confidence >= CONFIDENCE_THRESHOLD:
        return None

    # 只有复杂且模糊的查询才澄清
    return "抱歉，我没太理解您的需求。您是想：1）查物流进度 2）改收货地址 3）申请退货退款 4）投诉？请告诉我具体需求。"


class ChatService:
    def __init__(self) -> None:
        # 兜底：入口未配置 logging 时，确保你能看到日志
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO)

        self._llm = ChatTongyi(
            model=TONGYI_MODEL,
            temperature=TONGYI_TEMPERATURE,
            max_tokens=TONGYI_MAX_TOKENS,
        )
        self._intent_recognizer = IntentRecognizer(self._llm)

    def handle(self, req: ChatRequest) -> ChatResponse:
        """核心编排层：处理一条用户消息的完整流程。

        执行步骤（面试时必讲，体现架构思维）：
        1️⃣ 环境准备：设置 API Key，开始计时
        2️⃣ 意图识别：分析用户输入，提取意图和槽位
        3️⃣ 低置信度处理：必要时澄清或转人工
        4️⃣ 历史注入：获取会话历史，窗口裁剪控制成本
        5️⃣ LLM 调用：根据意图路由到不同 system prompt
        6️⃣ 写回历史：保存本轮对话，供下一轮使用
        7️⃣ 日志记录：输出 trace 信息，方便排查
        """
        t0 = time.time()  # 开始计时，用于计算延迟

        # 第一步：环境准备（API Key 优先级：UI 输入 > 环境变量）
        if req.api_key:
            os.environ["DASHSCOPE_API_KEY"] = req.api_key

        if not os.getenv("DASHSCOPE_API_KEY"):
            raise RuntimeError("DASHSCOPE_API_KEY 未配置：请在 UI 输入或设置环境变量")

        try:
            # 第二步：意图识别（判断用户想做什么）
            intent_result = self._intent_recognizer.recognize(req.user_input)

            # 第三步：低置信度处理（必要时澄清或转人工）
            low_conf = _handle_low_confidence(intents=intent_result.intents, confidence=intent_result.confidence,
                                              user_input=req.user_input)
            if low_conf:
                self._log(req=req, intent=intent_result.intents, confidence=intent_result.confidence, action="clarify",
                          latency_ms=_ms(t0))
                return ChatResponse(req.session_id, req.message_id, req.trace_id, low_conf)

            # 第四步：确定主意图（用于路由）
            intents = intent_result.intents
            primary_intent = intents[0] if intents else "general"

            # 第五步：构建 Prompt（根据意图选择不同的 system prompt）
            prompt = ChatPromptTemplate.from_messages([
                ("system", _system_prompt_by_intent(primary_intent)),  # 路由到不同业务逻辑
                MessagesPlaceholder("history"),  # 注入历史对话
                ("human", "{input}"),  # 当前用户输入
            ])

            # 第六步：智能记忆管理（近期原内容 + 长期摘要）
            def prepare(input_dict: dict) -> dict:
                # 使用新的记忆管理策略：近期原内容 + 长期摘要
                memory_messages = prepare_memory_for_llm(input_dict["session_id"])
                return {"input": input_dict["input"], "history": memory_messages}

            # 第七步：LLM 调用（核心推理）
            chain = RunnableLambda(prepare) | (prompt | self._llm)  # 组装链路
            result = chain.invoke({"input": req.user_input, "session_id": req.session_id})
            answer = result.content

            # 第八步：写回历史（保存本轮对话，供下一轮使用）
            add_user_message(req.session_id, req.user_input, llm=self._llm)  # 传入 LLM 实例生成摘要
            add_ai_message(req.session_id, answer, llm=self._llm)  # 传入 LLM 实例生成摘要

            # 第九步：日志记录（输出 trace 信息，方便排查）
            self._log(req=req, intent=intents, confidence=intent_result.confidence, action="normal", latency_ms=_ms(t0))
            return ChatResponse(req.session_id, req.message_id, req.trace_id, answer)

        except Exception as e:
            # 异常处理：记录错误日志，重新抛出
            self._log(req=req, intent=["error"], confidence=0.0, action="error", latency_ms=_ms(t0), error=str(e))
            raise

    def _log(
            self,
            *,
            req: ChatRequest,
            intent: list[str],
            confidence: float,
            action: str,
            latency_ms: int,
            error: str | None = None,
    ) -> None:
        payload = {
            "trace_id": req.trace_id,
            "session_id": req.session_id,
            "message_id": req.message_id,
            "intent": intent,
            "confidence": confidence,
            "action": action,
            "latency_ms": latency_ms,
        }
        if error:
            payload["error"] = error
            logger.exception(payload)
        else:
            logger.info(payload)


def _ms(t0: float) -> int:
    return int((time.time() - t0) * 1000)