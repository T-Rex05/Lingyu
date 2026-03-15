"""
core/intent.py — 意图识别模块（生产可运行版）

实现要点：
- 使用 ChatTongyi 做意图识别
- 强约束输出 JSON，便于后续路由/补槽
- 健壮解析：容忍模型偶发输出前后缀文字

说明：ChatService 统一构建 llm 并注入 IntentRecognizer
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.prompts import ChatPromptTemplate


@dataclass(frozen=True)
class IntentResult:
    intents: list[str]
    slots: dict[str, Any]
    confidence: float


class IntentRecognizer:
    def __init__(self, llm) -> None:
        self._llm = llm
        self._prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """你是电商客服意图识别器。你必须只输出 JSON，不要输出任何解释文字。

输出 JSON schema：
{{"intents": ["track_shipping"], "slots": {{"order_id": null, "new_address": null}}, "confidence": 0.0}}

候选 intents：
- track_shipping 物流查询
- change_address 改地址
- refund         退货退款
- complaint      投诉
- general        其它/闲聊

规则：
- intents 可包含多个
- confidence 取值 0~1
- 未提到订单号则 order_id 为 null；未提到新地址则 new_address 为 null""",
            ),
            ("human", "用户输入：{input}\nJSON="),
        ])

    def recognize(self, user_input: str) -> IntentResult:
        raw = (self._prompt | self._llm).invoke({"input": user_input}).content
        data = self._parse_json(raw)

        intents = data.get("intents")
        if not isinstance(intents, list):
            intent = data.get("intent")
            intents = [intent] if isinstance(intent, str) else []
        intents = [x.strip() for x in intents if isinstance(x, str) and x.strip()] or ["general"]

        slots = data.get("slots") if isinstance(data.get("slots"), dict) else {}

        confidence = data.get("confidence", 0.0)
        try:
            confidence = float(confidence)
        except Exception:
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        return IntentResult(intents=intents, slots=slots, confidence=confidence)

    def _parse_json(self, text: str) -> dict[str, Any]:
        if not text:
            return {"intents": ["general"], "slots": {}, "confidence": 0.0}

        s = text.strip()
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass

        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass

        return {"intents": ["general"], "slots": {}, "confidence": 0.0}