"""
core/id_gen.py — ID 生成工具（前端负责生成）

注意：所有 ID 都由前端生成，后端不再生成任何 ID。
- message_id：前端生成，用于幂等去重（同一消息不重复处理）
- trace_id  ：前端生成，贯穿"入口 → ChatService → 模型/工具 → 存储"全链路，方便排查

前端生成建议：
- message_id：使用 UUID4 或雪花算法
- trace_id：使用 UUID4.hex（32位）或短 UUID
"""

from __future__ import annotations

# 注意：后端不再生成任何 ID，所有 ID 都由前端提供
# 前端示例代码：
# import uuid
# message_id = str(uuid.uuid4())
# trace_id = uuid.uuid4().hex