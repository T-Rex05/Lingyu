"""
config.py
配置文件 - 存储通义千问 API 密钥与模型配置
"""
import os

# 1) API Key：从环境变量中读取，避免写死在代码里
#    macOS/Linux 示例：export DASHSCOPE_API_KEY=xxx
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

# 2) 模型名称：只改这一行就能切换（第1章：统一接口，轻松换模型）
TONGYI_MODEL = "qwen-turbo"  # 可选: qwen-turbo, qwen-plus, qwen-max

# 3) 推荐：把“可调参数”也统一放配置里（第1章：参数决定稳定性/成本/延迟）
#    temperature 越低越稳（客服/工具类建议 0.1~0.4）
TONGYI_TEMPERATURE = 0.3

#    max_tokens 控制最长输出，避免一条消息生成过长导致成本与延迟失控
TONGYI_MAX_TOKENS = 1024

# 新版推荐：直接使用 ChatTongyi（无需 OpenAI 兼容 base_url）