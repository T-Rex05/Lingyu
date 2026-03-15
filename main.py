import uuid
import streamlit as st
from utils import get_chat_response


st.title("💬 「灵语」智能对话中枢")

with st.sidebar:
    dashscope_api_key = st.text_input("请输入通义千问 API 密钥：", type="password")
    st.markdown("[获取通义千问 API 密钥](https://dashscope.console.aliyun.com/)")
    st.markdown("---")
    st.markdown("### 使用说明")
    st.markdown("1. 在这里输入 API 密钥")
    st.markdown("2. 在下方输入框中与 AI 对话")
    st.markdown("3. AI 会自动记住对话历史")


# 为每个浏览器会话分配唯一 ID，用于区分对话历史（第2章：会话隔离）
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())

# 初始化消息历史（仅用于 UI 展示）
# 注意：这里的 messages 和 utils.py 里的 ChatMessageHistory 不是同一个东西：
# - UI messages：负责把对话展示在页面上
# - LangChain history：负责把历史注入 prompt 给模型用
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "ai", "content": "你好，我是通义千问聊天助手，有什么可以帮你的吗？"}
    ]


# 展示历史消息
for message in st.session_state["messages"]:
    st.chat_message(message["role"]).write(message["content"])


prompt = st.chat_input("请输入你的问题...")
if prompt:
    if not dashscope_api_key:
        st.info("请输入你的通义千问 API 密钥")
        st.stop()

    # 把用户消息加入历史并展示
    st.session_state["messages"].append({"role": "human", "content": prompt})
    st.chat_message("human").write(prompt)

    # 调用 LangChain 对话链（utils.py 会自动注入历史并更新历史）
    with st.spinner("AI 正在思考中，请稍等..."):
        response = get_chat_response(
            user_input=prompt,
            api_key=dashscope_api_key,
            session_id=st.session_state["session_id"],
            message_id=str(uuid.uuid4()),
            trace_id=str(uuid.uuid4().hex)
        )

    # 保存并展示 AI 回复
    msg = {"role": "ai", "content": response}
    st.session_state["messages"].append(msg)
    st.chat_message("ai").write(response)