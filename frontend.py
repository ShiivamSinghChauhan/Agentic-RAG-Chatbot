import streamlit as st
from backend import chatbot, retrieve_all_threads, get_thread_title
from langchain_core.messages import HumanMessage, AIMessageChunk
import uuid


if "threads" not in st.session_state:
    st.session_state["threads"] = retrieve_all_threads()

if "current_thread" not in st.session_state:
    st.session_state["current_thread"] = ""


def load_chats(thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    thread_chats_data = chatbot.get_state(config).values

    if not thread_chats_data:
        return []

    messages = thread_chats_data.get("chat_history", [])
    roles = {"human": "user", "ai": "assistant"}

    return [
        {"role": roles.get(msg.type, msg.type), "content": msg.content}
        for msg in messages
    ]


def show_chat_history(thread_id):
    for msg in load_chats(thread_id):
        with st.chat_message(msg["role"]):
            st.text(msg["content"])


def generate_new_thread():
    if st.session_state["threads"]:
        latest_thread_id = st.session_state["threads"][0]

        thread_chats_data = chatbot.get_state({"configurable": {"thread_id": latest_thread_id}}).values
        if not thread_chats_data:
            return latest_thread_id

    thread_id = str(uuid.uuid4())
    st.session_state["threads"].insert(0, thread_id)

    return thread_id


if not st.session_state["current_thread"]:
    st.session_state["current_thread"] = generate_new_thread()

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    st.session_state["current_thread"] = generate_new_thread()

st.sidebar.header("My conversation")

for thread_id in st.session_state["threads"]:
    is_current = thread_id == st.session_state["current_thread"]
    if st.sidebar.button(get_thread_title(thread_id), key=thread_id, type="primary" if is_current else "secondary"):
        st.session_state["current_thread"] = thread_id
        st.rerun()

show_chat_history(st.session_state["current_thread"])

user_message = st.chat_input("Type Here")
if user_message:
    with st.chat_message("user"):
        st.text(user_message)

    thread_id = st.session_state["current_thread"]
    input_state = {"chat_history": [HumanMessage(content=user_message)]}
    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                input_state,
                config=config,
                stream_mode="messages"
            ) if isinstance(message_chunk, AIMessageChunk)
        )
