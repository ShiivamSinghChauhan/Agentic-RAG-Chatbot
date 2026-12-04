import streamlit as st
from chatbot.graph import chatbot, retrieve_all_threads, get_thread_title, delete_thread
from chatbot.rag import ingest_pdf, get_documents
from langchain_core.messages import HumanMessage, AIMessageChunk, ToolMessage
import json
import uuid

st.set_page_config(page_title="Agentic RAG Chatbot", page_icon="📄")

TOOL_LABELS = {
    "web_search": "Searching the web",
    "search_documents": "Searching your pdfs",
    "get_stock_price": "Checking the stock price",
    "get_weather": "Checking the weather",
    "convert_currency": "Converting currency",
    "calculator": "Calculating",
}

if "user" not in st.query_params:
    st.query_params["user"] = uuid.uuid4().hex
user_id = st.query_params["user"]

if "threads" not in st.session_state:
    st.session_state["threads"] = retrieve_all_threads(user_id)

if "current_thread" not in st.session_state:
    st.session_state["current_thread"] = ""

if "failed_pdfs" not in st.session_state:
    st.session_state["failed_pdfs"] = {}


def get_sources(tool_message):
    if tool_message.name != "search_documents":
        return []
    try:
        data = json.loads(tool_message.content)
    except (json.JSONDecodeError, TypeError):
        return []
    return [f"{r['file']} (page {r['page']})" for r in data.get("results", [])]


def show_sources(sources):
    if sources:
        st.caption("Sources: " + ", ".join(dict.fromkeys(sources)))


def load_chats(thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    messages = chatbot.get_state(config).values.get("messages", [])

    conversation = []
    sources = []
    for msg in messages:
        if msg.type == "human":
            conversation.append({"role": "user", "content": msg.content, "sources": []})
        elif msg.type == "tool":
            sources.extend(get_sources(msg))
        elif msg.type == "ai" and msg.content:
            conversation.append({"role": "assistant", "content": msg.content, "sources": sources})
            sources = []

    return conversation


def show_chat_history(thread_id):
    for msg in load_chats(thread_id):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            show_sources(msg["sources"])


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

st.sidebar.title("Agentic RAG Chatbot")

if st.sidebar.button("New Chat", width="stretch"):
    st.session_state["current_thread"] = generate_new_thread()

current_thread = st.session_state["current_thread"]

st.sidebar.subheader("Documents")
uploaded_pdfs = st.sidebar.file_uploader(
    "Upload PDFs for this chat", type=["pdf"], accept_multiple_files=True, key=f"pdf_{current_thread}"
)
indexed = [doc["filename"] for doc in get_documents(current_thread)]

for pdf in uploaded_pdfs:
    if pdf.name in indexed:
        continue
    if pdf.file_id in st.session_state["failed_pdfs"]:
        st.sidebar.warning(st.session_state["failed_pdfs"][pdf.file_id])
        continue

    with st.sidebar.status(f"Indexing {pdf.name}...") as status_box:
        try:
            ingest_pdf(pdf.getvalue(), current_thread, pdf.name)
            status_box.update(label=f"{pdf.name} indexed", state="complete")
        except ValueError as e:
            st.session_state["failed_pdfs"][pdf.file_id] = str(e)
            status_box.update(label=str(e), state="error")

for doc in get_documents(current_thread):
    st.sidebar.caption(f"{doc['filename']} - {doc['pages']} pages, {doc['chunks']} chunks")

st.sidebar.subheader("Conversations")

for thread_id in st.session_state["threads"]:
    is_current = thread_id == st.session_state["current_thread"]
    open_col, delete_col = st.sidebar.columns([5, 1])

    if open_col.button(
        get_thread_title(thread_id),
        key=thread_id,
        type="primary" if is_current else "secondary",
        width="stretch",
    ):
        st.session_state["current_thread"] = thread_id
        st.rerun()

    if delete_col.button("🗑", key=f"delete_{thread_id}"):
        delete_thread(thread_id)
        st.session_state["threads"].remove(thread_id)
        if is_current:
            st.session_state["current_thread"] = generate_new_thread()
        st.rerun()

show_chat_history(current_thread)

user_message = st.chat_input("Ask anything, or ask about your pdfs")
if user_message:
    with st.chat_message("user"):
        st.markdown(user_message)

    input_state = {"messages": [HumanMessage(content=user_message)]}
    config = {
        "configurable": {"thread_id": current_thread},
        "metadata": {"thread_id": current_thread, "user_id": user_id},
        "tags": ["streamlit"],
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status = {"box": None}
        sources = []
        used_tools = []

        def stream_reply():
            for message_chunk, metadata in chatbot.stream(input_state, config=config, stream_mode="messages"):
                if isinstance(message_chunk, ToolMessage):
                    sources.extend(get_sources(message_chunk))
                    continue

                if not isinstance(message_chunk, AIMessageChunk):
                    continue

                for tool_call in message_chunk.tool_call_chunks:
                    name = tool_call.get("name")
                    if not name:
                        continue

                    used_tools.append(name)
                    label = TOOL_LABELS.get(name, f"Using {name}") + "..."
                    if status["box"] is None:
                        status["box"] = st.status(label, expanded=False)
                    else:
                        status["box"].update(label=label, state="running")

                if message_chunk.content:
                    yield message_chunk.content

        st.write_stream(stream_reply())

        if status["box"] is not None:
            status["box"].update(label="Used " + ", ".join(dict.fromkeys(used_tools)), state="complete")

        show_sources(sources)
