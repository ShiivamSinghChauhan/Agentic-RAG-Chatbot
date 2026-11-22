from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from tools import tools
from rag import get_documents, delete_documents
import sqlite3
import os

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), streaming=True)
llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def build_system_message(thread_id):
    documents = get_documents(thread_id)
    if documents:
        names = ", ".join(doc["filename"] for doc in documents)
        pdf_note = (
            f"The user has uploaded these pdfs in this chat: {names}. Use search_documents for "
            "anything that might be answered from them and mention the file and page numbers you used."
        )
    else:
        pdf_note = "No pdf is uploaded in this chat yet. If the user asks about a document, tell them to upload it from the sidebar."

    return SystemMessage(content=(
        "You are a helpful assistant. You can search the web, use the calculator and "
        f"look up stock prices when needed. {pdf_note}"
    ))


def chat_node(state: ChatState, config: RunnableConfig)->ChatState:
    system_message = build_system_message(config["configurable"]["thread_id"])
    response = llm_with_tools.invoke([system_message, *state["messages"]], config=config)
    return {"messages": [response]}


conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)
graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


def retrieve_all_threads():
    return list(dict.fromkeys(i.config["configurable"]["thread_id"] for i in checkpointer.list(None)))


def get_thread_title(thread_id):
    state = chatbot.get_state({"configurable": {"thread_id": thread_id}}).values
    for msg in state.get("messages", []):
        if msg.type == "human":
            return msg.content[:30]
    return "Untitled chat"


def delete_thread(thread_id):
    checkpointer.delete_thread(thread_id)
    delete_documents(thread_id)
