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
import sqlite3

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b", streaming=True)
llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def chat_node(state: ChatState, config: RunnableConfig)->ChatState:
    system_message = SystemMessage(content=(
        "You are a helpful assistant. For questions about the uploaded pdfs call search_documents. "
        "You can also use web search, the calculator and the stock price tool when needed. "
        "If there is no pdf, ask the user to upload one."
    ))

    response = llm_with_tools.invoke([system_message, *state["messages"]], config=config)
    return {"messages": [response]}


conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)
graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))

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
