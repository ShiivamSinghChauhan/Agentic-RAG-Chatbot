from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from rag import get_retriever, get_document
import requests
import sqlite3
import os

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b", streaming=True)

search_tool = DuckDuckGoSearchRun(region="us-en")


@tool(description="Do basic arithmetic on two numbers. operation can be add, sub, mul or div")
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    if operation == "add":
        result = first_num + second_num
    elif operation == "sub":
        result = first_num - second_num
    elif operation == "mul":
        result = first_num * second_num
    elif operation == "div":
        if second_num == 0:
            return {"error": "can't divide by zero"}
        result = first_num / second_num
    else:
        return {"error": f"unsupported operation '{operation}'"}

    return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}


@tool(description="Get the latest stock price for a symbol like AAPL or TSLA")
def get_stock_price(symbol: str) -> dict:
    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol,
        "apikey": os.getenv("ALPHA_VANTAGE_API_KEY"),
    }
    r = requests.get("https://www.alphavantage.co/query", params=params)
    return r.json()


@tool(description="Search the pdf uploaded in this chat. Always pass the thread_id of the chat.")
def rag_tool(query: str, thread_id: str) -> dict:
    retriever = get_retriever(thread_id)
    if retriever is None:
        return {"error": "No pdf uploaded in this chat yet"}

    result = retriever.invoke(query)
    return {
        "query": query,
        "context": [doc.page_content for doc in result],
        "metadata": [doc.metadata for doc in result],
        "source_file": get_document(thread_id)["filename"],
    }


tools = [search_tool, calculator, get_stock_price, rag_tool]
llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def chat_node(state: ChatState, config: RunnableConfig)->ChatState:
    thread_id = config["configurable"]["thread_id"]
    system_message = SystemMessage(content=(
        "You are a helpful assistant. For questions about the uploaded pdf call rag_tool "
        f"with thread_id {thread_id}. You can also use web search, the calculator and the "
        "stock price tool when needed. If there is no pdf, ask the user to upload one."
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
