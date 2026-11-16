import os

import requests
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from rag import get_retriever

search_tool = DuckDuckGoSearchRun(api_wrapper=DuckDuckGoSearchAPIWrapper(region="us-en"))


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
    try:
        r = requests.get("https://www.alphavantage.co/query", params=params, timeout=10)
        r.raise_for_status()
    except requests.RequestException as e:
        return {"error": f"couldn't reach alpha vantage: {e}"}

    data = r.json()
    quote = data.get("Global Quote")
    if not quote:
        return {"error": data.get("Error Message") or data.get("Information") or f"no price found for {symbol}"}

    return {
        "symbol": quote.get("01. symbol"),
        "price": quote.get("05. price"),
        "change": quote.get("09. change"),
        "change_percent": quote.get("10. change percent"),
        "latest_trading_day": quote.get("07. latest trading day"),
    }


@tool(description="Search the pdfs the user uploaded in this chat")
def search_documents(query: str, config: RunnableConfig) -> dict:
    thread_id = config["configurable"]["thread_id"]
    retriever = get_retriever(thread_id)
    if retriever is None:
        return {"error": "No pdf uploaded in this chat yet"}

    result = retriever.invoke(query)
    return {
        "query": query,
        "results": [
            {
                "file": doc.metadata.get("source"),
                "page": doc.metadata.get("page", 0) + 1,
                "content": doc.page_content,
            }
            for doc in result
        ],
    }


tools = [search_tool, calculator, get_stock_price, search_documents]
