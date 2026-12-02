import os

import requests
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from chatbot.rag import get_retriever

search_tool = DuckDuckGoSearchRun(
    name="web_search",
    description="Search the web. Use it for news, recent events or anything that changes over time.",
    api_wrapper=DuckDuckGoSearchAPIWrapper(region="us-en"),
)

WEATHER_CONDITIONS = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    80: "rain showers",
    81: "rain showers",
    82: "heavy rain showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "thunderstorm with hail",
}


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


@tool(description="Get the current weather for a city")
def get_weather(city: str) -> dict:
    try:
        places = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            timeout=10,
        ).json().get("results")
        if not places:
            return {"error": f"couldn't find a place called {city}"}

        place = places[0]
        weather = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
                "timezone": "auto",
            },
            timeout=10,
        ).json()["current"]
    except (requests.RequestException, KeyError) as e:
        return {"error": f"couldn't get the weather: {e}"}

    return {
        "city": place["name"],
        "country": place.get("country"),
        "local_time": weather["time"],
        "temperature_c": weather["temperature_2m"],
        "feels_like_c": weather["apparent_temperature"],
        "humidity_percent": weather["relative_humidity_2m"],
        "wind_kmh": weather["wind_speed_10m"],
        "condition": WEATHER_CONDITIONS.get(weather["weather_code"], "unknown"),
    }


@tool(description="Convert an amount between currencies at the latest exchange rate. Use codes like USD, INR, EUR")
def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    from_currency, to_currency = from_currency.upper(), to_currency.upper()
    try:
        r = requests.get(
            "https://api.frankfurter.dev/v1/latest",
            params={"base": from_currency, "symbols": to_currency},
            timeout=10,
        )
        r.raise_for_status()
    except requests.RequestException as e:
        return {"error": f"couldn't get the exchange rate for {from_currency} to {to_currency}: {e}"}

    data = r.json()
    rate = data["rates"].get(to_currency)
    if rate is None:
        return {"error": f"no exchange rate for {from_currency} to {to_currency}"}

    return {
        "amount": amount,
        "from": from_currency,
        "to": to_currency,
        "rate": rate,
        "converted": round(amount * rate, 2),
        "rate_date": data["date"],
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


tools = [search_tool, calculator, get_stock_price, get_weather, convert_currency, search_documents]
