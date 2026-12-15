from langchain_community.tools import WikipediaQueryRun,YahooFinanceNewsTool
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_tavily import TavilySearch
import json


wiki_api  = WikipediaAPIWrapper(
    top_k_results = 1,
    doc_content_chars_max=500
)
#1 tool
wiki_tool = WikipediaQueryRun(api_wrapper=wiki_api)


#2 tool
tavily_tool = TavilySearch(
    max_results = 4
)

#3tool
yahoo_news_tools = YahooFinanceNewsTool()


#4 tool
import requests
import os
from langchain_core.tools import tool

@tool
def news_tool(query: str):
    """Search recent news about a company or topic."""

    response = requests.get(
        "https://newsapi.org/v2/everything",
        params={
            "q":query,
            "pageSize": 2,
            "apiKey": os.getenv("NEWS_API_KEY")
        }
    )

    return json.dumps(response.json()["articles"], ensure_ascii=False)

model_tools = [wiki_tool , news_tool , tavily_tool , yahoo_news_tools]
