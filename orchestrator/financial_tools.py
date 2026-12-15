import yfinance as yf
import json
from langchain_core.tools import tool
from langchain_tavily import TavilySearch


@tool
def search_company_symbol(company_name: str) -> str:
    """Find the stock ticker symbol of a company."""

    result = yf.Search(company_name, max_results=5)

    return json.dumps(result.quotes, default=str)


@tool
def get_company_info(symbol: str) -> str:
    """Retrieve company information, financial ratios,
    valuation metrics and business details."""

    company = yf.Ticker(symbol)

    return json.dumps(company.info, default=str)


@tool
def get_income_statement(symbol: str) -> str:
    """Retrieve annual revenue, expenses and profitability."""

    company = yf.Ticker(symbol)

    return company.income_stmt.to_json(date_format="iso")


@tool
def get_balance_sheet(symbol: str) -> str:
    """Retrieve annual assets, liabilities, debt and equity."""

    company = yf.Ticker(symbol)

    return company.balance_sheet.to_json(date_format="iso")


@tool
def get_cash_flow(symbol: str) -> str:
    """Retrieve annual operating, investing and financing
    cash flows."""

    company = yf.Ticker(symbol)

    return company.cashflow.to_json(date_format="iso")


tavily_tool = TavilySearch(max_results=4)


tools = [
    search_company_symbol,
    get_company_info,
    get_income_statement,
    get_balance_sheet,
    get_cash_flow,
    tavily_tool
]