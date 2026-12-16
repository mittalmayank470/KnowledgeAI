import os
from dotenv import load_dotenv
from langchain_core.messages import AnyMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing import TypedDict, Annotated
from .financial_tools import tools
load_dotenv()
from langchain_groq import ChatGroq


groq_api_2 = os.getenv("GROQ_API_KEY_2")
model_2 = ChatGroq(
    model_2="openai/gpt-oss-120b",
    api_key=groq_api_2
)

model_2_with_tools = model_2.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def llm_call(state: AgentState):
    return {
        "messages": [model_2_with_tools.invoke(state["messages"])]
    }


tool_node = ToolNode(tools)


builder = StateGraph(AgentState)

builder.add_node("llm_call", llm_call)
builder.add_node("tool_node", tool_node)

builder.add_edge(START, "llm_call")

builder.add_conditional_edges(
    "llm_call",
    tools_condition,
    {
        "tools": "tool_node",
        END: END
    }
)

builder.add_edge("tool_node", "llm_call")

financial_agent = builder.compile()