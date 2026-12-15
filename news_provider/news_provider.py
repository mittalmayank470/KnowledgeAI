from dotenv import load_dotenv
load_dotenv()
import os
import json
from langchain_groq import ChatGroq


groq_api = os.getenv("GROQ_API_KEY")

model = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=groq_api
)


from .tools import model_tools


model_with_tools = model.bind_tools(tools=model_tools)

from langgraph.graph import START,END,StateGraph
from typing import TypedDict,Annotated
from langgraph.graph.message import AnyMessage,add_messages
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_core.messages import SystemMessage, HumanMessage


class State(TypedDict):
    messages:Annotated[list[AnyMessage],add_messages]

def llm_call(state: State):

    system_prompt = SystemMessage(
        content="""
        You are a professional news research assistant.

        Use only the tools explicitly provided to you.
        Never invent tool names.
        Do not call open, browse or other unavailable tools.

        Use Tavily for current information and web research.
        Include source URLs wherever available.

        Once sufficient information is collected,
        provide a clear final answer
        and also provide a short answer in about less than 300 words  .
        """
    )

    response = model_with_tools.invoke(
        [system_prompt] + state["messages"]
    )

    return {"messages": [response]}

tool_node = ToolNode(tools=model_tools)

builder = StateGraph(State)
builder.add_node("llm_with_tools" , llm_call)
builder.add_node("tool_node" , tool_node)

builder.add_edge(START,"llm_with_tools")
builder.add_conditional_edges("llm_with_tools",tools_condition,{
    "tools":"tool_node",
    END:END
})
    #if the tool node is empty then route to end
    #if the too node is not empty route to the too node ,

builder.add_edge("tool_node","llm_with_tools")

graph = builder.compile()



from langchain_core.messages import HumanMessage

def get_news_answer(query):
    result = graph.invoke(
        {
        "messages": [HumanMessage(content=query)]
        }
    )
    return result["messages"][-1].content



