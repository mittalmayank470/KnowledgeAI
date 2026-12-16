import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

groq_api = os.getenv("GROQ_API_KEY")
model = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=groq_api
)

groq_api_3 = os.getenv("GROQ_API_KEY_3")
model_3 = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=groq_api_3
)




from typing import TypedDict, Annotated
from pydantic import BaseModel,Field
import operator
from langgraph.types import Send
from .financial_agent import financial_agent
from langchain_core.messages import HumanMessage

class Research_Section(BaseModel):
    name:str = Field(description="name of the reserach task")
    description:str = Field(description="detailed instruction of research")

class Research_Sections(BaseModel):
    sections:list[Research_Section]

planner = model.with_structured_output(Research_Sections,method="json_schema")

class State(TypedDict):
    topic:str
    tasks:list[Research_Section]
    completed_tasks:Annotated[list[str],operator.add]
    final_report:str

class WorkerState(TypedDict):
    topic: str
    task:Research_Section
    completed_tasks:Annotated[list[str],operator.add]

def orchestrator(state:State):
    research_plan = planner.invoke(
        f"""you are a financial research analyst you need to create the research topic
        into individual research topic .
        generate between 1 to 4 such topic 

        on the topic {state["topic"]}"""
    )
    return {"tasks":research_plan.sections}

def worker(state: WorkerState):

    task = state["task"]
    prompt = f"""
    You are a professional financial research analyst.
    Original research topic: {state["topic"]}
    Assigned task: {task.name}
    Description: {task.description}
    Use the available tools to conduct actual research.
    Maximum 300 words.
    """

    research_result = financial_agent.invoke({
        "messages": [HumanMessage(content=prompt)]
    })

    return {
        "completed_tasks": [research_result["messages"][-1].content]
    }

def assign_worker(state:State):
    return [
        Send("worker" , {"task":task , "topic":state["topic"]})
            for task in state["tasks"]
        ]

def synthesizer(state:State):
    research = state["completed_tasks"]
    response = model_3.invoke(
        f"""
        You are a professional research report writer.

        Prepare a comprehensive research report on:
        {state["topic"]}

        Use the following research findings:
        {research}

        Combine the findings into a well-structured report.
        Avoid unnecessary repetition.
        max 300 words
        """
    )
    return {"final_report":response.content}

from langgraph.graph import START,END,StateGraph
builder = StateGraph(State)
builder.add_node("orchestrator",orchestrator)
builder.add_node("worker",worker)
builder.add_node("synthesizer",synthesizer)

builder.add_edge(START,"orchestrator")
builder.add_conditional_edges(
    "orchestrator",
    assign_worker,
    ["worker"]
)
builder.add_edge("worker","synthesizer")
builder.add_edge("synthesizer",END)

final_graph = builder.compile()

def get_financial_report(topic: str):

    result = final_graph.invoke(
        {
            "topic": topic,
            "completed_tasks": []
        },
        config={"max_concurrency": 2}
    )

    return result

