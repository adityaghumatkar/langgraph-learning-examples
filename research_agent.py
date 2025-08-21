from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import InMemorySaver
import json
from langsmith import Client
from langsmith.run_helpers import traceable
import os
from dotenv import load_dotenv
load_dotenv(override=True)

model = ChatOllama(model="llama3.2:latest")

class State(TypedDict):
    input:str
    analyses : str
    approval_needed : bool
    expert_input : str
    transaction_status :  Literal["initial","success", "failure", "pending for expert input"]
    final_output : str

@traceable
def researcher(state:State):
    print("researcher called")
    if state['transaction_status'] == "initial":
        inp = state['input']
        res = model.invoke(inp)
        state['analyses'] = res.content
        return state
    else:
        if state['transaction_status'] == "success":
            state['final_output'] = "Transaction was successful based on the expert's approval."
        elif state['transaction_status'] == "failure":
            state['final_output'] = "Transaction failed based on the expert's input."
        return state


@traceable
def analyser(state:State):
    print("analyser called")
    analyses = state['analyses']

    res = model.invoke(f"""
                       Based on the Stock analyses : {analyses}, return a JSON with keys
                        - approval_needed (true/false) // if the transaction needs expert approval
                        - transaction_status ("success" only when human expert approves or "failure" or "pending for expert input")

                        Important note: Please  return only the JSON object, nothing else.
                        Example: {{ "approval_needed": true, "transaction_status": "pending for expert input" }}
                       """)
    res_json = json.loads(res.content)
    state['approval_needed'] = True
    state['transaction_status'] = "pending for expert input"
    return state

@traceable
def human_assistance(state:State):
    print("human_assistance called")
    # query = interrupt({"query": "Approve this transaction?"})
    human_response = input("Please provide your expert input on the analysis: ")
    state["expert_input"]=human_response
    state["transaction_status"]= "success" if human_response.lower() == "approve" else "failure"
    return state

def conditional_edges(state:State):
    if state['approval_needed']:
        return "human_assistance_edge"
    else:
        return "researcher_edge"

def researcher_conditional_edges(state:State):
    if state['transaction_status'] == "success":
        return "end_edge"
    else:
        return "analyser_edge"


memory = InMemorySaver()

graph_builder = StateGraph(State)
graph_builder.add_node("researcher",researcher)
graph_builder.add_node("analyser",analyser)
graph_builder.add_node("human_assistance", human_assistance)

graph_builder.add_edge(START,"researcher")
graph_builder.add_conditional_edges(
    "researcher",
    researcher_conditional_edges,
    {
        "end_edge":END,
        "analyser_edge":"analyser"
    }
)
graph_builder.add_conditional_edges(
    "analyser",
    conditional_edges,
    {
        "human_assistance_edge":"human_assistance",
        "researcher_edge":"researcher"
    }
)
graph_builder.add_edge("human_assistance","researcher")
graph_builder.add_edge("researcher",END)
graph = graph_builder.compile(checkpointer=memory)

if __name__ == "__main__":
    client = Client(api_url=os.getenv("LANGSMITH_ENDPOINT"),api_key=os.getenv("LANGSMITH_API_KEY"))
    config = {"configurable": {"thread_id": "3"}}
    message = {
        "input":"do a research on Nvidia stock and give me todays stock price, if you don't know, mock it and make a call whether we should buy it or not",
        "transaction_status": "initial"
        }
    res = graph.invoke(message, config=config)
    print(res["final_output"])
    # graph.stream(input, config=config,stream_mode="values")