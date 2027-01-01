from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

load_dotenv()

class Source(BaseModel):
    """Schema for a source used by the agent"""
    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer:str = Field(description="Agent's answer to the query")
    sources:List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")


llm = ChatOllama(model="gpt-oss:20b", num_ctx=16384)
tools = [TavilySearch()]
agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse,
    system_prompt="After searching, you must finish by calling the Agent Response Tool. You may not answer in plain text."
    )


def main():
    result = agent.invoke({"messages": HumanMessage(content="Please search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details.")})
    print(result)

if __name__ == "__main__":
    main()
