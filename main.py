from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from tavily import TavilyClient

load_dotenv()

@tool
def search(query: str) -> str:
    """
    Tool that searches over the internet.
    Args:
        query: The query to search for
    Returns:
        The search result
    """
    print(f'Searching for {query}')
    return tavily.search(query=query)


llm = ChatOllama(model="gpt-oss:20b", num_ctx=8192)
tools = [search]
agent = create_agent(model=llm, tools=tools)
tavily = TavilyClient()


def main():
    result = agent.invoke({"messages": HumanMessage(content="Please search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details.")})
    print(result)

if __name__ == "__main__":
    main()
