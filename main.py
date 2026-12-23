import sys
from dotenv import load_dotenv
from langchain_groq import ChatGroq
load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage

from langchain_tavily import TavilySearch as _Tavily

_tavily = _Tavily(max_results=3)

@tool
def TavilySearch(query: str) -> str:
    """Tìm kiếm trên internet và trả về kết quả dưới dạng chuỗi."""
    print(f"tìm kiếm: {query}")
    return str(_tavily.invoke({"query": query}))

llm = ChatGroq(model="openai/gpt-oss-120b")
tools = [TavilySearch]
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="Bạn là trợ lý tìm kiếm. Luôn trả lời bằng tiếng Việt, kể cả khi kết quả tìm kiếm bằng ngôn ngữ khác.",
)
def main():
    print("Hello from langchain-course!")
    response = agent.invoke({"messages": [HumanMessage(content="Tìm kiếm thông tin về Hà Nội.")]})
    for msg in response["messages"]:
        msg.pretty_print()

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
