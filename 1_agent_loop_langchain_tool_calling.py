from dotenv import load_dotenv
import langchain
load_dotenv()  # Load environment variables from .env file
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
MAX_ITERATIONS = 10
MODEL = "groq:openai/gpt-oss-120b"
llm = init_chat_model(MODEL, temperature=0)
from langsmith import traceable

# Define a tool that the agent can call

@tool
def get_product_price(product: str) -> float:
    """
    Get the price of a product in the catalog.
    """
    print(f"  >> get_product_price called with product: '{product}')")
    product_prices = {
        "laptop": 999.99,
        "phone": 599.99,
        "tablet": 399.99
    }
    return product_prices.get(product, 0.0)
@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """
    Apply a discount tier to a price and return the final price.
    Available discount tiers: bronze (5%), silver (10%), gold (15%)
    """
    print(f" Executing apply_discount with price: {price}, discount_tier: '{discount_tier}')")
    discount_tiers = {
        "bronze": 5,
        "silver": 10,
        "gold": 15
    }
    discount = discount_tiers.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)

@traceable(name="langchain_tool_calling_agent")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_by_name = {t.name: t for t in tools} # dùng để tạo một từ điển ánh xạ tên công cụ (tool name) với đối tượng công cụ tương ứng. Điều này giúp dễ dàng truy cập và gọi các công cụ dựa trên tên của chúng trong quá trình thực hiện agent.
    llm_with_tools = llm.bind_tools(tools) # lệnh bind_tools trong thư viện langchain giúp liên kết các công cụ (tools) với mô hình ngôn ngữ (LLM). Khi bạn gọi llm_with_tools.invoke(messages), mô hình sẽ có khả năng nhận biết và gọi các công cụ đã được liên kết để thực hiện các tác vụ cụ thể dựa trên yêu cầu của người dùng.

    messages = [    #Phần này tạo một danh sách các tin nhắn (messages) để gửi đến mô hình ngôn ngữ (LLM). Nó bao gồm một tin nhắn hệ thống (SystemMessage) và một tin nhắn từ người dùng (HumanMessage). Tin nhắn hệ thống cung cấp hướng dẫn cho LLM về vai trò của nó (trợ lý mua sắm) và cách thực hiện các tác vụ cụ thể (gọi công cụ get_product_price trước, sau đó gọi apply_discount với giá trị trả về từ công cụ đầu tiên). Tin nhắn từ người dùng chứa câu hỏi mà người dùng muốn hỏi LLM.
        SystemMessage(content="You are a shopping assistant. Strict rules: You must follow these steps strictly: First call get_product_price, "
                              "then call apply_discount with the price it returned. Never guess a price."),
        HumanMessage(content=question),
    ]

    for i in range(MAX_ITERATIONS):
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        if not ai_message.tool_calls:          # không gọi tool nữa => câu trả lời cuối
            return ai_message.content

        for call in ai_message.tool_calls:     # chạy tool, trả kết quả lại cho LLM
            output = tools_by_name[call["name"]].invoke(call["args"])
            messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))

    return "Max iterations reached"

if __name__ == "__main__":
    print("Welcome to the Groq LLM Agent with Tool Calling!")
    print()
    result = run_agent("What is the price of a phone and apply a gold discount?")
    print(f"Final Result: {result}")