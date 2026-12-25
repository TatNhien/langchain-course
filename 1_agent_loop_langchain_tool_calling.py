from dotenv import load_dotenv
import langchain
load_dotenv()  # Load environment variables from .env file
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
MAX_ITERATIONS = 10
MODEL = "groq:openai/gpt-oss-120b"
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
    discount = discount_tiers.get(discount_tier, 0) #hàm .get laatys trong thư viện Python để truy cập 
    #giá trị của một khóa trong từ điển (dictionary).
    return round(price * (1 - discount / 100), 2)

@traceable(name="langchain_tool_calling_agent")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    
    tools_dict = {t.name: t for t in tools} # dùng để tạo một từ điển ánh xạ tên công cụ (tool name) với đối tượng công cụ tương ứng.
                                 #Điều này giúp dễ dàng truy cập và gọi các công cụ dựa trên tên của chúng trong quá trình thực hiện agent.
    llm = init_chat_model(MODEL, temperature=0)
    llm_with_tools = llm.bind_tools(tools) # lệnh bind_tools trong thư viện langchain giúp liên kết các công cụ (tools) với mô hình ngôn ngữ (LLM). 
             #  Khi bạn gọi llm_with_tools.invoke(messages), mô hình sẽ có khả năng nhận biết và gọi các công cụ đã được liên kết để thực hiện các tác vụ 
        # cụ thể dựa trên yêu cầu của người dùng.
    messages = [    #Phần này tạo một danh sách các tin nhắn (messages) để gửi đến mô hình ngôn ngữ (LLM).
        # Nó bao gồm một tin nhắn hệ thống (SystemMessage) và một tin nhắn từ người dùng (HumanMessage). 
        # Tin nhắn hệ thống cung cấp hướng dẫn cho LLM về vai trò của nó (trợ lý mua sắm) và 
        # cách thực hiện các tác vụ cụ thể (gọi công cụ get_product_price trước, sau đó gọi apply_discount
        #  với giá trị trả về từ công cụ đầu tiên). Tin nhắn từ người dùng chứa câu hỏi mà người dùng muốn hỏi LLM.
        SystemMessage(
            content=
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."),
        HumanMessage(content=question),
        ]

    for i in range(MAX_ITERATIONS):
        print(f"Vòng lặp suy nghĩ {i + 1}:")
        ai_message = llm_with_tools.invoke(messages) # lênh này gọi phương thức invoke của đối tượng llm_with_tools, truyền vào danh sách messages.
        # (trong đó messages là danh sách các tin nhắn đã được tạo trước đó, bao gồm cả tin nhắn hệ thống và tin nhắn từ người dùng.). 
        # Câu lệnh này được thực hiện bởi thư viện langchain, và nó sẽ gửi các tin nhắn đến mô hình ngôn ngữ (LLM) để nhận phản hồi từ mô hình.
        """messages.append(ai_message)"""
        tool_calls = ai_message.tool_calls # Lệnh này truy cập thuộc tính tool_calls của đối tượng ai_message.
        # Thuộc tính tool_calls chứa thông tin về các cuộc gọi công cụ (tool calls) mà mô hình ngôn ngữ (LLM)
        #  đã quyết định thực hiện dựa trên câu hỏi và các tin nhắn trước đó. Mỗi cuộc gọi công cụ thường
        #  bao gồm tên công cụ và các đối số cần thiết để thực hiện cuộc gọi đó.
        if not tool_calls:          # không gọi tool nữa => câu trả lời cuối
            return ai_message.content
        # process only the first tool call for simplicity
        tool_calls = [tool_calls[0]] # lấy tool call đầu tiên trong danh sách tool_calls để xử lý. Điều này giúp đơn giản hóa quá trình xử lý, 
        # vì chỉ cần quan tâm đến cuộc gọi công cụ đầu tiên mà mô hình ngôn ngữ quyết định thực hiện.
        tool_name = tool_calls[0]["name"] # truy cập tên của công cụ (tool) từ cuộc gọi công cụ đầu tiên trong danh sách tool_calls.
        tool_args = tool_calls[0].get("args", {}) # truy cập các đối số (arguments) của công cụ từ cuộc gọi công cụ đầu tiên trong danh sách tool_calls.
        tool_call_id = tool_calls[0].get("id")
        print(f" [Tool selected: {tool_name} with args: {tool_args}]")
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found.")
        observation = tool_to_use.invoke(tool_args) # invoke nhận một dict đối số, không dùng **tool_args
        print(f" [Tool output: {observation}]")
        # Trả kết quả lại cho LLM, nếu không LLM không biết tool đã chạy
        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))
    return "Max iterations reached"

if __name__ == "__main__":
    print("Welcome to the Groq LLM Agent with Tool Calling!")
    print()
    result = run_agent("What is the price of a phone and apply a gold discount?")
    print(f"Final Result: {result}")