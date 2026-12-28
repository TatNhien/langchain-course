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
    discount = discount_tiers.get(discount_tier, 0) #hàm .get lấy trong thư viện Python để truy cập 
    #giá trị của một khóa trong từ điển (dictionary).
    return round(price * (1 - discount / 100), 2)

@traceable(name="langchain_tool_calling_agent") #Dùng langsmith để theo dõi các cuộc gọi công cụ (tool calls) và các tương tác của agent.
def run_agent(question: str):
    # Ý TƯỞNG: LLM chỉ biết "nói", không tự chạy được hàm Python.
    # Nó là ông sếp viết phiếu yêu cầu, code của ta là nhân viên cầm phiếu đi làm.
    # Vòng lặp: hỏi LLM -> LLM đưa phiếu -> ta chạy tool -> báo kết quả -> hỏi lại.

    # BƯỚC 1: chuẩn bị đồ nghề
    # Vào: 2 tool (đã bọc @tool của LangChain nên có .name, .invoke)
    # Ra : sổ danh bạ {"tên tool": tool}, để từ cái TÊN trên phiếu tìm ra đúng tool
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}          # Python thuần

    # BƯỚC 2: tạo bộ não và đưa cho nó "thực đơn" tool
    llm = init_chat_model(MODEL, temperature=0)      # langchain: ra đối tượng ChatGroq; 0 = ít ngẫu hứng
    llm_with_tools = llm.bind_tools(tools)           # langchain-groq: gửi kèm tên, mô tả, tham số của tool

    # BƯỚC 3: mở cuốn sổ hội thoại (LLM không tự nhớ, mỗi lần hỏi phải gửi cả sổ)
    messages = [                                     # langchain-core: các loại tin nhắn
        SystemMessage(                               # luật chơi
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
        HumanMessage(content=question),              # câu hỏi của khách
    ]

    # BƯỚC 4: vòng lặp agent (có giới hạn để không chạy mãi, tốn tiền)
    for i in range(MAX_ITERATIONS):
        print(f"Vòng lặp suy nghĩ {i + 1}:")

        # 4a. Hỏi LLM. Vào: cả cuốn sổ. Ai làm: langchain-groq gọi API Groq. Ra: AIMessage
        ai_message = llm_with_tools.invoke(messages)
        ai_message.pretty_print()                    # langchain-core: in cho dễ đọc

        # 4b. Không có phiếu gọi tool => đây là câu trả lời cuối
        if not ai_message.tool_calls:                # list, rỗng = không cần tool
            return ai_message.content                # str

        # 4c. Đọc phiếu. Chỉ giữ phiếu ĐẦU TIÊN: bước sau cần kết quả bước trước.
        #     Cắt luôn trong ai_message, vì API đòi mỗi phiếu trong sổ phải có kết quả.
        ai_message.tool_calls = ai_message.tool_calls[:1]
        ai_message.invalid_tool_calls = []          # bỏ luôn phiếu viết hỏng (JSON sai)
        tool_call = ai_message.tool_calls[0]         # dict: {"name", "args", "id", ...}

        # 4d. Chạy tool. Vào: dict tham số. Ai làm: .invoke của langchain-core
        #     (kiểm tra kiểu rồi gọi hàm Python của ta). Ra: số float
        tool_to_use = tools_dict.get(tool_call["name"])
        if tool_to_use is None:                      # LLM bịa tên tool
            raise ValueError(f"Tool '{tool_call['name']}' not found")
        observation = tool_to_use.invoke(tool_call["args"])
        print(f"  [Tool Result] {observation}")

        # 4e. Ghi sổ: phiếu yêu cầu, rồi kết quả. Cùng "id" để LLM biết kết quả của phiếu nào.
        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call["id"]))

    return "Max iterations reached"


if __name__ == "__main__":
    print("Welcome to the Groq LLM Agent with Tool Calling!")
    print()
    result = run_agent("What is the price of a phone and apply a gold discount?")
    print(f"Final Result: {result}")
