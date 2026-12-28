# Vòng lặp agent với LangChain tool calling

Giải thích hàm `run_agent` trong [1_agent_loop_langchain_tool_calling.py](1_agent_loop_langchain_tool_calling.py).

## 1. Hiểu kiểu Feynman

Hãy tưởng tượng một **ông sếp bị nhốt trong phòng kín**:

- **Sếp (LLM)** suy luận giỏi nhưng không có tay. Ông không tự tra giá hay chạy hàm được.
- **Nhân viên (code của ta)** có tay, nhưng không tự quyết định phải làm gì.
- Hai bên trao đổi bằng **một cuốn sổ (`messages`)**.
- Sếp **mất trí nhớ** sau mỗi lần trả lời, nên lần nào cũng phải đưa lại cả cuốn sổ.

Sếp viết phiếu "tra giá phone". Ta đi tra, ghi `599.99` vào sổ rồi đưa lại. Sếp viết phiếu tiếp "giảm gold cho 599.99". Ta làm, ghi `509.99`. Lần này sếp không viết phiếu nữa mà trả lời khách.

## 2. Đầu vào → ai làm → đầu ra → vì sao

Đầu vào chung là `question` (chuỗi), đầu ra chung là câu trả lời (chuỗi).

| Bước | Đầu vào | Hàm (thư viện) | Đầu ra | Vì sao |
|---|---|---|---|---|
| 1. Danh bạ | 2 tool | dict comprehension (Python); `@tool` (LangChain) | `{"tên": tool}` | Phiếu chỉ ghi **tên**, cần tra ra hàm thật |
| 2a. Tạo LLM | tên model | `init_chat_model` (`langchain`) | đối tượng `ChatGroq` | Đổi nhà cung cấp chỉ cần đổi chuỗi `MODEL` (và cài gói tương ứng) |
| 2b. Đưa thực đơn | danh sách tool | `bind_tools` (`langchain_groq`) | LLM kèm mô tả tool | LLM phải biết có tool gì và cần tham số gì. Mô tả lấy từ docstring |
| 3. Mở sổ | luật và câu hỏi | `SystemMessage`, `HumanMessage` (`langchain_core`) | list tin nhắn | LLM không tự nhớ |
| 4a. Hỏi sếp | cả cuốn sổ | `.invoke` (`langchain_groq` gọi API Groq) | `AIMessage` | Để LLM quyết định bước kế tiếp |
| 4b. Kiểm tra | `tool_calls` | `if` (Python) | dừng hoặc làm tiếp | Không có phiếu nghĩa là đã xong |
| 4c. Lấy 1 phiếu | list phiếu | cắt `[:1]` (Python) | 1 dict | Giảm giá **phụ thuộc** kết quả tra giá |
| 4d. Làm việc | `args` | `tool.invoke` (`langchain_core`) | số `float` | Kiểm tra kiểu tham số rồi mới chạy hàm |
| 4e. Ghi sổ | kết quả | `ToolMessage` (`langchain_core`), `append` (Python) | sổ dài thêm | Không ghi thì LLM không biết kết quả. `id` nối kết quả với đúng phiếu |

`@traceable` (thư viện `langsmith`) giống camera ghi lại quá trình làm việc. Mặc định nó chỉ ghi khi bật biến môi trường `LANGSMITH_TRACING=true`.

## 3. Thuật toán

```text
ghi câu hỏi vào sổ
lặp tối đa 10 lần:
    phiếu = hỏi LLM(sổ)
    nếu không có phiếu: trả lời, dừng
    kết quả = chạy tool ghi trên phiếu
    ghi phiếu và kết quả vào sổ
```

LLM chưa biết giá, nên phải **hỏi, làm, nhìn kết quả, rồi mới nghĩ tiếp**. Giới hạn 10 lần để nó không lặp mãi và tốn tiền.

## 4. Code

```python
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
```

## 5. Kết quả chạy thử

Câu hỏi: `What is the price of a phone and apply a gold discount?`

| Vòng | LLM yêu cầu | Kết quả |
|---|---|---|
| 1 | `get_product_price(product="phone")` | `599.99` |
| 2 | `apply_discount(price=599.99, discount_tier="gold")` | `509.99` |
| 3 | không gọi tool | trả lời cuối |

> The phone's original price is **$599.99**. After applying the **gold discount (15%)**, the final price is **$509.99**.

## 6. Chỗ còn yếu (chưa sửa)

- `get_product_price("Phone")` (viết hoa) trả về `0.0` như thể đó là giá thật. Tương tự, `apply_discount` với hạng `"Gold"` giảm 0%.
- LLM truyền sai tham số thì chương trình dừng vì lỗi, không báo lại để LLM sửa.
- Nếu phiếu duy nhất bị hỏng JSON, hàm trả về câu trả lời rỗng.
