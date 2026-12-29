# Vòng lặp agent bằng prompt ReAct thô

Giải thích [3_raw_react_prompt.py](3_raw_react_prompt.py). Đọc cùng [agent_loop_giai_thich.md](agent_loop_giai_thich.md).

Khác biệt cốt lõi: **không còn tool calling**. LLM chỉ sinh ra chữ. Ta dạy nó viết theo mẫu, rồi tự đọc chữ đó bằng regex.

## 1. Hiểu kiểu Feynman

Vẫn là **ông sếp bị nhốt trong phòng kín**, nhưng lần này không có phiếu in sẵn:

- **Sếp (LLM)** chỉ viết được chữ lên giấy.
- Ta dán lên cửa một **tờ nội quy (prompt)**: có công cụ gì, và phải viết theo mẫu `Action:` / `Action Input:`.
- **Nhân viên (code của ta)** đọc tờ giấy, dò tìm hai dòng đó bằng mắt (regex), rồi đi làm.
- Ta dặn: "viết đến chữ `Observation` thì **dừng bút**", để sếp không tự bịa kết quả.
- Ta chép kết quả thật vào cuối tờ giấy, rồi đưa lại **cả tờ** (`prompt + scratchpad`).

Sếp viết sai mẫu một chút là nhân viên đọc không ra.

## 2. Đầu vào → ai làm → đầu ra → vì sao

Đầu vào chung là `question` (chuỗi), đầu ra chung là câu trả lời (chuỗi) hoặc `None`.

| Bước | Đầu vào | Hàm (thư viện) | Đầu ra | Vì sao |
|---|---|---|---|---|
| 1. Danh bạ | 2 hàm Python | dict viết tay | `{"tên": hàm}` | Cần tra từ tên ra hàm thật |
| 2a. Mô tả tool | dict tool | `inspect.signature`, `inspect.getdoc` (Python) | chuỗi văn bản | Thay cho JSON schema viết tay ở file 2 |
| 2b. Soạn nội quy | mô tả, tên tool | f-string | `react_prompt` | LLM chỉ biết về tool qua đoạn chữ này |
| 3. Mở giấy | `question` | `.format` (Python) | `prompt`, `scratchpad = ""` | Một chuỗi thay cho danh sách `messages` |
| 4a. Hỏi sếp | `prompt + scratchpad` | `ollama.chat` (`ollama`), không truyền `tools=` | đoạn chữ | `stop` chặn LLM tự viết `Observation` |
| 4b. Xong chưa? | đoạn chữ | `re.search` (Python) | có `Final Answer:` thì trả về | Đây là dấu hiệu dừng |
| 4c. Đọc yêu cầu | đoạn chữ | `re.search` | tên tool, chuỗi tham số | Không có `tool_calls` nên phải tự bóc |
| 4d. Tách tham số | `"1299.99, gold"` | `split`, `strip` (Python) | `["1299.99", "gold"]` | Hàm cần từng tham số riêng |
| 4e. Làm việc | tên, tham số | gọi hàm trực tiếp | `observation` (chuỗi) | Tên sai thì báo lỗi cho LLM đọc |
| 4f. Ghi giấy | output, kết quả | nối chuỗi | `scratchpad` dài thêm | Không ghi thì LLM không biết đã làm gì |

`@traceable` (`langsmith`) chỉ ghi lại quá trình để theo dõi. Nó không biến hàm thành tool.

## 3. Thuật toán

```text
soạn prompt có mô tả tool và câu hỏi
giấy nháp = rỗng
lặp tối đa 10 lần:
    chữ = hỏi LLM(prompt + giấy nháp), dừng trước "Observation"
    nếu có "Final Answer:": trả lời, dừng
    bóc "Action" và "Action Input"; không bóc được thì bỏ cuộc
    kết quả = chạy tool
    giấy nháp += chữ + "Observation: kết quả" + "Thought:"
```

Đây là chu trình **ReAct**: nghĩ (Thought), hành động (Action), quan sát (Observation).

## 4. Code

### Tự sinh mô tả tool

```python
def get_tool_descriptions(tools_dict):
    descriptions = []
    for tool_name, tool_function in tools_dict.items():
        # @traceable bọc hàm và thêm tham số config vào chữ ký; __wrapped__ lấy lại hàm gốc
        original_function = getattr(tool_function, "__wrapped__", tool_function)
        signature = inspect.signature(original_function)   # (product: str) -> float
        docstring = inspect.getdoc(tool_function) or ""
        descriptions.append(f"{tool_name}{signature} - {docstring}")
    return "\n".join(descriptions)
```

Kết quả:

```text
get_product_price(product: str) -> float - Look up the price of a product in the catalog.
apply_discount(price: float, discount_tier: str) -> float - Apply a discount tier to a price and return the final price.
Available tiers: bronze, silver, gold.
```

### Prompt

[react_prompt](3_raw_react_prompt.py#L57-L82) gồm bốn phần: luật chơi, danh sách tool, mẫu trả lời, câu hỏi.

- Đây là f-string, nên `{tool_descriptions}` và `{tool_names}` được điền ngay.
- `{{question}}` viết hai ngoặc để còn lại `{question}`, điền sau bằng `.format`.
- Prompt kết thúc bằng `Thought:` để LLM viết tiếp từ đó.

### Vòng lặp

```python
prompt = react_prompt.format(question=question)
scratchpad = ""                                    # giấy nháp: mọi việc đã làm

for iteration in range(1, MAX_ITERATIONS + 1):
    full_prompt = prompt + scratchpad              # LLM không nhớ, gửi lại tất cả

    response = ollama_chat_traced(
        model=MODEL,
        messages=[{"role": "user", "content": full_prompt}],   # luôn chỉ 1 tin nhắn
        options={"stop": ["\nObservation"], "temperature": 0},
    )
    output = response.message.content

    final_answer_match = re.search(r"Final Answer:\s*(.+)", output)
    if final_answer_match:
        return final_answer_match.group(1).strip()

    action_match = re.search(r"Action:\s*(.+)", output)
    action_input_match = re.search(r"Action Input:\s*(.+)", output)
    if not action_match or not action_input_match:
        break                                      # sai mẫu: bỏ cuộc

    tool_name = action_match.group(1).strip()
    tool_input_raw = action_input_match.group(1).strip()

    raw_args = [x.strip() for x in tool_input_raw.split(",")]
    # bỏ phần "price=" và dấu nháy nếu LLM viết kiểu key=value
    args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]

    if tool_name not in tools:
        observation = f"Error: Tool '{tool_name}' not found. Available tools: {list(tools.keys())}"
    else:
        observation = str(tools[tool_name](*args))  # tham số đều là chuỗi

    scratchpad += f"{output}\nObservation: {observation}\nThought:"
```

Vì tham số bóc ra đều là chuỗi, [apply_discount](3_raw_react_prompt.py#L27-L34) phải có thêm `price = float(price)`.

## 5. Kết quả chạy thử

Model `qwen3.5:4b` chạy bằng Ollama. Câu hỏi: `What is the price of a laptop after applying a gold discount?`

| Vòng | LLM viết | Kết quả |
|---|---|---|
| 1 | `Action: get_product_price` / `Action Input: laptop` | `1299.99` |
| 2 | `Action: apply_discount` / `Action Input: 1299.99, gold` | `1000.99` |
| 3 | `Final Answer: ...` | dừng |

> The price of a laptop after applying a gold discount is 1000.99.

## 6. Chỗ còn yếu (chưa sửa)

Các tình huống dưới đây được thử bằng cách giả lập câu trả lời của LLM:

| LLM viết | Chuyện xảy ra |
|---|---|
| Hỏi lại "dùng hạng nào?" mà không có `Final Answer:` (đúng như luật 4 yêu cầu) | Trả về `None`, câu hỏi lại bị mất |
| `Action Input: 1,299.99, gold` | Dừng vì `TypeError` (tách thành 3 tham số) |
| `Action Input: $1299.99, gold` | Dừng vì `ValueError` |
| `Action Input: discount_tier=gold, price=1299.99` | Dừng vì `ValueError`, do tên tham số bị bỏ, chỉ còn thứ tự |
| `Gold` viết hoa | Giảm 0%, không báo lỗi |
| `Laptop` viết hoa | Giá `0`, như thể đó là giá thật |
| Có cả `Action:` và `Final Answer:` | Nhận luôn câu trả lời, **tool không chạy**, số có thể là bịa |
| `Final Answer` nhiều dòng | Chỉ lấy dòng đầu |
| Tên tool kèm dấu `` ` `` | Báo "not found", LLM phải thử lại |

Ngoài ra:

- Khi bỏ cuộc vì sai mẫu, chương trình vẫn in `Max iterations reached`, dễ gây hiểu nhầm.
- Chú thích "LangChain @tool decorator" ([dòng 15](3_raw_react_prompt.py#L15)) và lời chào `(.bind_tools)` ([dòng 179](3_raw_react_prompt.py#L179)) là chữ còn sót: file này không dùng cả hai.

## So ba cách

| | File 1 (LangChain) | File 2 (Ollama function calling) | File 3 (ReAct thô) |
|---|---|---|---|
| Mô tả tool | `bind_tools` tự làm | JSON schema viết tay | chữ trong prompt |
| Đọc yêu cầu | `tool_calls` | `tool_calls` | regex |
| Lịch sử | `messages` | `messages` | một chuỗi `scratchpad` |
| Chống bịa kết quả | chỉ lấy phiếu đầu | chỉ lấy phiếu đầu | `stop` token |

File 3 cho thấy tool calling che đi việc gì: dạy mẫu, chặn đúng chỗ, và bóc chữ.
