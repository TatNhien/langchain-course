# RAG giải thích kiểu Feynman

Hãy tưởng tượng một thí sinh rất thông minh đi thi, nhưng chưa từng đọc tài liệu của bạn. Bạn cho thi mở sách, và cử một thủ thư chạy đi lấy đúng 3 trang liên quan đặt lên bàn. Toàn bộ bài này là như vậy. Tên chính thức: **RAG** (Retrieval-Augmented Generation, tức "tìm rồi mới trả lời").

| File | Việc | Chạy khi nào |
|---|---|---|
| [create_index.py](create_index.py) | Đóng một cái tủ thẻ rỗng | 1 lần |
| [ingestion.py](ingestion.py) | Cắt tài liệu thành thẻ, đánh tọa độ, cất vào tủ | 1 lần |
| [main.py](main.py) | Lấy 3 thẻ gần nhất, đưa cho Gemini trả lời | mỗi câu hỏi |

Bản có thanh trượt để kéo thử (chỉ bạn xem được): <https://claude.ai/artifact/CXfmsrjUCq64NKFnZMBKF7>

**Mục lục**

- [Từ cần biết trước](#từ-cần-biết-trước)
- [Bản đồ: hai giai đoạn, một cái tủ chung](#bản-đồ-hai-giai-đoạn-một-cái-tủ-chung)
- [Ví dụ đời thường: quán cà phê](#ví-dụ-đời-thường-trợ-lý-cho-nhân-viên-mới-ở-quán-cà-phê)
- [Thuật toán](#thuật-toán)
- [Thư viện dùng trong bài](#thư-viện-dùng-trong-bài)
- [create_index.py](#create_indexpy-đóng-tủ-thẻ)
- [ingestion.py](#ingestionpy-biến-bài-blog-thành-thẻ)
- [main.py](#mainpy-hỏi-và-trả-lời)
- [Đầu ra thật](#đầu-ra-thật)
- [Chỗ dễ vấp](#chỗ-dễ-vấp-thấy-được-khi-chạy-thử)
- [Tự kiểm tra](#tự-kiểm-tra)

## Từ cần biết trước

| Từ | Nghĩa |
|---|---|
| **LLM, Gemini** | Mô hình ngôn ngữ lớn, biết đọc và viết. Bài này dùng Gemini của Google. |
| **LangChain** | Thư viện Python có sẵn các miếng ghép (đọc file, cắt đoạn, gọi Gemini, gọi Pinecone) và cách nối chúng lại. |
| **Thẻ (chunk)** | Một đoạn tài liệu đã cắt nhỏ. LangChain đựng nó trong một `Document`, gồm `page_content` (phần chữ) và `metadata` (thông tin đi theo). |
| **Embedding, vector** | Dãy số làm "tọa độ ý nghĩa" của một đoạn chữ. Model embedding là cái máy tạo ra dãy số đó. |
| **Cosine** | Điểm cho biết hai vector cùng hướng tới mức nào. 1 là trùng hướng. |
| **Pinecone, index** | Pinecone là dịch vụ trên mạng để cất và tìm vector. Một index là một "cái tủ" trong đó. |
| **Retriever, k** | "Thủ thư" đi lấy thẻ. k là số thẻ mang về. |
| **Context, prompt** | Context là chữ của các thẻ lấy được. Prompt là "đề thi" gửi cho LLM, gồm context và câu hỏi. |
| **Ingestion** | Nạp tài liệu vào tủ: đọc, cắt, đổi thành vector, lưu lại. |

## Bản đồ: hai giai đoạn, một cái tủ chung

```mermaid
flowchart TB
    subgraph PREP["CHUẨN BỊ · chạy một lần"]
        CI["① create_index.py<br/>tạo tủ rỗng, chạy đầu tiên"]
        F["mediumblog1.txt"] -->|"② ingestion.py đọc: UnstructuredLoader"| D["1 Document<br/>(một khối chữ dài)"]
        D -->|"cắt: CharacterTextSplitter"| C["20 đoạn<br/>(nhắm cỡ 1000 ký tự)"]
    end
    subgraph QA["HỎI ĐÁP · mỗi câu hỏi (main.py)"]
        Q["#quot;Pinecone trong học máy là gì?#quot;"] -->|"cùng model embedding"| QV["1 vector gồm 768 số"]
        FD["format_docs: ghép thành context"] --> PR["prompt = context + câu hỏi"]
        PR --> G["Gemini đọc và trả lời<br/>gemini-flash-latest"]
    end
    P[("Pinecone index = tủ thẻ<br/>20 vector<br/>mỗi vector 768 số<br/>đo độ gần bằng cosine")]
    CI -...->|"tạo trước tiên"| P
    C -->|"đổi thành vector: Gemini embedding"| P
    QV -->|"retriever: tìm k = 3"| P
    P -->|"3 đoạn gần nghĩa nhất"| FD
    Q -->|"nguyên văn câu hỏi"| PR
```

Nhánh chuẩn bị làm một lần để cất tài liệu vào tủ, không model nào được huấn luyện thêm. Nhánh hỏi đáp chạy mỗi khi có câu hỏi. Hai nhánh gặp nhau ở Pinecone, và bắt buộc dùng cùng một model embedding.

Còn đây là hình ví von. Thí sinh không đọc cả thư viện, chỉ đọc đúng 3 thẻ mà thủ thư mang tới:

```text
  Bạn hỏi: "Pinecone trong học máy là gì?"
        │
        ▼
  THỦ THƯ (retriever) mở tủ, chọn 3 thẻ gần nghĩa nhất

   TỦ THẺ: 20 ngăn = 20 đoạn                    BÀN THI
  ┌─────┬─────┬─────┬─────┐
  │ #00 │ #01 │▐#02▌│ #03 │
  ├─────┼─────┼─────┼─────┤           ┌─────┐ ┌─────┐ ┌─────┐
  │ #04 │ #05 │ #06 │▐#07▌│   ────►   │ #08 │ │ #07 │ │ #02 │
  ├─────┼─────┼─────┼─────┤           └─────┘ └─────┘ └─────┘
  │▐#08▌│ #09 │ #10 │ #11 │       Gemini chỉ được dựa vào 3 thẻ này
  ├─────┼─────┼─────┼─────┤                         │
  │ #12 │ #13 │ #14 │ #15 │                         ▼
  ├─────┼─────┼─────┼─────┤               "Pinecone là một…"
  │ #16 │ #17 │ #18 │ #19 │
  └─────┴─────┴─────┴─────┘
```

Số # là thứ tự thẻ trong bài, đếm từ 0. Trên bàn xếp theo hạng: #08 giống câu hỏi nhất, rồi tới #07, #02.

## Ví dụ đời thường: trợ lý cho nhân viên mới ở quán cà phê

Quán có một cuốn sổ tay. Ta cắt nó thành 3 thẻ:

- **Thẻ A:** "Nghỉ phép: 2 ngày mỗi tháng, báo trước 3 ngày."
- **Thẻ B:** "Pha phin: 25 g cà phê, ủ 30 giây, nhỏ giọt 4 phút."
- **Thẻ C:** "Lương thợ pha chế trả ngày 5 hằng tháng, kèm phụ cấp tay nghề pha."

Làm sao máy biết câu "Mai em bận việc nhà, vắng một hôm được không?" gần thẻ A, dù không trùng chữ nào với thẻ đó? Nó đổi mỗi câu thành một **tọa độ theo ý nghĩa** (gọi là *embedding*). Dãy số làm tọa độ đó gọi là *vector*.

Để vẽ được, ta giả vờ mỗi vector chỉ có 2 số: "nói về nhân sự bao nhiêu" và "nói về pha chế bao nhiêu". Trong bài thật, code yêu cầu model trả 768 số, tức vector **768 chiều** (`output_dimensionality=768`, mặc định `gemini-embedding-2` trả 3072), và từng số không có tên rõ ràng như vậy.

Coi hai số đó là tọa độ một điểm trên giấy, rồi kẻ mũi tên từ gốc tọa độ (0,0) tới điểm ấy. Đo độ gần bằng **góc giữa hai mũi tên**: càng cùng hướng thì cosine càng gần 1. Cosine không quan tâm mũi tên dài hay ngắn, nên ta chỉ cần ghi góc của từng mũi tên (đo từ trục nhân sự) lên một thước đo góc từ 0° đến 90°. Với thẻ A = (9,2), B = (1,9), C = (7,5) và câu xin nghỉ q = (8,3):

```text
             câu hỏi
                ▼
          A     q         C                               B
         13°   21°       36°                             84°
  ├───────●─────♦─────────●───────────────────────────────●───┤
  0°                 30°                 60°                90°
  thuần nhân sự                                   thuần pha chế
```

Câu hỏi nằm sát thẻ A nhất (lệch 8°), rồi tới C (15°), còn B ở tận đầu kia (63°).

Đổi câu hỏi thì điểm số đổi theo, và thủ thư có thể chọn thẻ khác. Bảng dưới ghi cosine và góc lệch. Ví dụ chỉ có 3 thẻ nên ta lấy k = 2 (lấy 3 là lấy hết), còn bài thật dùng k = 3:

| Câu hỏi | Tọa độ (giả định) | A nghỉ phép | B pha phin | C lương | Lấy |
|---|---|---|---|---|---|
| "Mai em bận việc nhà, vắng một hôm được không?" | (8,3) | **0.990** (8°) | 0.452 (63°) | **0.966** (15°) | A, C |
| "Khi nào có lương?" | (5,4) | **0.898** (26°) | 0.707 (45°) | **0.999** (3°) | C, A |
| "Pha phin thế nào?" | (2,9) | 0.424 (65°) | **0.994** (6°) | **0.744** (42°) | B, C |

Trên trang có thanh trượt, ba nút đặt sẵn dùng góc 21°, 38°, 80° chứ không đúng ba tọa độ này, nên số ở đó hơi khác. Thẻ được chọn vẫn như nhau.

Tính tay thử một ô. Cosine = nhân từng cặp số cùng vị trí rồi cộng lại (gọi là tích vô hướng, viết a·b), chia cho tích hai độ dài mũi tên (viết |a|×|b|). Độ dài là căn bậc hai của tổng bình phương. Với câu xin nghỉ q = (8,3) và thẻ A = (9,2):

```text
cos(q, A) = (8×9 + 3×2) / (√(8²+3²) × √(9²+2²))
          =  78         / (8.54     × 9.22)
          =  0.99
```

Hai thẻ được chọn (A và C) được dán vào đề thi cùng câu hỏi. Mô hình chat đọc và trả lời, ví dụ: "Theo sổ tay, bạn được nghỉ 2 ngày mỗi tháng nhưng phải báo trước 3 ngày, nên xin nghỉ ngay ngày mai là chưa đúng quy định." Thẻ C lọt vào vì cùng chủ đề nhân sự dù không cần. Đó là cái giá của việc lấy top-k cố định, và mô hình chat phải tự bỏ qua phần thừa. (Câu trả lời này là ví dụ minh họa.)

## Thuật toán

Đây là **mã giả**: viết bằng tên tiếng Việt cho dễ đọc, không chạy được. Code thật nằm ở các mục sau.

```text
# GIAI ĐOẠN 1: chuẩn bị (một lần)
tủ = tạo_index(số_chiều=768, thước_đo="cosine")   # create_index.py
văn_bản = đọc("mediumblog1.txt")                    # ingestion.py
các_đoạn = cắt(văn_bản, tại="dòng trống", cỡ≈1000)
for đoạn in các_đoạn:
    tủ.ghi(vector=embed(đoạn), kèm_theo=đoạn)

# GIAI ĐOẠN 2: trả lời (mỗi câu hỏi)
q = embed(câu_hỏi)                                  # main.py
top3 = tủ.tìm(q, k=3)              # 3 vector có cosine với q lớn nhất
context = nối(top3, bằng="\n\n")
prompt = điền_mẫu(context, câu_hỏi)
trả_lời = LLM(prompt)
```

**Ba ý cần nắm**

1. **Embedding** là tọa độ GPS của ý nghĩa, còn model embedding (`gemini-embedding-2`) là cái máy đo ra tọa độ đó. Hai câu cùng ý được đặt ở hai điểm gần nhau, kể cả khác ngôn ngữ.
2. **Cosine** = (a·b) / (|a|×|b|). Nó chỉ quan tâm hướng của mũi tên. Vector mà model này trả về trong lần chạy thử có độ dài đúng bằng 1, nên cosine ở đây chính là tích vô hướng a·b. Khi mọi vector đều dài 1, hai điểm càng gần nhau thì hai mũi tên càng lệch ít góc, nên "gần" (như trên GPS) và "cùng hướng" là một.
3. **Tìm láng giềng gần nhất**: chọn k điểm trong tủ gần điểm câu hỏi nhất. Khi tủ có hàng triệu vector, cơ sở dữ liệu dùng cách tìm gần đúng để khỏi so với từng cái. Với 20 thẻ thì so hết từng cái cũng chẳng tốn gì.

> **Nói kiểu Feynman:** Máy không "hiểu" câu hỏi rồi đi lục sách. Nó chỉ đo xem mũi tên của thẻ nào gần trùng hướng với mũi tên câu hỏi nhất, rồi đưa những thẻ đó cho một người đọc giỏi.

## Thư viện dùng trong bài

Khai báo trong [pyproject.toml](pyproject.toml).

| Gói | Dùng ở | Việc |
|---|---|---|
| `pinecone` | create_index | Tạo và xóa index. |
| `langchain-unstructured`, `unstructured` | ingestion | Đọc file thành Document. |
| `en-core-web-sm` | ingestion (ngầm) | Model spaCy mà unstructured dùng để đoán đoạn nào là tiêu đề. |
| `langchain-text-splitters` | ingestion | Cắt đoạn. |
| `langchain-google-genai` | ingestion, main | Embedding và chat của Gemini. |
| `langchain-pinecone` | ingestion, main | Ghi và tìm trong Pinecone. |
| `langchain-core` (đi cùng `langchain`) | main | Prompt, tin nhắn, parser, toán tử `\|`. |
| `python-dotenv` | cả 3 file | Nạp `.env`. |

Các gói còn lại (`langchain-community`, `langchain-groq`, `langchain-ollama`, `black`, `isort`) bài này không gọi tới.

Code trong các phần dưới đã lược bớt ghi chú và docstring cho gọn. Bấm link để mở đúng dòng trong file.

## create_index.py: đóng tủ thẻ

### Lấy chìa khóa và mở cửa Pinecone

Xem trong code: [create_index.py, dòng 1–10](create_index.py#L1)

```python
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

if __name__ == "__main__":
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index_name = os.environ["INDEX_NAME"]
```

- **Vào:** file `.env` chứa khóa API và tên index.
- **Hàm, thư viện:** `load_dotenv` (python-dotenv), `os.environ`, lớp `Pinecone` (SDK pinecone).
- **Ra:** `pc` là đối tượng điều khiển tài khoản Pinecone, `index_name` là chuỗi.

> **Ví von:** `.env` là hộp đựng chìa khóa cất riêng, không đưa lên Git. `load_dotenv()` lấy chìa ra móc vào thắt lưng. `pc` là người quản kho đã nhận chìa của bạn.

### Đập tủ cũ nếu trùng tên

Xem trong code: [create_index.py, dòng 12–14](create_index.py#L12)

```python
if pc.has_index(index_name):
    print(f"Index '{index_name}' found, deleting...")
    pc.delete_index(index_name)
```

- **Vào:** tên index.
- **Hàm, thư viện:** `has_index` trả True/False, `delete_index` xóa.
- **Ra:** không còn index cũ, **kể cả toàn bộ dữ liệu trong đó**.

> **Ví von:** trước khi đóng tủ mới trùng số hiệu, ta đem cả tủ cũ lẫn thẻ bên trong ra bãi rác. Không có nút hoàn tác.

### Đóng tủ mới

Xem trong code: [create_index.py, dòng 24–31](create_index.py#L24)

```python
pc.create_index(
    name=index_name,
    vector_type="dense",
    dimension=768,
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
)
print(f"Index '{index_name}' created")
```

| Tham số | Nghĩa | Ví von |
|---|---|---|
| `vector_type="dense"` | Vector đặc: gần như mọi số đều khác 0. | Mỗi thẻ được chấm điểm trên tất cả các tiêu chí. |
| `dimension=768` | Mỗi vector phải có đúng 768 số. | Ổ cắm 768 chân. Phích khác số chân thì không vừa. |
| `metric="cosine"` | Đo độ giống bằng góc. | Luật "gần" của tủ: cùng hướng là gần. |
| `ServerlessSpec` | Pinecone tự lo máy chủ, đặt ở AWS vùng us-east-1. | Thuê kho theo nhu cầu, không phải tự xây. |

- **Vào:** tên, số chiều, thước đo, nơi đặt.
- **Ra:** một index rỗng. Chưa có vector nào.

Nếu đọc tài liệu Pinecone mới, bạn sẽ thấy cách tạo này bị gọi là "legacy". Với SDK 8.1.3 nó vẫn chạy bình thường.

## ingestion.py: biến bài blog thành thẻ

> **Trước khi chạy:** nếu tủ đã có dữ liệu thì đừng chạy lại (mỗi đoạn sẽ thành hai bản), và đừng chạy trong Git Bash. Xem [Hai điều đừng làm](#hai-điều-đừng-làm).

### Đọc file

Xem trong code: [ingestion.py, dòng 20–27](ingestion.py#L20)

```python
loader = UnstructuredLoader(
    file_path="mediumblog1.txt",
    chunking_strategy="basic",
    max_characters=1000000,
)
document = loader.load()
```

- **Vào:** [mediumblog1.txt](mediumblog1.txt), một bài Medium về vector database (16.687 byte), chép cả menu và phần "bài đề xuất" của trang web.
- **Hàm, thư viện:** `UnstructuredLoader` (langchain-unstructured) tách file thành các phần tử (tiêu đề, đoạn văn…). `chunking_strategy="basic"` bảo nó gộp các mẩu liền nhau thành khối (bỏ đi thì mỗi mẩu ra một Document riêng). Tên là "chunking", nhưng với trần 1 triệu ký tự thì ở đây nó chỉ gộp, chưa cắt.
- **Ra:** danh sách chỉ có 1 `Document`: `page_content` dài 16.167 ký tự, kèm `metadata` (tên file, ngày sửa…).

> **Ví von:** một người nhặt từng mẩu trên trang giấy, dán nhãn "tiêu đề", "đoạn văn", rồi dán tất cả lại thành một cuộn giấy dài. `max_characters` đặt 1 triệu để cuộn không bị đứt giữa chừng. Việc cắt để bước sau.

Trong lúc nhặt, các dòng liền nhau (không có dòng trống) thường bị gom thành một mẩu và xuống dòng biến thành dấu cách (trừ cụm toàn dòng rất ngắn, như menu "Search", "Write"). Nhớ điểm này, nó gây ra [lỗi cắt](#câu-định-nghĩa-bị-cắt-dính-sang-đoạn-bên-cạnh) ở phần sau.

### Cắt thành đoạn nhỏ (chunking)

Xem trong code: [ingestion.py, dòng 37–39](ingestion.py#L37)

```python
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
texts = text_splitter.split_documents(document)
print(f"created {len(texts)} chunks")
```

- **Vào:** Document dài.
- **Hàm, thư viện:** `CharacterTextSplitter` (langchain-text-splitters) tách ở dòng trống, rồi gom các mảnh liền nhau cho tới khi gần 1000 ký tự.
- **Ra:** `texts` gồm 20 Document nhỏ (dài 52 đến 1180 ký tự), metadata chép nguyên từ Document cha.

> **Ví von:** cuộn giấy có sẵn nếp gấp ở các dòng trống. Xé rời ở mọi nếp gấp, rồi dán lần lượt các mảnh liền nhau lên một tấm thẻ. Nếu dán thêm mảnh kế tiếp sẽ làm thẻ vượt 1000 ký tự thì dừng, lấy thẻ mới. Mảnh nào tự nó đã dài hơn 1000 ký tự thì nằm một mình trên một thẻ quá cỡ. `chunk_overlap=0`: thẻ sau không chép lại mảnh nào của thẻ trước.

Khi chạy, bạn sẽ thấy cảnh báo `Created a chunk of size 1180, which is longer than the specified 1000` (và một cái cho 1058). Đó là hai mảnh dài mà bên trong không có nếp gấp nào để xé nhỏ thêm. Không phải lỗi.

### Chuẩn bị máy đổi chữ thành tọa độ

Xem trong code: [ingestion.py, dòng 47–49](ingestion.py#L47)

```python
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2", output_dimensionality=768
)
```

- **Vào:** khóa Google trong biến môi trường.
- **Hàm, thư viện:** `GoogleGenerativeAIEmbeddings` (langchain-google-genai).
- **Ra:** một đối tượng biết đổi chữ thành 768 số. Chưa gọi API ở dòng này.

> **Ví von:** mua máy định vị GPS cho ý nghĩa nhưng chưa bật. Khi đưa chữ vào, nó mới trả về một tọa độ gồm 768 số.

### Đổi thành vector và cất vào tủ

Xem trong code: [ingestion.py, dòng 52–54](ingestion.py#L52)

```python
PineconeVectorStore.from_documents(
    texts, embeddings, index_name=os.environ["INDEX_NAME"]
)
```

- **Vào:** 20 đoạn, máy embedding, tên index.
- **Hàm, thư viện:** `from_documents` (langchain-pinecone) gọi Gemini lấy vector cho từng đoạn, rồi ghi (upsert) lên Pinecone.
- **Ra:** 20 bản ghi trên Pinecone, mỗi bản ghi gồm `id` ngẫu nhiên, vector 768 số, và metadata có cả chữ gốc ở khóa `text`.

> **Ví von:** thủ thư ghi tọa độ lên lưng từng thẻ rồi xếp vào tủ. Mặt trước vẫn giữ nguyên chữ gốc, để lúc lấy ra còn đọc được. Tọa độ chỉ để tìm thẻ, còn chữ để đọc thì lấy từ bản gốc đi kèm.

LangChain gửi mỗi đoạn thành một mục riêng nên 20 đoạn ra 20 vector. Nếu bạn tự gọi SDK `google-genai` với một danh sách chuỗi, `gemini-embedding-2` sẽ gộp tất cả thành 1 vector. Vừa ghi xong, Pinecone có thể cần vài giây mới tìm thấy dữ liệu mới.

## main.py: hỏi và trả lời

`main.py` trả lời cùng một câu hỏi theo 3 cách để bạn so sánh: **cách 0** hỏi thẳng Gemini (không RAG), **cách 1** làm RAG bằng code viết tay từng bước, **cách 2** cũng RAG đó nhưng nối bằng LCEL.

### Các món đồ nghề (import)

Xem trong code: [main.py, dòng 21–30](main.py#L21)

| Tên | Thư viện | Làm gì | Ví von |
|---|---|---|---|
| `os` | Python chuẩn | Đọc biến môi trường | Với tay lấy chìa ở thắt lưng |
| `load_dotenv` | python-dotenv | Nạp file .env | Móc chìa vào thắt lưng |
| `ChatPromptTemplate` | langchain-core | Mẫu prompt có chỗ trống | Đề thi in sẵn, chừa ô điền |
| `HumanMessage` | langchain-core | Tin nhắn của người dùng | Phong bì ghi "người hỏi gửi" |
| `GoogleGenerativeAIEmbeddings` | langchain-google-genai | Chữ → vector | Máy định vị ý nghĩa |
| `ChatGoogleGenerativeAI` | langchain-google-genai | Gọi Gemini để viết câu trả lời | Thí sinh |
| `PineconeVectorStore` | langchain-pinecone | Lưu và tìm vector | Tủ thẻ có thủ thư |
| `itemgetter` | Python `operator` | Lấy giá trị của một khóa trong dict | Cái kẹp gắp đúng tờ "question" |
| `StrOutputParser` | langchain-core | AIMessage → chuỗi | Bóc phong bì, lấy lá thư |
| `RunnablePassthrough` | langchain-core | Cho dữ liệu đi qua, gắn thêm khóa | Trạm dán thêm nhãn trên băng chuyền |

### Bày đồ nghề ra bàn

Xem trong code: [main.py, dòng 33–53](main.py#L33)

```python
load_dotenv()
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2", output_dimensionality=768
)
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")
vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
```

- **Vào:** khóa API, tên index, tên model.
- **Ra:** `embeddings`, `llm`, `vectorstore`, `retriever`. Đây mới là dựng sẵn công cụ, chưa hỏi gì (riêng `PineconeVectorStore` đã gọi Pinecone một lần để tìm địa chỉ index).
- **Điểm phải khớp:** model embedding và 768 chiều phải giống lúc nạp. Khác đi thì tọa độ thuộc "hai bản đồ" khác nhau.

> **Ví von:** `search_kwargs={"k": 3}` là lời dặn thủ thư: "Mỗi lần tôi hỏi, mang tối đa 3 thẻ gần nhất."

Đừng viết tắt thành `as_retriever(k=3)`. Nó không báo lỗi nhưng `k` bị bỏ qua, bạn sẽ nhận 4 thẻ theo mặc định.

### Đề thi in sẵn: prompt_template

Xem trong code: [main.py, dòng 56–64](main.py#L56)

```python
prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:"""
)
```

- **Vào:** hai biến `context` và `question`.
- **Hàm, thư viện:** `ChatPromptTemplate.from_template` tạo mẫu gồm một tin nhắn của người dùng.
- **Ra:** khi điền xong là một `ChatPromptValue`, tức cái hộp đựng danh sách tin nhắn gửi cho Gemini (ở cách 1, `format_messages` trả thẳng danh sách).

> **Ví von:** câu "based only on the following context" là nội quy phòng thi: chỉ được dùng tài liệu trên bàn. Nhờ vậy bớt bịa, nhưng không phải chắc chắn hết bịa.

### Ghim 3 thẻ thành một tập: format_docs

Xem trong code: [main.py, dòng 67–74](main.py#L67)

```python
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
```

- **Vào:** `[Document(page_content="Pinecone is…"), Document(page_content="Weaviate can…"), Document(page_content="Embeddings can…")]`
- **Hàm:** `str.join` của Python, cách nhau một dòng trống.
- **Ra:** một chuỗi duy nhất `"Pinecone is…\n\nWeaviate can…\n\nEmbeddings can…"`. Metadata bị bỏ lại.

### Cách 1: làm tay từng bước

Xem trong code: [main.py, dòng 78–113](main.py#L78)

```python
def retrieval_chain_without_lcel(query: str):
    docs = retriever.invoke(query)            # 1. tìm
    context = format_docs(docs)               # 2. ghép
    messages = prompt_template.format_messages(
        context=context, question=query)      # 3. điền đề
    response = llm.invoke(messages)           # 4. hỏi Gemini
    return response.text                      # 5. lấy chữ
```

| Bước | Vào | Ra |
|---|---|---|
| 1. `retriever.invoke` | chuỗi câu hỏi | list tối đa 3 `Document` (bên trong: embed câu hỏi, rồi query Pinecone) |
| 2. `format_docs` | list Document | chuỗi context |
| 3. `format_messages` | context, question | `[HumanMessage(...)]` |
| 4. `llm.invoke` | list tin nhắn | `AIMessage` (chữ trả lời và thông tin kèm theo như số token) |
| 5. `.text` | AIMessage | chuỗi thuần |

Vì sao phải là `.text`? Với model đang dùng, `response.content` không phải chuỗi mà là một danh sách các khối, thường kèm một đoạn mã dài (chữ ký nội bộ của model, bỏ qua được). Mình đã gọi thử và nhận đúng kiểu list này. `.text` gom lại đúng phần chữ, và `StrOutputParser` ở cách 2 cũng làm việc đó.

> **Ví von:** nấu ăn kiểu tự tay: đi chợ, sơ chế, cho vào nồi, nấu, múc ra bát. Dễ nhìn thấy từng bước, nhưng muốn "vừa nấu vừa bưng" (streaming) thì phải tự lo.

### Cách 2: lắp thành dây chuyền bằng LCEL

Xem trong code: [main.py, dòng 115–143](main.py#L115)

LCEL (LangChain Expression Language) là cách LangChain cho nối các bước bằng dấu `|`. Kết quả nối được gọi là *chain* (dây chuyền). *Runnable* là món đồ có nút `.invoke()` và nối được bằng `|`.

```python
def create_retrieval_chain_with_lcel():
    return (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
```

Dấu `|` nghĩa là "đầu ra bên trái là đầu vào bên phải". LangChain dạy cho dấu này làm vậy với các đối tượng `Runnable` của nó. Hàm thường như `format_docs` hay `itemgetter` được tự động bọc thành Runnable.

```mermaid
flowchart LR
    IN["{question}<br/>dict đầu vào"] -->|"giữ nguyên question (passthrough)"| OUT["{question, context}"]
    IN --> IG["itemgetter"]
    IG -->|"chuỗi câu hỏi"| R["retriever"]
    R -->|"3 Document"| FD["format_docs"]
    FD -->|"context"| OUT
```

`assign` không vứt dữ liệu cũ. Nó chạy nhánh phụ rồi gắn kết quả thành khóa `context` mới. Dữ liệu đổi hình qua từng trạm như sau:

```text
{"question": "Pinecone trong học máy là gì?"}  ◄ vào chain
   │  RunnablePassthrough.assign(context=...)
   ▼
{"question": "…",
 "context": "Pinecone is…\n\nWeaviate can…\n\nEmbeddings can…"}
   │  | prompt_template
   ▼
ChatPromptValue([HumanMessage("Answer…")])     ◄ đề đã điền
   │  | llm
   ▼
AIMessage(...)                                 ◄ còn trong phong bì
   │  | StrOutputParser()
   ▼
"Pinecone là một cơ sở dữ liệu vector…"        ◄ ra khỏi chain
```

- **Vào khi gọi:** `chain.invoke({"question": query})`. Bắt buộc là dict, đưa thẳng chuỗi vào sẽ báo `ValueError`. Cách 1 thì nhận thẳng chuỗi.
- **Ra:** một chuỗi câu trả lời.
- **Được tặng kèm:** `.stream()` (tìm tài liệu xong rồi nhả chữ từng mảnh), `.ainvoke()` (chạy bất đồng bộ, không đứng chờ), `.batch()` (đưa nhiều câu hỏi một lượt).

> **Ví von:** dây chuyền nhà máy: lắp xong các trạm thì dây chuyền vẫn đứng yên. Chỉ khi đặt nguyên liệu vào (`.invoke`) nó mới chạy. Hàm `create_retrieval_chain_with_lcel()` chỉ lắp dây chuyền.

### Chạy thử ba cách

Xem trong code: [main.py, dòng 145–199](main.py#L145). Đoạn dưới đã rút gọn.

```python
def main():
    print("Hello from langchain-course!")

if __name__ == "__main__":
    main()
    query = "Pinecone trong học máy là gì?"

    result_raw = llm.invoke([HumanMessage(content=query)])   # Cách 0: không RAG
    print(result_raw.text)

    print(retrieval_chain_without_lcel(query))                # Cách 1

    chain_with_lcel = create_retrieval_chain_with_lcel()      # Cách 2
    print(chain_with_lcel.invoke({"question": query}))
```

- **Vào:** một câu hỏi tiếng Việt. Tài liệu trong tủ là tiếng Anh, embedding vẫn nối được hai thứ tiếng.
- **Ra:** ba câu trả lời in ra màn hình để so sánh.
- **Lưu ý:** `if __name__ == "__main__"` nghĩa là phần chạy thử chỉ chạy khi bạn chạy thẳng file này (`uv run main.py`), không chạy khi file khác import nó.

> **Ví von:** cho ba thí sinh làm cùng một câu. Người thứ nhất thi đóng sách. Hai người còn lại thi mở sách với đúng 3 trang, chỉ khác cách viết code: làm tay hay lắp dây chuyền.

## Đầu ra thật

Số liệu dưới đây đo trên đúng index của bạn. Câu hỏi biến thành 768 số, sáu số đầu là `-0.027, -0.001, 0.013, 0.040, 0.016, -0.005`. Nhìn riêng từng số không có ý nghĩa gì, chỉ cả bộ mới là "địa chỉ".

### Thủ thư chấm điểm 8 thẻ đứng đầu

`main.py` không in điểm số. Muốn tự xem, lưu đoạn dưới thành `diem.py` cạnh `main.py` rồi gõ `uv run diem.py`. Lệnh này gọi Gemini một lần để embed câu hỏi và chỉ đọc Pinecone, không ghi gì.

```python
from main import vectorstore  # import main.py chỉ dựng công cụ, không chạy 3 cách

q = "Pinecone trong học máy là gì?"
for doc, score in vectorstore.similarity_search_with_score(q, k=8):
    print(round(score, 3), doc.page_content[:60].replace("\n", " "))
```

Ba dòng đầu được đưa vào prompt (k = 3).

| Hạng | Đoạn nói về | Cosine | Đoạn bắt đầu thế nào |
|---|---|---|---|
| **1** | **Tính năng của Pinecone (thẻ #08)** | 0.774&nbsp;`███████████████▌` | Pinecone is designed to be fast and scalable… |
| **2** | **Weaviate + định nghĩa Pinecone (thẻ #07)** | 0.737&nbsp;`██████████████▌` | Weaviate can store and search vectors… |
| **3** | **Embedding và vector DB là gì (thẻ #02)** | 0.718&nbsp;`██████████████▌` | Embeddings can be used for a variety of tasks… |
| 4 | Vì sao LLM cần vector DB | 0.713&nbsp;`██████████████▌` | The importance of vector databases in LLM projects… |
| 5 | Menu trang web và mở bài | 0.692&nbsp;`██████████████` | Search Write Emarco Vector Database: What is it… |
| 6 | Vector và embedding là gì | 0.689&nbsp;`██████████████` | source For example, a vector representing an image… |
| 7 | Danh sách DB và Weaviate | 0.679&nbsp;`█████████████▌` | Weaviate Pinecone Chroma DB Qdrant Milvus Here's an overview… |
| 8 | Qdrant và Milvus | 0.669&nbsp;`█████████████▌` | Qdrant offers support for disk-stored collections… |

### Giống nghĩa khác với giống chữ

Cosine giữa câu "Pinecone trong học máy là gì?" và 4 câu thử:

| Câu thử | Cosine |
|---|---|
| Pinecone is a fully managed cloud-based vector database. | 0.800&nbsp;`████████████████` |
| Cơ sở dữ liệu vector lưu embedding để tìm các mục giống nhau. | 0.754&nbsp;`███████████████` |
| A pine cone is the seed-bearing part of a pine tree. | 0.605&nbsp;`████████████` |
| Giá vàng hôm nay tăng mạnh. | 0.434&nbsp;`████████▌` |

Câu tiếng Việt không có chữ "Pinecone" (0.754) vẫn đứng cao hơn hẳn câu về quả thông "pine cone" (0.605).

### Ba câu trả lời của main.py

**Cách 0: hỏi thẳng, không RAG**

> Trong học máy (Machine Learning) và Trí tuệ nhân tạo (AI), Pinecone là một Cơ sở dữ liệu Vector (Vector Database) dựa trên nền tảng đám mây (cloud-native), được thiết kế chuyên biệt để lưu trữ, quản lý và tìm kiếm các vector embeddings với quy mô lớn và tốc độ cực nhanh. […]

Câu trả lời dài, có cả những ý bài blog không hề nhắc: thuật toán ANN (tìm láng giềng gần đúng, không phải mạng nơ-ron), ví dụ Spotify và Netflix, nhận diện khuôn mặt. Nghe hợp lý, nhưng bạn không biết nó lấy từ đâu.

**Cách 1: RAG làm tay**

> Dựa trên ngữ cảnh được cung cấp, trong học máy (ML), Pinecone là một cơ sở dữ liệu vector hoàn toàn được quản lý dựa trên nền tảng đám mây (fully managed cloud-based vector database), được thiết kế để giúp các doanh nghiệp và tổ chức dễ dàng xây dựng và triển khai các ứng dụng ML quy mô lớn. […]

**Cách 2: RAG bằng LCEL**

> Dựa trên ngữ cảnh được cung cấp, Pinecone trong học máy (ML) là một cơ sở dữ liệu vector trên nền tảng đám mây được quản lý hoàn toàn (fully managed cloud-based vector database). Nó được thiết kế nhằm giúp các doanh nghiệp và tổ chức dễ dàng xây dựng, triển khai các ứng dụng học máy quy mô lớn. […]

Phần […] của cách 1 và cách 2 đều là 7 gạch đầu dòng về tính năng của Pinecone (quy mô, tốc độ, độ trễ, hạ tầng, API, cập nhật thời gian thực, bảo mật và giám sát), phần lớn lấy từ thẻ hạng 1. Phần […] của cách 0 thì dài hơn và khác hẳn: lý do cần Pinecone, 4 tính năng, 4 ứng dụng và phần tóm tắt. Hai cách RAG lấy cùng dữ liệu nên nói cùng ý. Câu chữ khác nhau vì mỗi lần sinh chữ, mô hình chọn từ hơi khác.

### Lần theo dấu vết: câu trả lời từ đâu ra

**Trong tủ** (đuôi thẻ hạng 2):

> Pinecone is a fully managed cloud-based vector database that is designed to make it easy for businesses and organizations to build and deploy large-scale ML applications.

**Gemini viết ra** (cách 1):

> Pinecone là một cơ sở dữ liệu vector hoàn toàn được quản lý dựa trên nền tảng đám mây […] được thiết kế để giúp các doanh nghiệp và tổ chức dễ dàng xây dựng và triển khai các ứng dụng ML quy mô lớn.

Đó là giá trị của RAG: câu trả lời kiểm chứng được. Với một thứ nổi tiếng như Pinecone, Gemini vốn đã biết. Với sổ tay quán cà phê hay tài liệu nội bộ công ty, nó không thể biết. RAG đưa kiến thức đó vào đề thi (prompt) mỗi lần hỏi, không phải dạy lại model.

## Chỗ dễ vấp, thấy được khi chạy thử

### Câu định nghĩa bị cắt dính sang đoạn bên cạnh

Đáp án đúng cho câu hỏi là câu định nghĩa Pinecone. Nhưng trong file, tiêu đề "Pinecone" chỉ cách danh sách Weaviate một lần xuống dòng, không có dòng trống. `Unstructured` gom các dòng liền nhau thành một mẩu, nên ở đó không có nếp gấp để xé. Câu định nghĩa nằm ở đuôi thẻ nói về Weaviate:

> **Thẻ #07, hạng 2** (cosine 0.737)
>
> Weaviate can store and search vectors from various data modalities… Weaviate provides a user-friendly interface for managing vectors and performing searches. **Pinecone Pinecone is a fully managed cloud-based vector database that is designed to make it easy for businesses and organizations to build and deploy large-scale ML applications. Some Pinecone Features:**

Chữ "Pinecone Pinecone" không phải gõ nhầm: chữ đầu là dòng tiêu đề, bị dán liền vào câu ngay sau nó.

✂ - - - - - - - - - chỗ xé, ngay sau chữ "Features:" - - - - - - - - -

> **Thẻ #08, hạng 1** (cosine 0.774)
>
> Pinecone is designed to be fast and scalable… monitored using Datadog Chroma DB Chroma DB is an open-source vector store…

Lần này vẫn ổn vì k = 3 lấy được cả hai. Nếu đặt `k=1`, mô hình sẽ không thấy câu định nghĩa. Mình đã thử trên chính file này: thêm `chunk_overlap=200` hay đổi sang `RecursiveCharacterTextSplitter` đều **không** đưa được câu định nghĩa về cùng thẻ với danh sách tính năng. Cách hiệu quả là tự tách văn bản gốc theo các dòng tiêu đề (Unstructured không nhận ra dòng "Pinecone" là tiêu đề), rồi cắt từng mục với `chunk_size=1200`. Giữ `chunk_size=1000` thì mục Pinecone vẫn bị cắt rời.

### Hai điều đừng làm

> **Đừng chạy ingestion.py trong Git Bash.** Trên máy này, Git Bash đưa vào PATH một thư mục của Git có chứa `msys-magic-1.dll`. Thư viện libmagic (`unstructured` dùng nó để đoán loại file) nạp nhầm DLL đó. Thử bước đọc file 16 lần trong Git Bash: 11 lần treo cứng, 5 lần tự thoát mà không báo lỗi Python. Một lần treo hơn 8 phút. Từ PowerShell thì đọc và cắt xong trong khoảng 6 giây.

> **Đừng chạy lại ingestion.py khi tủ đã có dữ liệu.** Mỗi lần nạp, từng đoạn nhận một id ngẫu nhiên mới. Chạy hai lần là mỗi đoạn có hai bản, và top 3 bị bản trùng chiếm chỗ: thẻ hạng 1 xuất hiện hai lần, thẻ hạng 3 bị đẩy ra ngoài. Muốn nạp lại thì chạy `create_index.py` trước (nó xóa sạch index cũ).

### Những điểm nhỏ khác

- **Rác cũng được nạp.** 4 trong 20 thẻ chỉ là danh sách "bài đề xuất" cuối trang (Microservice, NGINX…), thẻ đầu tiên thì mở bằng menu "Search, Write". Hỏi về NGINX, thủ thư sẽ hăm hở mang đống rác đó ra. Nên làm sạch trước khi nạp.
- **Metadata phình to.** Mỗi bản ghi mang khoảng 13,7 KB metadata cho khoảng 1 KB chữ, vì khóa `orig_elements` chứa bản nén của **cả file**. Pinecone giới hạn 40 KB mỗi bản ghi, nên tài liệu lớn gấp khoảng 3 đến 4 lần bài này sẽ bị từ chối khi ghi. Sửa: thêm `include_orig_elements=False` vào `UnstructuredLoader`.
- **Model đang dùng bỏ qua "loại tác vụ".** Thư viện gửi `task_type` (câu hỏi hay tài liệu), nhưng `gemini-embedding-2` không hỗ trợ tham số này. Google khuyên viết thẳng vào chữ: `task: search result | query: …` cho câu hỏi, `title: none | text: …` cho tài liệu. Code chưa làm nên kết quả tìm có thể kém hơn mức model đạt được. Muốn thêm thì phải nạp lại.
- **"latest" đổi theo thời gian.** `gemini-flash-latest` là bí danh: một tên gọi trỏ tới bản Flash mới nhất (lúc chạy thử là `gemini-3.8-flash`). Một hệ quả: `temperature` (núm chỉnh độ ngẫu nhiên khi model chọn chữ) vẫn bị thư viện gửi đi với giá trị 0.7, vì thư viện đoán đời model qua con số trong tên mà bí danh này không có số. `gemini-3.8-flash` đang bỏ qua tham số đó, nhưng Google báo các bản sau có thể từ chối nó. Cách phòng: ghim tên model cụ thể hoặc đặt `temperature=None`.
- **.env không đè biến có sẵn.** Nếu Windows đã có sẵn `GOOGLE_API_KEY`, khóa đó thắng khóa trong `.env` mà không báo gì.
- **Dòng lạ khi nạp dữ liệu.** Banner "Thank you for using Unstructured", "libmagic is unavailable" và "Created a chunk of size…" không phải lỗi. `unstructured` cũng mặc định gửi thống kê sử dụng (không gửi nội dung file), tắt bằng biến `DO_NOT_TRACK=true`.
- **Dọn dẹp nhỏ.** Cuối `create_index.py` còn sót một câu trả lời chat ("Nếu ý bạn là…") và số dòng "ingestion.py:40" đã cũ. Docstring trong `main.py` ghi prompt trả "danh sách message", thật ra trong chain nó trả `ChatPromptValue` (hộp đựng danh sách đó).

## Tự kiểm tra

Feynman: nếu bạn giải thích lại được bằng lời đơn giản thì bạn đã hiểu. Tự trả lời trước, rồi bấm vào câu hỏi để xem đáp án.

<details>
<summary><b>Vì sao không đưa cả file vào prompt?</b></summary>

Với 16 KB thì vẫn được. Với cả nghìn tài liệu thì đề thi dài quá, tốn tiền, chậm và loãng. Nên chỉ mang đúng vài trang.

</details>

<details>
<summary><b>Đổi sang model embedding khác ở main.py mà không nạp lại thì sao?</b></summary>

Câu hỏi và tài liệu nằm trên hai bản đồ khác nhau. Khác số chiều thì báo lỗi, cùng số chiều thì còn tệ hơn: chạy được nhưng tìm sai.

</details>

<details>
<summary><b>Hỏi một điều tài liệu không hề nhắc tới thì retriever trả về gì?</b></summary>

Vẫn trả 3 thẻ gần nhất, dù chẳng liên quan. Nó không biết nói "không có". Việc nói "không đủ thông tin" phải trông vào LLM. Prompt hiện tại chỉ dặn dựa vào context, chưa dặn phải làm gì khi context không có đáp án. Muốn chắc hơn thì thêm vào prompt câu `If the context does not contain the answer, say you don't know.` Còn nếu tủ rỗng (quên chạy ingestion) thì context rỗng, không có lỗi nào, và LLM vẫn được gọi.

</details>

<details>
<summary><b>LCEL có làm câu trả lời hay hơn không?</b></summary>

Không. Cùng dữ liệu, cùng prompt, cùng model. Nó chỉ làm code gọn hơn và có sẵn stream, async, batch.

</details>

---

*Số liệu chạy thử ngày 1/1/2027 với gemini-embedding-2 (768 chiều), gemini-flash-latest (lúc đó là gemini-3.8-flash) và index cosine gồm 20 vector. Phiên bản: langchain-core 1.9.8, langchain-pinecone 0.3.0, langchain-google-genai 4.6.1, langchain-unstructured 1.1.0, pinecone 8.1.3.*
