"""
RAG (Retrieval-Augmented Generation): tìm các đoạn tài liệu liên quan trước,
rồi đưa vào prompt để LLM trả lời dựa trên đó.

Luồng xử lý:
    Câu hỏi
      -> Embedding: đổi câu hỏi thành vector 768 chiều
      -> Pinecone: tìm 3 đoạn văn có vector gần nhất
      -> format_docs: ghép 3 đoạn thành một chuỗi context
      -> Prompt: chèn context và question vào mẫu
      -> Gemini: sinh câu trả lời

Ý tưởng cốt lõi là tìm kiếm theo ngữ nghĩa: văn bản có nghĩa gần nhau thì vector
nằm gần nhau, nên vẫn tìm được dù không trùng từ khóa. Độ "gần" được tính theo
metric của Pinecone index (thường là cosine), chọn lúc tạo index.

File này chỉ lo phần truy vấn. Dữ liệu phải được nạp vào Pinecone từ trước
(bước ingestion).
"""

import os  # Đọc biến môi trường (INDEX_NAME)

from dotenv import load_dotenv  # Nạp file .env vào biến môi trường
from langchain_core.prompts import ChatPromptTemplate  # Mẫu prompt có chỗ trống
from langchain_core.messages import HumanMessage  # Tin nhắn của người dùng
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI  # Model embedding và chat của Google
from langchain_pinecone import PineconeVectorStore  # Kết nối cơ sở dữ liệu vector Pinecone
from operator import itemgetter  # Tạo hàm lấy một khóa từ dict
from langchain_core.output_parsers import StrOutputParser  # Đổi AIMessage thành chuỗi thường
from langchain_core.runnables import RunnablePassthrough  # Cho dữ liệu đi qua, có thể gắn thêm khóa mới

# Nạp API key và tên index từ file .env
load_dotenv()


print("Initializing components...")

# Model đổi văn bản thành vector.
# Số chiều (768) phải khớp với Pinecone index, và nên dùng đúng model đã dùng lúc ingestion.
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2", output_dimensionality=768
)

# Mô hình chat dùng để sinh câu trả lời
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")

# Trỏ tới Pinecone index có tên khai báo trong .env
vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embeddings
)

# Giao diện tìm kiếm của vectorstore: k=3 nghĩa là lấy 3 đoạn liên quan nhất
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Yêu cầu LLM chỉ trả lời dựa trên context, nhằm giảm bịa đặt (hallucination)
prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:"""
)


def format_docs(docs):
    """
    Format retrieved documents into a single string.

    Retriever trả về danh sách đối tượng Document. Hàm lấy page_content của từng
    đối tượng và nối lại, cách nhau một dòng trống.
    """
    return "\n\n".join(doc.page_content for doc in docs)



def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Làm RAG thủ công, từng bước một. Cách này dễ đọc và dễ debug, nhưng muốn
    streaming hay async thì phải tự viết.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    # Step 1: Retrieve relevant documents
    # Bước 1: embed câu hỏi và tìm các tài liệu liên quan trong Pinecone
    # - nghĩa là biến câu hỏi thành vector (dùng embeddings ở trên), đem so với
    #   các vector trong Pinecone, rồi trả về 3 đoạn văn gần nghĩa nhất (k=3)
    docs = retriever.invoke(query)  # biến docs là list gồm tối đa 3 Document

    # Step 2: Format documents into context string
    # Bước 2: ghép các tài liệu thành một chuỗi context
    context = format_docs(docs)

    # Step 3: Format the prompt with context and question
    # Bước 3: điền context và câu hỏi vào mẫu prompt
    messages = prompt_template.format_messages(context=context, question=query)

    # Step 4: Invoke LLM with the formatted messages
    # Bước 4: gọi Gemini
    response = llm.invoke(messages)

    # Step 5: Return the content
    # Bước 5: lấy phần chữ của câu trả lời
    return response.text

def create_retrieval_chain_with_lcel():
    """
    Làm cùng việc với hàm trên bằng LCEL (LangChain Expression Language).

    Toán tử | nối đầu ra của bước trước vào đầu vào của bước sau, giống pipe
    trong shell. Dữ liệu biến đổi qua từng bước:

        {"question": "..."}
          -> RunnablePassthrough.assign(context=...)
        {"question": "...", "context": "đoạn 1, đoạn 2, đoạn 3"}
          -> prompt_template
        danh sách message
          -> llm
        AIMessage
          -> StrOutputParser()
        chuỗi câu trả lời

    Hàm chỉ DỰNG chain, chưa chạy gì. Chain chạy khi gọi .invoke(), và có sẵn
    .stream(), .ainvoke(), .batch().
    """
    return (
        RunnablePassthrough.assign(
            # Chuỗi con: lấy câu hỏi -> tìm tài liệu -> ghép thành context
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )

def main():
    print("Hello from langchain-course!")


# Chạy thử: cùng một câu hỏi được hỏi theo 3 cách để so sánh.
# Lưu ý: main() chỉ in một dòng chào. Phần bên dưới vẫn chạy vì thụt 4 dấu cách,
# nên thuộc khối if __name__ == "__main__".
if __name__ == "__main__":
    main()

    # Query
    query = "Pinecone trong học máy là gì?"

    # ========================================================================
    # Option 0: Raw invocation without RAG
    # Cách 0: hỏi thẳng LLM, trả lời theo kiến thức sẵn có của Gemini
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    print("=" * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.text)

    # ========================================================================
    # Option 1: Use implementation WITHOUT LCEL
    # Cách 1: RAG thủ công, trả lời theo tài liệu trong Pinecone
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: Without LCEL")
    print("=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)

    # ========================================================================
    # Option 2: Use implementation WITH LCEL (Better Approach)
    # Cách 2: cùng logic với cách 1 nhưng viết bằng LCEL,
    # câu chữ trả lời có thể khác đôi chút
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 2: With LCEL - Better Approach")
    print("=" * 70)
    print("Why LCEL is better:")
    print("- More concise and declarative")
    print("- Built-in streaming: chain.stream()")
    print("- Built-in async: chain.ainvoke()")
    print("- Easy to compose with other chains")
    print("- Better for production use")
    print("=" * 70)

    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)
