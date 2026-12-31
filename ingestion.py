import os

from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter

load_dotenv()

if __name__ == "__main__":
    print("Ingesting...")
    '''
    file_path="mediumblog1.txt"	File cần đọc. Đường dẫn tương đối, tính từ thư mục bạn chạy lệnh.
    chunking_strategy="basic"	Unstructured tách file thành các phần tử (tiêu đề, đoạn văn…), 
    rồi gộp các phần tử liền nhau cho đến khi chạm giới hạn ký tự.
    max_characters=1000000	Giới hạn ký tự của mỗi khối gộp (mặc định là 500). Đặt 1 triệu để cả file 
    gần như nằm trong một khối, việc cắt nhỏ để bước sau làm.
    '''
    loader = UnstructuredLoader(
        file_path="mediumblog1.txt", #File cần đọc. Đường dẫn tương đối, tính từ thư mục bạn chạy lệnh
        chunking_strategy="basic", # Unstructured tách file thành các phần tử (tiêu đề, đoạn văn…), rồi gộp các phần tử liền nhau cho 
                                   #đến khi chạm giới hạn ký tự.
        max_characters=1000000, #Giới hạn ký tự của mỗi khối gộp (mặc định là 500). Đặt 1 triệu để cả file gần như nằm trong một khối, 
                                 #việc cắt nhỏ để bước sau làm.
    )
    document = loader.load()

    print("splitting...")
    
    '''
    CharacterTextSplitter chỉ cắt tại dấu phân cách, mặc định là dòng trống ("\n\n"). 
    Vì vậy một đoạn văn dài hơn 1000 ký tự vẫn được giữ nguyên, chunk_size không phải giới hạn cứng.
    chunk_size=1000 :Độ dài mong muốn của mỗi đoạn, tính bằng ký tự, không phải token.
    chunk_overlap=0: Số ký tự lặp lại giữa hai đoạn liền nhau. 0 là không lặp. Nếu đặt khoảng 100-200 
    thì ngữ cảnh ở chỗ cắt đỡ bị mất.'''
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0) 
    texts = text_splitter.split_documents(document)
    print(f"created {len(texts)} chunks")

    # GOOGLE_API_KEY is read from the environment
    ''' Tạo vector:
    texts: Danh sách các đoạn đã cắt.
    embeddings: Đối tượng dùng để tạo vector cho từng đoạn.
    index_name=os.environ["INDEX_NAME"]	Tên index trên Pinecone, lấy từ biến môi trường.
    '''
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2", output_dimensionality=768
    )

    print("ingesting...")
    PineconeVectorStore.from_documents(
        texts, embeddings, index_name=os.environ["INDEX_NAME"]
    )
    print("finish")
