import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

if __name__ == "__main__":
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index_name = os.environ["INDEX_NAME"]

    if pc.has_index(index_name):
        print(f"Index '{index_name}' found, deleting...")
        pc.delete_index(index_name)
    '''
     Tạo index mới
    name:Tên index
    vector_type="dense"	Vector "đặc": hầu hết các phần tử đều khác 0, là loại mà mô hình embedding thường tạo ra
    dimension=768	Mỗi vector gồm 768 số
    metric="cosine"	Đo độ giống nhau bằng góc giữa hai vector, càng cùng hướng thì nghĩa càng gần
    spec=ServerlessSpec(...)	Chạy serverless trên AWS, vùng us-east-1
    dimension=768 phải khớp với output_dimensionality=768 ở ingestion.py:40, nếu không Pinecone sẽ từ chối khi ghi dữ liệu.
    '''
    pc.create_index(
        name=index_name,
        vector_type="dense",
        dimension=768,  # must match output_dimensionality in ingestion.py
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"Index '{index_name}' created")
'''
Thứ tự chạy
uv run create_index.py   # 1. tạo index rỗng
uv run ingestion.py      # 2. đọc file, cắt đoạn, tạo vector, ghi vào index
Chạy lại create_index.py thì phải chạy lại ingestion.py, vì index mới đang rỗng.
Nếu ý bạn là các đoạn code trong ingestion.py, mình sẽ giải thích tiếp file đó.
'''