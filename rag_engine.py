import os
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
import chromadb

# 配置全局设置
CHROMA_PATH = "./vector_db"
DATA_PATH = "./knowledge_base"


def get_rag_retriever():
    # 1. 初始化 Embedding 模型 (使用 BGE-M3，中文效果极佳)
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")
    Settings.embed_model = embed_model

    # 2. 连接 ChromaDB
    # 注意：LlamaIndex 0.12+ 使用 chromadb.PersistentClient 方式连接
    db = chromadb.PersistentClient(path=CHROMA_PATH)
    chroma_collection = db.get_or_create_collection("hr_policies")

    # 3. 构建向量存储
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # 4. 构建或加载索引
    # 如果目录为空，则从文件加载；否则直接加载向量库
    if not os.listdir(DATA_PATH):
        # 实际部署时应确保目录有文件，这里仅为逻辑演示
        pass

    index = VectorStoreIndex.from_vector_store(
        vector_store, embed_model=embed_model
    )

    # 5. 配置检索器
    # similarity_top_k=3 表示检索最相关的3个片段
    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=3
    )

    return retriever


# 实例化检索器
rag_retriever = get_rag_retriever()