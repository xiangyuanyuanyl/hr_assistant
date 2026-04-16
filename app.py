from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage

# 引入 LlamaIndex 的检索器
from rag_engine import rag_retriever

# --- 1. 初始化 LangChain 组件 ---
# 使用 Ollama 运行 Qwen-14B
llm = ChatOllama(model="qwen:14b-chat", temperature=0.3)

# 嵌入模型（用于 LangChain 内部可能的其他向量操作，保持与 LlamaIndex 一致）
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")


# --- 2. 定义 LlamaIndex 检索工具 ---
# 将 LlamaIndex 的检索结果转换为 LangChain 可读的 Document 格式
def retrieve_context(query: str):
    # LlamaIndex 执行检索
    nodes = rag_retriever.retrieve(query)
    # 提取纯文本内容
    return "\n\n".join([node.get_content() for node in nodes])


# --- 3. 构建 LCEL 链 ---
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的 HR 助手。请根据以下参考信息回答用户的问题。如果信息不足，请说明无法回答，不要编造。"),
    ("human", "参考信息：\n{context}\n\n用户问题：{question}"),
])

# 定义 RAG 链
# 使用 RunnablePassthrough 透传问题，同时并行获取上下文
rag_chain = (
        {
            "context": lambda x: retrieve_context(x["question"]),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
)

# --- 4. FastAPI 服务 ---
app = FastAPI(title="HR 助手 (LangChain+LlamaIndex)")


class QueryRequest(BaseModel):
    question: str


@app.post("/api/chat")
async def chat(request: QueryRequest):
    try:
        # 流式输出支持
        def generate():
            for chunk in rag_chain.stream({"question": request.question}):
                yield chunk

        return StreamingResponse(generate(), media_type="text/event-stream")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)