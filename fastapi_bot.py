from fastapi import FastAPI, Body
from fastapi.responses import StreamingResponse, JSONResponse
from typing import List, AsyncGenerator, Optional
from contextlib import asynccontextmanager
import os
import pandas as pd
import pickle
import numpy as np
from pathlib import Path
from openai import AsyncOpenAI
import faiss
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm
from datetime import datetime
from pydantic import BaseModel

print(torch.cuda.is_available())

# ====================== 全局配置 ======================
QWEN_API_KEY = os.getenv("DASHSCOPE_API_KEY", os.getenv("QWEN_API_KEY", "sk-ws-H.RYHPHLI.K2HV.MEUCIHF1jCHd14t0KfXgTOAE9Us_Yezj7q0RomnH7_kA3-QtAiEAoLCdIhyx79FAO1Ih0B0to_6Ws_6ugjzKMdLH51-9onY"))
_default_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", _default_base).rstrip("/")
MEDICAL_DATA_PATH = r"D:\testproject\streamlit\医疗数据"
PER_FILE_LIMIT = 500
EMBED_MODEL_PATH = "./models/BAAI/bge-large-zh-v1.5"
FAISS_INDEX_PATH = "./vector_index/medical.index"
DOC_MAP_PATH = "./vector_index/doc_map.pkl"
EMBED_DIM = 1024
SIM_THRESHOLD = 0.6

os.makedirs("./models", exist_ok=True)
os.makedirs("./vector_index", exist_ok=True)

app = FastAPI(title="智械医疗对话助手 v2.0（RAG向量检索版）")
embed_model: Optional[SentenceTransformer] = None
faiss_index: Optional[faiss.IndexFlatIP] = None
doc_map: List[dict] = []

# ========== 反馈数据模型 ==========
class FeedbackModel(BaseModel):
    message_id: str
    rating: int          # 1=点赞，0=点踩
    comment: str = ""

# ========== 摘要数据模型 ==========
class SummaryRequest(BaseModel):
    history: List[dict] = []

# ====================== 工具函数 ======================
def _client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=QWEN_API_KEY or None, base_url=QWEN_BASE_URL)

def load_embedding_model():
    global embed_model
    if embed_model is not None:
        return embed_model
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"向量模型使用设备: {device}")
    embed_model = SentenceTransformer(EMBED_MODEL_PATH, device=device)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    return embed_model

def load_medical_corpus() -> List[dict]:
    corpus = []
    data_path = Path(MEDICAL_DATA_PATH)
    csv_files = {
        "Andrology.csv": "男科",
        "IM.csv": "心血管科",
        "Obstetrics.csv": "妇产科",
        "Oncology.csv": "肿瘤科",
        "Pediatrics.csv": "儿科",
        "Surgery.csv": "外科"
    }
    for filename, dept_name in csv_files.items():
        file_path = data_path / filename
        if not file_path.exists():
            continue
        df = None
        for enc in ['utf-8', 'gbk', 'gb2312', 'gb18030']:
            try:
                df = pd.read_csv(file_path, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            df = pd.read_csv(file_path, encoding="utf-8", errors="ignore")
        df = df.head(PER_FILE_LIMIT)
        print(f"{filename} 截取前{PER_FILE_LIMIT}条，实际读取{len(df)}条")
        for _, row in df.iterrows():
            title = str(row.get("title", "")).strip()
            ask = str(row.get("ask", "")).strip()
            answer = str(row.get("answer", "")).strip()
            if not ask and not answer:
                continue
            content = f"【科室】{dept_name}\n【症状提问】{ask}\n【医生解答】{answer}"
            corpus.append({
                "dept": dept_name,
                "title": title,
                "question": ask,
                "answer": answer,
                "full_text": content
            })
    print(f"\n汇总知识库总条数：{len(corpus)}")
    return corpus

def build_or_load_vector_index():
    global faiss_index, doc_map
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(DOC_MAP_PATH):
        faiss_index = faiss.read_index(FAISS_INDEX_PATH)
        with open(DOC_MAP_PATH, "rb") as f:
            doc_map = pickle.load(f)
        print(f"✅ 加载已有向量索引，共{faiss_index.ntotal}条医疗知识")
        return
    print("🔨 未检测到向量索引，开始构建医疗知识库向量库...")
    corpus = load_medical_corpus()
    if len(corpus) == 0:
        raise Exception("没有问答数据，无法构建向量库")
    model = load_embedding_model()
    texts = [item["full_text"] for item in corpus]
    embeddings_list = []
    for text in tqdm(texts, desc="文本向量化进度"):
        vec = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
        embeddings_list.append(vec)
    embeddings = np.array(embeddings_list).astype(np.float32)
    faiss_index = faiss.IndexFlatIP(EMBED_DIM)
    faiss_index.add(embeddings)
    doc_map = corpus
    faiss.write_index(faiss_index, FAISS_INDEX_PATH)
    with open(DOC_MAP_PATH, "wb") as f:
        pickle.dump(doc_map, f)
    print(f"✅ 向量索引构建完成，共{len(corpus)}条数据，已保存")

def vector_search(query: str, top_k: int = 3) -> List[dict]:
    global faiss_index, doc_map
    if faiss_index is None or len(doc_map) == 0:
        return []
    model = load_embedding_model()
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, indices = faiss_index.search(q_emb, top_k)
    res_list = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= len(doc_map):
            continue
        if score < SIM_THRESHOLD:
            continue
        item = doc_map[idx]
        res_list.append({
            "score": round(float(score), 4),
            "dept": item["dept"],
            "content": item["full_text"]
        })
    res_list.sort(key=lambda x: x["score"], reverse=True)
    return res_list

def build_system_prompt(user_query: str, rag_results: List[dict]) -> str:
    if len(rag_results) > 0:
        ref_text = ""
        for i, item in enumerate(rag_results, 1):
            ref_text += f"\n=====参考资料{i}（相似度：{item['score']}）=====\n{item['content']}\n"
        return f"""你是专业医疗问诊AI助手，回答必须优先依据下方提供的医疗参考资料，禁止编造医学内容。
{ref_text}
【回答强制规范】
1. 优先参考知识库内容作答，回答时用"根据知识库信息"或"医疗资料显示"等表述替代"参考资料1/2/3"
2. 无匹配资料才可使用通用医学知识，需说明「无匹配知识库，基于通用医学常识」
3. 所有用药、诊疗建议仅作科普，必须提醒用户线下就医面诊
4. 紧急症状直接建议立刻前往急诊
5. 语言温和易懂，条理清晰，**全程使用标准Markdown排版**：重点加粗、分点用列表、长内容分段，禁止纯无格式大段文字
用户提问：{user_query}
"""
    else:
        return f"""你是专业医疗问诊AI助手，当前知识库未检索到相关内容。
回答仅作科普，身体不适请线下就医，不能替代医师诊断。
输出必须使用标准Markdown排版，分段、加粗、列表区分内容。
用户提问：{user_query}
"""

# ====================== 服务生命周期 ======================
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_embedding_model()
        build_or_load_vector_index()
        print("🚀 后端服务启动完成，向量库就绪")
    except Exception as e:
        print(f"❌ 向量库初始化失败: {str(e)}")
    yield
    global embed_model, faiss_index, doc_map
    embed_model = None
    faiss_index = None
    doc_map.clear()
    print("🛑 服务关闭，释放资源")

app = FastAPI(title="智械医疗对话助手 v2.0（RAG向量检索版）", lifespan=lifespan)

# ====================== 接口 ======================
@app.post("/chat")
async def chat(
    query: str = Body(...),
    sys_prompt: str = Body("你是一个有用的医疗助手。"),
    history: List[dict] = Body([]),
    history_len: int = Body(1),
    temperature: float = Body(0.7),
    top_p: float = Body(0.8),
    max_tokens: int = Body(512),
    stream: bool = Body(True),
    model: str = Body("qwen-plus"),
    use_medical_data: bool = Body(True),
    top_k: int = Body(3)
):
    if not QWEN_API_KEY:
        return JSONResponse(status_code=500, content={"error": "未配置API Key"})
    rag_docs = []
    if use_medical_data:
        rag_docs = vector_search(query, top_k=top_k)
    messages = [{"role": "system", "content": build_system_prompt(query, rag_docs)}]
    if history_len > 0 and history:
        messages.extend(history[-2 * history_len:])
    messages.append({"role": "user", "content": query})
    client = _client()

    if not stream:
        resp = await client.chat.completions.create(
            model=model, messages=messages, temperature=temperature,
            top_p=top_p, max_tokens=max_tokens, stream=False
        )
        content = resp.choices[0].message.content or ""
        # 返回 JSON 格式，包含 content 字段，前端可以渲染 Markdown
        return JSONResponse(content={"content": content})

    async def stream_generator():
        stream_resp = await client.chat.completions.create(
            model=model, messages=messages, temperature=temperature,
            top_p=top_p, max_tokens=max_tokens, stream=True
        )
        async for chunk in stream_resp:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    return StreamingResponse(stream_generator(), media_type="text/plain")

@app.get("/health")
async def health_check():
    vec_status = {
        "model_loaded": embed_model is not None,
        "index_total": faiss_index.ntotal if faiss_index else 0,
        "doc_count": len(doc_map)
    }
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "service": "fastapi_bot",
        "vector_index_info": vec_status
    }

# ========== 新增反馈收集接口 ==========
@app.post("/feedback")
async def save_feedback(feedback: FeedbackModel):
    """接收前端发送的反馈并保存到 feedback.jsonl 文件"""
    try:
        with open("feedback.jsonl", "a", encoding="utf-8") as f:
            f.write(feedback.model_dump_json() + "\n")
        return JSONResponse({"status": "ok", "message": "反馈已保存"})
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)}
        )

# ========== 新增对话摘要接口 ==========
@app.post("/summary")
async def generate_summary(request: SummaryRequest):
    """根据对话历史生成摘要"""
    history = request.history

    if not history or len(history) < 2:
        return JSONResponse(
            status_code=400,
            content={"error": "对话内容太少，无法生成摘要"}
        )

    # 构建对话文本
    dialog_text = ""
    for msg in history:
        role = "用户" if msg.get("role") == "user" else "AI助手"
        content = msg.get("content", "")
        dialog_text += f"{role}：{content}\n\n"

    # 构建摘要提示词
    summary_prompt = f"""请根据以下医患对话内容，生成一段简洁的对话摘要（200字以内），重点概括：
1. 用户的主要健康问题/症状
2. AI给出的核心建议或诊断方向
3. 是否有就医建议

对话内容：
{dialog_text}

摘要："""

    try:
        client = _client()
        resp = await client.chat.completions.create(
            model="qwen-plus",
            messages=[
                {"role": "system", "content": "你是一个专业的医疗对话摘要助手，请根据对话内容生成简洁准确的摘要。"},
                {"role": "user", "content": summary_prompt}
            ],
            temperature=0.5,
            max_tokens=300,
            stream=False
        )
        summary = resp.choices[0].message.content or "摘要生成失败"
        return JSONResponse({"summary": summary})
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"摘要生成失败: {str(e)}"}
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=6066, log_level="info")
