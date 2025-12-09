import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint # 변경됨
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 페이지 설정
st.set_page_config(page_title="K-IFRS 회계 챗봇", page_icon="💰")
st.title("💰 K-IFRS 회계 기준 전문가 챗봇 (Web ver.)")

# 캐시 디렉토리 설정 (권한 문제 방지)
os.environ["HF_HOME"] = "/tmp/huggingface"

# 1. API 키 설정 (Streamlit Secrets에서 가져옴)
# 로컬에서 테스트할 때는 os.environ["HF_TOKEN"] = "본인키" 를 쓰지만
# 배포할 때는 st.secrets를 사용해야 안전합니다.
if "HF_TOKEN" in st.secrets:
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = st.secrets["HF_TOKEN"]
else:
    st.error("Hugging Face 토큰이 설정되지 않았습니다.")
    st.stop()

# 2. 리소스 로드 (캐싱)
@st.cache_resource
def load_resources():
    # 임베딩 모델 (CPU에서 가볍게 돌아가는 모델 사용)
    embedding_model_id = "BAAI/bge-m3"
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_id,
        model_kwargs={"device": "cpu"}, # 클라우드는 CPU만 제공
        encode_kwargs={"normalize_embeddings": True}
    )
    return embeddings

embeddings = load_resources()

# 3. 벡터 DB 로드 또는 생성
# 배포 시에는 '수익기준서.pdf' 파일도 깃허브에 같이 올려야 합니다.
PDF_PATH = "수익기준서.pdf" 
DB_PATH = "my_vector_db_web"

@st.cache_resource
def get_vectorstore():
    if os.path.exists(DB_PATH):
        # DB가 있으면 로드
        return FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    else:
        # 없으면 생성 (최초 1회)
        if not os.path.exists(PDF_PATH):
            st.error("PDF 파일이 없습니다. 깃허브에 파일을 함께 업로드해주세요.")
            st.stop()
            
        loader = PyPDFLoader(PDF_PATH)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        splits = text_splitter.split_documents(docs)
        vectorstore = FAISS.from_documents(splits, embeddings)
        # 로컬에 저장하지 않고 메모리에만 들고 있어도 됨 (클라우드 환경이므로)
        return vectorstore

vectorstore = get_vectorstore()
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# 4. LLM 로드 (API 방식)
# 무거운 모델을 직접 돌리는 게 아니라, Hugging Face 서버에 요청을 보냅니다.
llm = HuggingFaceEndpoint(
    repo_id="MLP-KTLim/llama-3-Korean-Bllossom-8B",
    task="text-generation",
    max_new_tokens=4096,
    temperature=0.1,
    repetition_penalty=1.1,
)

# 5. 체인 구성
template = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

당신은 K-IFRS 회계 기준 전문가입니다. 다음 [참조 문서]를 바탕으로 사용자의 질문에 대해 명확하고 정확하게 답변해주세요.

[답변 작성 규칙]
1. 질문에 대한 핵심 내용만 간결하게 요약해서 답변하세요.
2. 불필요한 배경 설명은 제외하세요.
3. n단계 모형을 설명할 때는 번호를 매겨 구분하세요.
4. 문서를 꼼꼼히 확인하고 사실과 다른 내용은 지어내지 마세요.

Let's think step by step<|eot_id|><|start_header_id|>user<|end_header_id|>

[참조 문서]
{context}

[질문]
{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

prompt = PromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 6. UI 구현
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if query := st.chat_input("질문을 입력하세요..."):
    with st.chat_message("user"):
        st.markdown(query)
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("assistant"):
        with st.spinner("생성 중..."):
            try:
                response = rag_chain.invoke(query)
                # 불필요한 태그 제거
                response = response.replace("<|eot_id|>", "").strip()
                st.markdown(response)
            except Exception as e:
                response = f"오류 발생: {e}"
                st.error(response)
                
    st.session_state.messages.append({"role": "assistant", "content": response})