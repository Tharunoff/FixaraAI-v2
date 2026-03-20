import streamlit as st
import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

st.set_page_config(page_title="Fixara AI", page_icon="🔧")
st.title("🔧 Fixara AI")
st.caption("Private AI assistant for industrial equipment.")

@st.cache_resource
def load_chain():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma(
        persist_directory="db",
        embedding_function=embeddings
    )
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        groq_api_key=os.environ.get("GROQ_API_KEY", "YOUR_GROQ_API_KEY_HERE"),
    )
    return llm, retriever

llm, retriever = load_chain()

# Simple input form instead of chat_input
st.write("---")
query = st.text_input("Ask a question about your equipment:", 
                       placeholder="e.g. What is error code F241 in ACS880?")
submit = st.button("Search Manuals 🔍")

if submit and query:
    with st.spinner("Searching manuals..."):
        # We manually retrieve and call the LLM to avoid needing langchain.chains
        docs = retriever.invoke(query)
        context = "\n\n".join([d.page_content for d in docs])
        
        prompt = (
            "You are a helpful industrial equipment assistant. "
            "Base your answer ONLY on the provided manual excerpts below.\n\n"
            f"Context Excerpts:\n{context}\n\n"
            f"Question: {query}"
        )
        
        response = llm.invoke(prompt)
        answer = response.content
        sources = docs
    
    st.success("Answer found!")
    st.write(answer)
    
    st.write("---")
    st.write("**📄 Sources used:**")
    for doc in sources:
        fname = doc.metadata.get("source", "Unknown").split("/")[-1].split("\\")[-1]
        page = doc.metadata.get("page", "?")
        st.info(f"📘 {fname} — Page {page}")