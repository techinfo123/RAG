import streamlit as st
import os
from rag import build_index, load_index, query_index

st.set_page_config(page_title="Local RAG App", layout="centered")

st.title("📄 Local RAG App")
st.write("Upload documents and ask questions")

# ---------------- FILE UPLOAD ----------------
uploaded_files = st.file_uploader(
    "Upload TXT or PDF files",
    accept_multiple_files=True
)

if uploaded_files:
    os.makedirs("data", exist_ok=True)

    for file in uploaded_files:
        with open(f"data/{file.name}", "wb") as f:
            f.write(file.getbuffer())

    st.success("Files uploaded successfully!")

    if st.button("Build Index"):
        with st.spinner("Building index..."):
            build_index("data")
        st.success("Index built successfully!")

# ---------------- LOAD INDEX ----------------
index = load_index()

# ---------------- QUERY ----------------
if index:
    query = st.text_input("Ask a question")

    if query:
        with st.spinner("Thinking..."):
            response = query_index(index, query)

        st.write("### Answer:")
        st.write(response)
else:
    st.info("Upload files and build index first")