from fastapi import FastAPI
from rag import load_index, query_index

app = FastAPI()

index = load_index()

@app.get("/query")
def query_api(q: str):
    response = query_index(index, q)   # ✅ FIXED
    return {"response": str(response)}