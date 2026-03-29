import os
import psycopg2
from fastapi import FastAPI, Request
from opensearchpy import OpenSearch
from langchain.chat_models import init_chat_model
from psycopg2 import pool
from contextlib import asynccontextmanager
from fastapi import Query
from routers.search import router as search_router
import redis


#using env
DB_URL = os.getenv("DATABASE_URL")
OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db_pool = psycopg2.pool.SimpleConnectionPool(
        minconn=2,
        maxconn=10,
        dsn=DB_URL
    )
    app.state.os = OpenSearch([OPENSEARCH_HOST])
    app.state.redis = redis.from_url(os.getenv("REDIS_URL")) 
    yield
    app.state.db_pool.closeall()

app = FastAPI(lifespan=lifespan)

app.include_router(search_router)

@app.get("/")
def root():
    return {"msg": "AlphaSignal running"}

@app.get("/db-test")
def db_test(request: Request): 
    conn = request.app.state.db_pool.getconn()  #borrow a connection from the pool
    try:
        cur = conn.cursor()
        cur.execute("SELECT 1")
        return {"status": "postgres connected"}
    finally:  #finally means the paer of the code will execute for sure
        request.app.state.db_pool.putconn(conn)  #return the connection to the pool 

@app.get("/os-test")
def os_test(request: Request):
    return request.app.state.os.info() 


@app.get("/llm-test")
def llm_test():
    model = init_chat_model("groq:qwen/qwen3-32b", temperature=0)
    response = model.invoke("What is the meaning of life?")
    return {"response": response.content}

