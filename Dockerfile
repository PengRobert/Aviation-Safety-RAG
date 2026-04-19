FROM python:3.11-slim

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir \
    langchain \
    langchain-anthropic \
    langchain-community \
    langchain-core \
    langchain-text-splitters \
    chromadb==1.5.6 \
    pypdf \
    sentence-transformers \
    streamlit \
    python-dotenv \
    transformers \
    torch

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
