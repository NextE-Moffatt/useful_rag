# ---- 阶段一：编译 Rust 文档解析扩展 ----
FROM python:3.12-slim AS native-builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal
ENV PATH=/root/.cargo/bin:$PATH

WORKDIR /src/native
COPY native/Cargo.toml native/Cargo.lock* ./ 
COPY native/src ./src
COPY native/rust-toolchain.toml ./
RUN pip install --no-cache-dir maturin \
    && maturin build --release --out /wheels


# ---- 阶段二：运行时 ----
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    API_DATA_DIR=/app/data \
    API_INDEX_DIR=/app/data/index \
    API_DEFAULT_KNOWLEDGE_PATH=/app/knowledge \
    LLM_TEST_ON_INIT=false

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 扩展缺失时 extractors 会自动回退到 pdfplumber，服务仍可启动。
COPY --from=native-builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels

COPY . .
RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
