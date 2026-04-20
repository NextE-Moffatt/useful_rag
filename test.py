from client import RAGClient

client = RAGClient(base_url="http://localhost:8000")

# 同步检索
response = client.search(
    query="2026年AI Agent技术有哪些关键发展趋势？",
    knowledge_base_path="./knowledge"
)

print(f"答案: {response.answer}")
print(f"来源: {[s.file_path for s in response.sources]}")