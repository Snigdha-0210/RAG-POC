import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load API key
load_dotenv()
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in .env file")

# 2. Load PDF
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()
print("PDF loaded successfully!")

# 3. Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120,
)
chunks = splitter.split_documents(documents)
texts = [chunk.page_content for chunk in chunks]
print(f"Total chunks: {len(chunks)}")

# 4. Create TF-IDF vectors
vectorizer = TfidfVectorizer()
chunk_vectors = vectorizer.fit_transform(texts)
print("TF-IDF vectors created!")

# 5. Initialize Groq LLM and grounded RAG prompt
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a document question-answering assistant.

Answer only using information explicitly present in the provided context.

Do not add examples, explanations, recommendations,
or assumptions that are not supported by the context.

If the context does not contain enough information,
say: I could not find that information in the provided document.

Keep answers clear and concise.""",
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}",
    ),
])

chain = prompt | llm | StrOutputParser()


def retrieve_top_chunks(question: str, top_k: int = 5) -> list[tuple[float, str]]:
    """Return top-k (score, chunk_text) pairs ranked by TF-IDF cosine similarity."""
    search_query = question

    if "phase 9" in question.lower():
        search_query += " go iterate stop decision"

    if "phase 8" in question.lower():
        search_query += " review present results report demo lessons learned"

    query_vector = vectorizer.transform([search_query])
    scores = cosine_similarity(query_vector, chunk_vectors)[0]
    top_indices = scores.argsort()[::-1][:top_k]
    return [(float(scores[i]), texts[i]) for i in top_indices]


# 6. Interactive RAG loop
print("\nRAG Assistant is ready!")
print("Type 'exit' to stop.\n")

while True:
    question = input("Ask a question: ").strip()
    if not question:
        continue
    if question.lower() in {"exit", "quit"}:
        print("Goodbye!")
        break

    results = retrieve_top_chunks(question, top_k=5)
    context = "\n\n".join(text for _, text in results)

    print("\n--- CONTEXT SENT TO LLM ---")
    print(context)
    print("--- END OF CONTEXT ---\n")

    answer = chain.invoke({"context": context, "question": question})

    print("\nAnswer:")
    print(answer)
    print("\nSources (TF-IDF similarity):")
    for idx, (score, _) in enumerate(results, start=1):
        print(f"  Chunk {idx}: score={score:.3f}")
    print()
