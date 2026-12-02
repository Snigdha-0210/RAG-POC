
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load PDF
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)
texts = [chunk.page_content for chunk in chunks]

# 3. Convert chunks into TF-IDF vectors
vectorizer = TfidfVectorizer()
chunk_vectors = vectorizer.fit_transform(texts)

# 4. Ask a test question
question = "What are the outputs of Phase 7?"

query_vector = vectorizer.transform([question])

# 5. Find the most relevant chunks
scores = cosine_similarity(query_vector, chunk_vectors)[0]

top_results = scores.argsort()[::-1][:3]

# 6. Display retrieved results
print("Question:", question)
print("\nTop 3 relevant chunks:")

for index in top_results:
    print("\nSimilarity score:", round(scores[index], 3))
    print(chunks[index].page_content)
