# RAG POC - Development Notes

## Issue 1: Local PyTorch blocked
- Windows Application Control blocked torch_python.dll.
- Hugging Face embeddings could not initialize.
- Decision: Avoid PyTorch for the initial baseline.

## Issue 2: Chroma model download timeout
- Chroma's default embedding model download timed out.
- Decision: Avoid relying on a model download for now.

## Baseline decision
- Use TF-IDF and cosine similarity for initial retrieval testing.
- This is lexical retrieval, not semantic embedding retrieval.
- Revisit semantic embeddings after establishing a working baseline.

## Current progress
- PDF loading: Successful
- Text extraction: Successful
- Chunking: Successful
- Baseline retrieval: Under testing

# RAG POC - Development Notes

## Experiment 1: PDF Loading and Chunking
- PDF loading successful.
- Extracted text from 5 pages.
- Created 21 chunks.
- Chunk size: 500 characters.
- Chunk overlap: 50 characters.

## Experiment 2: TF-IDF Retrieval
- TF-IDF vectorization successful.
- Cosine similarity used for retrieval.
- Top 3 chunks retrieved for each question.

### Observations
- Phase 7 question retrieved the correct passage.
- Phase 8 question had weak ranking.
- Phase 9 question retrieved relevant content.
- Risk question retrieved incomplete context.
- Chunk overlap question was not answered effectively.

### Limitations
- TF-IDF focuses on word matching.
- It does not understand semantic meaning.
- Retrieval quality needs improvement.

## Environment Issues
- PyTorch blocked by Windows Application Control.
- Chroma default embedding download timed out.
- TF-IDF selected as the temporary baseline.