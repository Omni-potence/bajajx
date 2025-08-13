# In functions/main.py

import os
import io
import uuid
import faiss
import uvicorn
import requests
import numpy as np
import tempfile
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import sys
import asyncio

import google.generativeai as genai
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from langchain.text_splitter import TokenTextSplitter, RecursiveCharacterTextSplitter
from dotenv import load_dotenv

# --- Configuration ---
os.environ['KMP_DUPLICATE_LIB_OK']='True'
load_dotenv()

# Configure APIs using environment variables
# IMPORTANT: The user should ensure the GEMINI_API_KEY environment variable is set.
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

# --- Pydantic Models ---
class HackRxInput(BaseModel):
    documents: str
    questions: list[str]

class HackRxOutput(BaseModel):
    answers: list[str]

# --- Authentication ---
auth_scheme = HTTPBearer()

def validate_token(credentials: HTTPAuthorizationCredentials = Depends(auth_scheme)):
    # Bypassing authentication as it's not required for this task.
    return credentials

# --- Helper Functions ---
def get_embedding(text, model="models/text-embedding-004"):
    print("Getting embedding for a chunk of text...")
    try:
        response = genai.embed_content(model=model, content=text, task_type="RETRIEVAL_QUERY")
        print("Embedding received.")
        return response['embedding']
    except Exception as e:
        print(f"Error getting embedding: {e}", file=sys.stderr)
        return None

def download_pdf(url: str) -> str | None:
    print(f"Downloading PDF from {url}...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        temp_dir = tempfile.gettempdir()
        temp_filename = os.path.join(temp_dir, f"{uuid.uuid4()}.pdf")
        with open(temp_filename, "wb") as f:
            f.write(response.content)
        print(f"PDF downloaded to {temp_filename}")
        return temp_filename
    except requests.exceptions.RequestException as e:
        print(f"Error downloading PDF: {e}", file=sys.stderr)
        return None

def load_and_parse_pdf_with_ocr(pdf_path: str):
    """
    Extracts text from a PDF, performing OCR on pages that lack
    extractable text.
    """
    print(f"Parsing PDF at {pdf_path}...")
    full_text = ""
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Error opening PDF: {e}", file=sys.stderr)
        return ""

    for page_num, page in enumerate(doc):
        page_text = page.get_text()
        if not page_text.strip():
            print(f"Page {page_num+1}: No text found, attempting OCR...")
            pix = page.get_pixmap(dpi=300)
            img_bytes = pix.tobytes("png")
            try:
                image = Image.open(io.BytesIO(img_bytes))
                ocr_text = pytesseract.image_to_string(image)
                page_text = ocr_text
            except pytesseract.TesseractNotFoundError:
                print("Tesseract not found. Please install it and ensure it's in your PATH.", file=sys.stderr)
                page_text = ""
            except Exception as e:
                print(f"An error occurred during OCR: {e}", file=sys.stderr)
                page_text = ""
        full_text += page_text + "\n"
    
    doc.close()
    print("PDF parsing complete.")
    return full_text

def chunk_text(text, chunk_size=1000, chunk_overlap=150):
    """Chunks text into overlapping tokens."""
    print("Chunking text...")
    try:
        text_splitter = TokenTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        chunks = text_splitter.split_text(text)
        print(f"Text chunked into {len(chunks)} chunks.")
        return chunks
    except Exception as e:
        print(f"Error chunking text (falling back to character splitting): {e}", file=sys.stderr)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size * 4, # Approximate token to char conversion
            chunk_overlap=chunk_overlap * 4
        )
        chunks = text_splitter.split_text(text)
        print(f"Text chunked into {len(chunks)} chunks using fallback.")
        return chunks


# --- FastAPI Application ---
app = FastAPI(
    title="HackRx API",
    description="API for HackRx Hackathon with real-time RAG processing.",
    version="1.0.0"
)

async def run_hackrx_pipeline_logic(pdf_url: str, questions: list[str]):
    print("--- Running pipeline logic ---")
    
    temp_pdf_path = download_pdf(pdf_url)
    if not temp_pdf_path:
        raise Exception("Failed to download PDF from URL.")

    try:
        extracted_text = load_and_parse_pdf_with_ocr(temp_pdf_path)
        if not extracted_text:
            raise Exception("Failed to extract any text from the document.")

        chunks = chunk_text(extracted_text)
        if not chunks:
            raise Exception("Failed to chunk the extracted text.")

        print("Generating document embeddings...")
        doc_embeddings_response = genai.embed_content(
            model="models/text-embedding-004",
            content=chunks,
            task_type="RETRIEVAL_DOCUMENT"
        )
        embeddings_.array = np.array(doc_embeddings_response['embedding']).astype('float32')
        dimension = embeddings_array.shape[1]

        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings_array)
        print("FAISS index created.")

        answers = []
        generative_model = genai.GenerativeModel('gemini-1.5-flash')

        for question in questions:
            print(f"Processing question: {question}")
            question_embedding = get_embedding(question)
            if question_embedding is None:
                answers.append("Error: Could not generate embedding for the question.")
                continue

            D, I = index.search(np.array([question_embedding]).astype('float32'), k=5)
            retrieved_chunks = [chunks[i] for i in I[0] if i < len(chunks)]
            context = "\n\n".join(retrieved_chunks)

            prompt = f"""You are an expert document analyst.
Answer the following question using only the provided document excerpts.
If no answer is found, say: "I'm sorry, but I cannot answer that question based on the provided document."

Document excerpts:
{context}

Question:
{question}

Answer:"""
            
            try:
                print("Generating answer with Gemini...")
                response = generative_model.generate_content(prompt)
                answers.append(response.text.strip())
                print("Answer generated.")
            except Exception as e:
                print(f"Error generating answer: {e}", file=sys.stderr)
                answers.append("Error generating answer from the model.")

        return answers

    finally:
        if os.path.exists(temp_pdf_path):
            os.remove(temp_pdf_path)
        print("--- Pipeline logic finished ---")


@app.post("/api/v1/hackrx/run", response_model=HackRxOutput)
async def run_hackrx_pipeline(payload: HackRxInput, token: str = Depends(validate_token)):
    print("--- Received new request ---")
    try:
        answers = await run_hackrx_pipeline_logic(payload.documents, payload.questions)
        return HackRxOutput(answers=answers)
    except Exception as e:
        print(f"An error occurred in the pipeline: {e}", file=sys.stderr)
        raise HTTPException(status_code=500, detail=str(e))


# Block for local testing.
async def test_pipeline():
    print("--- Starting test ---")
    # Set a dummy Gemini API key for testing if not present
    if not os.environ.get("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = "dummy_key" # Replace with a valid key if you want to test the full pipeline
        print("Using dummy Gemini API key for testing.")

    pdf_url = "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf"
    questions = ["What is this document about?"]

    try:
        answers = await run_hackrx_pipeline_logic(pdf_url, questions)
        print("\n--- Test Results ---")
        for i, (q, a) in enumerate(zip(questions, answers)):
            print(f"Q{i+1}: {q}")
            print(f"A{i+1}: {a}\n")
    except Exception as e:
        print(f"\n--- Test Failed ---", file=sys.stderr)
        print(f"Error: {e}", file=sys.stderr)

    print("--- Test finished ---")


if __name__ == "__main__":
    # To run the app:
    # uvicorn.run(app, host="0.0.0.0", port=8000)

    # To run the test:
    asyncio.run(test_pipeline())
