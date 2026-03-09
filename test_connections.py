#!/usr/bin/env python3
import os
from dotenv import load_dotenv
load_dotenv()

def test_groq():
    key = os.getenv("GROQ_API_KEY", "")
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    if not key or "your_" in key:
        print(f"  [--] {'Groq':16} - skipped (set GROQ_API_KEY in .env)"); return
    try:
        from langchain_groq import ChatGroq
        ChatGroq(model=model, api_key=key).invoke("Reply: OK")
        print(f"  [OK] {'Groq':16} - connected ({model})")
    except Exception as e:
        print(f"  [X] {'Groq':16} - {str(e)[:80]}")

def test_huggingface():
    key = os.getenv("HF_API_KEY", "")
    model = os.getenv("HF_MODEL", "meta-llama/Llama-3.2-3B-Instruct")
    if not key or "your_" in key:
        print(f"  [--] {'Hugging Face':16} - skipped (set HF_TOKEN in .env)"); return
    try:
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
        ep = HuggingFaceEndpoint(repo_id=model, huggingfacehub_api_token=key, task="text-generation", max_new_tokens=10)
        ChatHuggingFace(llm=ep).invoke("Reply: OK")
        print(f"  [OK] {'Hugging Face':16} - connected ({model})")
    except Exception as e:
        print(f"  [X] {'Hugging Face':16} - {str(e)[:80]}")

def test_gemini():
    key = os.getenv("GEMINI_API_KEY", "")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    if not key or "your_" in key:
        print(f"  [--] {'Gemini':16} - skipped (set GEMINI_API_KEY in .env)"); return
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        ChatGoogleGenerativeAI(model=model, google_api_key=key).invoke("Reply: OK")
        print(f"  [OK] {'Gemini':16} - connected ({model})")
    except Exception as e:
        print(f"  [X] {'Gemini':16} - {str(e)[:80]}")

def test_duckduckgo():
    try:
        from ddgs import DDGS
        results = list(DDGS().text("Infosys company", max_results=1))
        print(f"  [OK] {'DuckDuckGo':16} - working (no API key needed)")
    except ImportError:
        print(f"  [i] {'DuckDuckGo':16} - run: pip install ddgs")
    except Exception as e:
        print(f"  [X] {'DuckDuckGo':16} - {str(e)[:60]}")

def test_pydantic():
    try:
        from utils.models import CompanyData
        # Test model loads
        print(f"  [OK] {'Pydantic':16} - {len(CompanyData.model_fields)} fields loaded")
        # Test validation - create and validate data
        test_data = CompanyData(company_name="TestCorp")
        validated = test_data.model_dump()
        print(f"  [OK] {'Validation':16} - model validation works")
        # Test with sample data
        sample = {"company_name": "Test", "industry": "Tech", "website_url": "https://test.com"}
        validated = CompanyData(**sample)
        print(f"  [OK] {'Data validation':16} - accepts valid data")
    except Exception as e:
        print(f"  [X] {'Pydantic':16} - {e}")

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  AI Data Agent — Connection Tests")
    print("="*55 + "\n")
    print("[ Agent 1 — Generation ]")
    test_groq()
    test_huggingface()
    test_gemini()
    print("\n[ Agent 2 — Consolidation Judge ]")
    test_groq()
    print("\n[ Web Search ]")
    test_duckduckgo()
    print("\n[ Validation ]")
    test_pydantic()
    print("\n" + "="*55)
    print("  Run: python main.py --company 'Infosys'")
    print("  Run: pytest tests/test_master.py -v")
    print("="*55 + "\n")
