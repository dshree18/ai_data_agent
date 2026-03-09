import sys, os, json, re, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from prompts.collector_prompt import collector_prompt
from utils.models import CompanyData
from dotenv import load_dotenv

load_dotenv()

# ✅ MODELS
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
HF_MODEL   = os.getenv("HF_MODEL",   "meta-llama/Llama-3.2-3B-Instruct")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


# =========================
# LLM SETUPS
# =========================

def get_groq_llm():
    return ChatGroq(
        model=GROQ_MODEL,
        temperature=0.0,
        api_key=os.getenv("GROQ_API_KEY"),
        max_tokens=8000,
    )


def get_hf_llm():
    return ChatOpenAI(
        model=HF_MODEL,
        temperature=0.3,
        api_key=os.getenv("HF_API_KEY"),
        base_url="https://router.huggingface.co/v1",
        max_tokens=8000,
    )


def get_gemini_llm():
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        temperature=0.0,
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )


# =========================
# UTIL FUNCTIONS
# =========================

def extract_json(text: str) -> dict:
    if not text:
        raise ValueError("Empty response")

    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1)

    m2 = re.search(r"\{[\s\S]*\}", text)
    if m2:
        text = m2.group(0)
    
    # Try to fix truncated JSON by finding balanced braces
    text = text.strip()
    if text.count('{') > text.count('}'):
        # Find the last complete object by counting braces
        stack = []
        start_idx = None
        for i, c in enumerate(text):
            if c == '{':
                if start_idx is None:
                    start_idx = i
                stack.append(c)
            elif c == '}':
                if stack:
                    stack.pop()
                    if not stack and start_idx is not None:
                        # Found balanced braces
                        text = text[:i+1]
                        break
    
    return json.loads(text)


def save_agent_json(data: CompanyData, company_name: str, num: int, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    safe = "".join(c if c.isalnum() else "_" for c in company_name)
    path = os.path.join(output_dir, f"{safe}_agent{num}.json")

    with open(path, "w") as f:
        json.dump(data.model_dump(), f, indent=2)

    return path


# =========================
# AGENT RUNNERS
# =========================

def run_single_agent(num: int, name: str, llm, company_name: str, output_dir: str) -> CompanyData | None:
    print(f"  LLM {num} ({name}) collecting...")
    
    max_attempts = 3
    delay = 2.0
    
    for attempt in range(1, max_attempts + 1):
        try:
            messages = collector_prompt.format_messages(company_name=company_name)
            response = llm.invoke(messages)
            raw = response.content if hasattr(response, "content") else str(response)
            result_data = extract_json(raw)
            result = CompanyData(**result_data)

            path = save_agent_json(result, company_name, num, output_dir)

            print(f"  OK: LLM {num} ({name}) -> {result.coverage_pct()}% -> {os.path.basename(path)}")
            return result

        except (json.JSONDecodeError, ValueError) as e:
            if attempt < max_attempts:
                print(f"    [RETRY] LLM {num} attempt {attempt}/{max_attempts} failed: {str(e)[:50]}. Retrying in {delay}s...")
                import time
                time.sleep(delay)
                delay *= 2.0  # exponential backoff
            else:
                print(f"  ERROR: LLM {num} ({name}) - JSON error: {str(e)[:60]}")
        except Exception as e:
            print(f"  ERROR: LLM {num} ({name}) - {str(e)[:80]}")
            break

    return None


def run_all_agents(company_name: str, output_dir: str = "output") -> list[CompanyData]:
    print(f"\n{'-'*55}")
    print(f"Agent 1 - Generation ({company_name})")
    print(f"{'-'*55}")

    results = []

    # ✅ LLM 1 — Groq
    groq_key = os.getenv("GROQ_API_KEY", "")
    if groq_key and "your_" not in groq_key:
        r = run_single_agent(1, f"Groq/{GROQ_MODEL}", get_groq_llm(), company_name, output_dir)
        if r:
            results.append(r)
    else:
        print("  SKIP: Groq - no GROQ_API_KEY")

    # ✅ LLM 2 — Hugging Face
    hf_key = os.getenv("HF_API_KEY", "")
    if hf_key and "your_" not in hf_key:
        r = run_single_agent(2, f"HuggingFace/{HF_MODEL}", get_hf_llm(), company_name, output_dir)
        if r:
            results.append(r)
    else:
        print("  SKIP: Hugging Face - no HF_API_KEY")

    # ✅ LLM 3 — Gemini
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if gemini_key and "your_" not in gemini_key:
        r = run_single_agent(3, f"Gemini/{GEMINI_MODEL}", get_gemini_llm(), company_name, output_dir)
        if r:
            results.append(r)
    else:
        print("  SKIP: Gemini - no GEMINI_API_KEY")

    print(f"{'-'*55}")
    print(f"  Total: {len(results)}/3 agents succeeded\n")

    return results