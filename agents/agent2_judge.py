import os
import json
import re
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from utils.models import CompanyData
from dotenv import load_dotenv

load_dotenv()

JUDGE_SYSTEM = """You are an expert data quality judge and business intelligence validator.

You will receive 2 JSON outputs about the same company — one from Groq and one from Together AI.
Your job is to produce ONE final consolidated JSON by picking the BEST value for each field.

RULES FOR PICKING THE BEST VALUE:
1. Prefer the most specific and detailed value over vague ones
2. Prefer longer, more descriptive text for qualitative fields
3. Prefer values that appear in both sources (consensus)
4. For numeric/rating fields, prefer the most precise value
5. If one source has a value and other has null, use the available value
6. If both sources have null, keep it null
7. Never hallucinate or invent new information

Return ONLY a valid JSON object with all 163 keys. No markdown, no explanation."""


def format_sources(results: list[CompanyData]) -> str:
    labels = ["Groq Output", "Together AI Output"]
    sources = []
    for i, result in enumerate(results):
        label = labels[i] if i < len(labels) else f"Source {i+1}"
        data = {k: v for k, v in result.model_dump().items() if v is not None}
        sources.append(f"{label}:\n{json.dumps(data, indent=2)}")
    return "\n\n".join(sources)


def extract_json(text: str) -> dict:
    if not text:
        raise ValueError("Empty response")
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        text = match.group(1)
    match2 = re.search(r"\{[\s\S]*\}", text)
    if match2:
        text = match2.group(0)
    return json.loads(text.strip())


def save_final_json(data: CompanyData, company_name: str, output_dir: str = "output") -> str:
    os.makedirs(output_dir, exist_ok=True)
    safe = "".join(c if c.isalnum() else "_" for c in company_name)
    filepath = os.path.join(output_dir, f"{safe}_final.json")
    with open(filepath, "w") as f:
        json.dump(data.model_dump(), f, indent=2)
    return filepath


def run_judge(company_name: str, results: list[CompanyData], output_dir: str = "output") -> CompanyData:
    print(f"{'-'*55}")
    print(f"Agent 2 - Consolidation (Groq Judge)")
    print(f"{'-'*55}")

    if len(results) == 1:
        print("  ℹ️  Only 1 source available — using direct result.")
        filepath = save_final_json(results[0], company_name, output_dir)
        print(f"  💾 Saved: {os.path.basename(filepath)}")
        return results[0]

    # Judge uses Groq — always available
    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0.0,
        api_key=os.getenv("GROQ_API_KEY"),
        max_tokens=8000,
    )

    sources_text = format_sources(results)
    human_text = f"""Company: {company_name}

You have {len(results)} JSON sources to consolidate:

{sources_text}

Produce ONE final consolidated JSON with the best value for each of the 163 fields.
Return only the JSON object starting with a curly brace."""

    try:
        messages = [
            SystemMessage(content=JUDGE_SYSTEM),
            HumanMessage(content=human_text),
        ]
        response = llm.invoke(messages)
        raw = response.content if hasattr(response, "content") else str(response)
        data_dict = extract_json(raw)
        consolidated = CompanyData(**data_dict)
        filepath = save_final_json(consolidated, company_name, output_dir)
        print(f"  OK: Consolidated -> {consolidated.coverage_pct()}% coverage -> saved: {os.path.basename(filepath)}")
        return consolidated

    except Exception as e:
        print(f"  ⚠️  Judge failed ({str(e)[:60]}), falling back to simple merge...")
        from utils.consolidator import consolidate_company_data
        merged = consolidate_company_data(results)
        filepath = save_final_json(merged, company_name, output_dir)
        print(f"  💾 Saved: {os.path.basename(filepath)}")
        return merged
