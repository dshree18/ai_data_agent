#!/usr/bin/env python3
"""
Retry Failed Fields Pipeline

Flow:
1. Run pytest ? collect failed fields
2. Re-run Agent 1 (Groq + HF) for ONLY failed fields
3. Agent 2 (Judge) consolidates
4. Update final JSON
5. Re-run pytest to confirm all pass

Usage:
    python retry_failed.py --company "Infosys"
    python retry_failed.py --company "Infosys" --max-retries 3
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from functools import wraps
from typing import Callable, Any, Optional, Tuple, Type
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.models import CompanyData
from utils.consolidator import get_coverage_report

OUTPUT_DIR = "output"


# =====================
# RETRY DECORATOR
# =====================

def retry_on_exception(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Tuple[Type[Exception], ...] = (Exception,)
):
    """
    Decorator to retry a function on specified exceptions.
    
    Args:
        max_attempts: Maximum number of retry attempts
        delay: Initial delay between retries in seconds
        backoff: Multiplier for delay after each retry
        exceptions: Tuple of exception types to catch and retry
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            current_delay = delay
            last_exception = None
            
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == max_attempts:
                        print(f"    [RETRY] {func.__name__} failed after {max_attempts} attempts: {str(e)[:50]}")
                        break
                    print(f"    [RETRY] {func.__name__} attempt {attempt}/{max_attempts} failed: {str(e)[:50]}. Retrying in {current_delay}s...")
                    time.sleep(current_delay)
                    current_delay *= backoff
            
            if last_exception:
                raise last_exception
        return wrapper
    return decorator


# ?? Step 1: Run pytest and collect failed fields ??????????????
def run_pytest_and_get_failures() -> list[str]:
    """Run pytest and extract which fields failed."""
    print("\n?? Running pytest...")
    result = subprocess.run(
        ["pytest", "tests/test_master.py", "-v", "--tb=short"],
        capture_output=True, text=True
    )

    failed_fields = []
    output = result.stdout + result.stderr

    # Print summary
    lines = output.split("\n")
    for line in lines:
        if "PASSED" in line or "FAILED" in line or "ERROR" in line or "passed" in line or "failed" in line:
            print(f"  {line}")

    # Extract failed field names from test output
    for line in lines:
        if "FAILED" in line:
            # Extract field name from parametrized tests like:
            # test_all_163_fields_exist[company_name]
            match = re.search(r'\[(\w+)\]', line)
            if match:
                field = match.group(1)
                if field in get_all_fields():
                    failed_fields.append(field)

    # Deduplicate
    failed_fields = list(set(failed_fields))

    if result.returncode == 0:
        print("\n? All tests passed! No retry needed.")
        return []

    # If specific fields detected from pytest, use those
    if failed_fields:
        print(f"\n? Failed fields from pytest: {len(failed_fields)} fields")
        return failed_fields[:50]  # Limit to 50 fields max per run

    # Otherwise check final JSON for null fields (but limit count)
    print(f"\n??  No specific test failures detected, checking final JSON for null fields...")
    null_fields = get_null_fields_from_final()
    
    if null_fields:
        # Limit to max 30 fields to avoid overwhelming LLM
        limited_fields = null_fields[:30]
        print(f"   Found {len(null_fields)} null fields, using first {len(limited_fields)}")
        return limited_fields

    return []


def get_all_fields() -> list[str]:
    return list(CompanyData.model_fields.keys())


def get_null_fields_from_final() -> list[str]:
    """Get null fields from the existing final JSON."""
    if not os.path.exists(OUTPUT_DIR):
        return []
    files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith("_final.json")]
    if not files:
        return []
    with open(os.path.join(OUTPUT_DIR, files[0])) as f:
        data = json.load(f)
    result = CompanyData(**data)
    return result.get_null_fields()


def load_final_json(company_name: str) -> CompanyData | None:
    """Load existing final JSON."""
    safe = "".join(c if c.isalnum() else "_" for c in company_name)
    path = os.path.join(OUTPUT_DIR, f"{safe}_final.json")
    if not os.path.exists(path):
        print(f"  ? Final JSON not found: {path}")
        return None
    with open(path) as f:
        return CompanyData(**json.load(f))


def save_final_json(data: CompanyData, company_name: str):
    """Save updated final JSON."""
    safe = "".join(c if c.isalnum() else "_" for c in company_name)
    path = os.path.join(OUTPUT_DIR, f"{safe}_final.json")
    with open(path, "w") as f:
        json.dump(data.model_dump(), f, indent=2)
    print(f"  ?? Updated: {path}")


# ?? Step 2: Build targeted prompt for failed fields only ??????
def build_retry_prompt(company_name: str, failed_fields: list[str]) -> str:
    field_list = "\n".join(f"  - {f}" for f in failed_fields)
    return f"""You are a business intelligence researcher.

Research the company "{company_name}" and provide ONLY the following specific fields.
These fields were missing or failed validation ? focus exclusively on these.

REQUIRED FIELDS:
{field_list}

IMPORTANT: Return ONLY valid JSON. No markdown, no explanation, no text before or after.
- Use double quotes for all strings and keys
- Always use commas after each key-value pair except the last one
- Use null for any field you cannot find reliable data for
- Do not include any trailing commas

Example format:
{{"field_name": "value", "another_field": null}}

Return ONLY the JSON object."""


# ?? Step 3: Re-run agents for failed fields only ??????????????
def retry_agents_for_fields(company_name: str, failed_fields: list[str]) -> dict:
    """Run Groq + HF on only the failed fields and return best values."""
    from langchain_groq import ChatGroq
    from langchain_core.messages import HumanMessage

    print(f"\n?? Retrying {len(failed_fields)} failed fields...")
    print(f"   Fields: {', '.join(failed_fields[:5])}{'...' if len(failed_fields) > 5 else ''}")

    # Batch fields to avoid overwhelming the LLM (max 30 per batch)
    BATCH_SIZE = 30
    all_results = {}
    
    for i in range(0, len(failed_fields), BATCH_SIZE):
        batch = failed_fields[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        total_batches = (len(failed_fields) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"\n   ?? Batch {batch_num}/{total_batches} ({len(batch)} fields)...")
        
        prompt = build_retry_prompt(company_name, batch)
        results = []

        # Groq retry
        groq_key = os.getenv("GROQ_API_KEY", "")
        if groq_key and "your_" not in groq_key:
            try:
                llm = ChatGroq(
                    model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0.0,
                    api_key=groq_key,
                    max_tokens=8000,  # Increased to prevent truncation
                )
                response = llm.invoke([HumanMessage(content=prompt)])
                raw = response.content if hasattr(response, 'content') else str(response)
                print(f"      Groq raw response (first 200 chars): {raw[:200]}...")
                data = extract_json(raw)
                if data:
                    results.append(("Groq", data))
                    filled = sum(1 for v in data.values() if v and str(v).strip().lower() not in {"null", "none", "n/a", "", "?"})
                    print(f"      ? Groq batch ? {filled} fields filled")
                else:
                    print(f"      ??  Groq returned empty JSON")
            except Exception as e:
                print(f"      ? Groq batch failed: {str(e)[:60]}")

        # HuggingFace retry
        hf_key = os.getenv("HF_API_KEY", "")
        if hf_key and "your_" not in hf_key and "hf_" in hf_key:
            try:
                from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
                ep = HuggingFaceEndpoint(
                    repo_id=os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"),
                    huggingfacehub_api_token=hf_key,
                    task="text-generation",
                    max_new_tokens=8000,  # Increased to prevent truncation
                    temperature=0.3,
                )
                llm = ChatHuggingFace(llm=ep)
                response = llm.invoke([HumanMessage(content=prompt)])
                raw = response.content if hasattr(response, 'content') else str(response)
                print(f"      HF raw response (first 200 chars): {raw[:200]}...")
                data = extract_json(raw)
                if data:
                    results.append(("HuggingFace", data))
                    filled = sum(1 for v in data.values() if v and str(v).strip().lower() not in {"null", "none", "n/a", "", "?"})
                    print(f"      ? HuggingFace batch ? {filled} fields filled")
                else:
                    print(f"      ??  HuggingFace returned empty JSON")
            except Exception as e:
                error_msg = str(e)
                if "Impersonate" in error_msg or "chrome_" in error_msg:
                    print(f"      ??  HuggingFace routing issue (browser impersonation)")
                else:
                    print(f"      ? HuggingFace batch failed: {error_msg[:60]}")

        # Gemini retry
        gemini_key = os.getenv("GEMINI_API_KEY", "")
        if gemini_key and "your_" not in gemini_key and gemini_key.startswith("AIza"):
            gemini_model = "gemini-2.5-flash"  # Use newer valid model
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                llm = ChatGoogleGenerativeAI(
                    model=gemini_model,
                    temperature=0.3,
                    google_api_key=gemini_key,
                    max_output_tokens=8000,  # Increased to prevent truncation
                    convert_system_message_to_human=True,
                )
                response = llm.invoke([HumanMessage(content=prompt)])
                raw = response.content if hasattr(response, 'content') else str(response)
                print(f"      Gemini raw response (first 200 chars): {raw[:200]}...")
                data = extract_json(raw)
                if data:
                    results.append(("Gemini", data))
                    filled = sum(1 for v in data.values() if v and str(v).strip().lower() not in {"null", "none", "n/a", "", "?"})
                    print(f"      ? Gemini batch ? {filled} fields filled")
                else:
                    print(f"      ??  Gemini returned empty JSON")
            except Exception as e:
                error_msg = str(e)
                if "404" in error_msg or "NOT_FOUND" in error_msg:
                    print(f"      ??  Gemini model not found")
                else:
                    print(f"      ? Gemini batch failed: {error_msg[:60]}")

        # Merge results from this batch
        for field in batch:
            for _, data in results:
                val = data.get(field)
                if val and str(val).strip().lower() not in {"null", "none", "n/a", "?", ""}:
                    all_results[field] = str(val).strip()
                    break

    print(f"\n  ?? Retry filled {len(all_results)}/{len(failed_fields)} fields")
    return all_results


def retry_with_duckduckgo(company_name: str, failed_fields: list[str]) -> dict:
    """Use DuckDuckGo to fill missing fields."""
    try:
        from utils.web_search import search_field
        results = {}
        for field in failed_fields:
            val = search_field(company_name, field)
            if val:
                results[field] = val
        return results
    except Exception:
        return {}


def extract_json(text: str) -> dict:
    """Extract JSON from LLM response with robust error handling for truncated responses."""
    import re
    import json
    
    if not text or not text.strip():
        return {}
    
    original_text = text
    
    # Try to extract JSON from markdown code blocks
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m: 
        text = m.group(1)
    
    # Find JSON object in text
    m2 = re.search(r"\{[\s\S]*\}", text)
    if m2: 
        text = m2.group(0)
    
    # Clean up the text
    text = text.strip()
    
    # Handle common issues
    # 1. Single-quoted strings (not valid JSON)
    text = re.sub(r"'([^'\\]*(?:\\.[^'\\]*)*)'", r'"\\1"', text)
    
    # 2. Trailing commas before } or ]
    text = re.sub(r",\s*([\]\}])", r"\1", text)
    
    # 3. Missing quotes around keys (simple cases)
    text = re.sub(r"(\w+):", r'"\\1":', text)
    
    # 4. Handle None/null inconsistencies
    text = re.sub(r":\s*None", r": null", text)
    
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        # Try to fix truncated JSON - close unclosed strings/objects
        print(f"    ??  JSON parse error: {str(e)[:50]}")
        
        # Try to fix common truncation issues
        fixed = text
        
        # If ends with an unclosed string, close it
        if fixed.count('"') % 2 == 1:
            fixed = fixed.rstrip() + '"'
        
        # Count braces - add missing closing braces
        open_braces = fixed.count('{')
        close_braces = fixed.count('}')
        while close_braces < open_braces:
            fixed += '}'
            close_braces += 1
        
        # Same for brackets
        open_brackets = fixed.count('[')
        close_brackets = fixed.count(']')
        while close_brackets < open_brackets:
            fixed += ']'
            close_brackets += 1
        
        try:
            result = json.loads(fixed)
            print(f"    ? Fixed truncated JSON")
            return result
        except:
            pass
        
        # Try to extract partial data - find complete key-value pairs
        try:
            # Find all complete "key": "value" patterns
            pattern = r'"([^"]+)":\s*(?:"([^"]*)"|(\d+)|(true|false)|(null))'
            matches = re.findall(pattern, text)
            result = {}
            for m in matches:
                key = m[0]
                if m[1]:  # string value
                    result[key] = m[1]
                elif m[2]:  # number
                    result[key] = int(m[2])
                elif m[3]:  # boolean
                    result[key] = m[3] == 'true'
                elif m[4]:  # null
                    result[key] = None
            if result:
                print(f"    ? Extracted {len(result)} partial fields")
                return result
        except:
            pass
        
        # Last resort: return empty dict
        return {}


# ?? Step 4: Update final JSON with retry results ??????????????
def update_final_json(company_name: str, retry_values: dict) -> CompanyData:
    """Merge retry values into existing final JSON."""
    current = load_final_json(company_name)
    if not current:
        print("  ? Cannot update ? final JSON not found")
        return None

    current_dict = current.model_dump()
    updated_count = 0

    for field, value in retry_values.items():
        if value and current_dict.get(field) is None:
            current_dict[field] = value
            updated_count += 1

    updated = CompanyData(**current_dict)
    save_final_json(updated, company_name)
    print(f"  ? Updated {updated_count} fields in final JSON")
    return updated


# ?? Step 5: Re-run pytest to confirm ?????????????????????????
def run_pytest_final() -> bool:
    """Run pytest again after retry."""
    print("\n?? Re-running pytest after retry...")
    result = subprocess.run(
        ["pytest", "tests/test_master.py", "-v", "--tb=short"],
        capture_output=True, text=True
    )
    lines = (result.stdout + result.stderr).split("\n")
    for line in lines:
        if "passed" in line or "failed" in line or "error" in line:
            print(f"  {line}")
    return result.returncode == 0


# ?? Main retry loop ???????????????????????????????????????????
def run_retry_pipeline(company_name: str, max_retries: int = 3):
    print(f"\n{'='*60}")
    print(f"  >> Retry Failed Fields Pipeline")
    print(f"  Company     : {company_name}")
    print(f"  Max Retries : {max_retries}")
    print(f"{'='*60}")

    for attempt in range(1, max_retries + 1):
        print(f"\n-- Attempt {attempt}/{max_retries} ---")

        # Step 1: Run pytest and get failed fields
        failed_fields = run_pytest_and_get_failures()

        if not failed_fields:
            print(f"\n?? All tests passing! No retry needed.")
            break

        print(f"\n?? {len(failed_fields)} fields to retry:")
        for f in failed_fields:
            print(f"   ? {f}")

        # Step 2: Re-run agents for only failed fields
        retry_values = retry_agents_for_fields(company_name, failed_fields)

        if not retry_values:
            print(f"\n??  No new values found in attempt {attempt}")
            continue

        # Step 3: Update final JSON
        updated = update_final_json(company_name, retry_values)
        if not updated:
            break

        # Step 4: Show new coverage
        report = get_coverage_report(updated)
        print(f"\n?? Coverage after retry {attempt}: {report['filled_fields']}/163 ({report['coverage_pct']}%)")

    # Final pytest run
    all_passed = run_pytest_final()

    print(f"\n{'='*60}")
    if all_passed:
        print(f"  ? ALL TESTS PASSING!")
    else:
        print(f"  ??  Some tests still failing ? may need manual review")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Retry Failed Fields Pipeline")
    parser.add_argument("--company", required=True, help="Company name")
    parser.add_argument("--max-retries", type=int, default=3, help="Max retry attempts")
    args = parser.parse_args()
    run_retry_pipeline(args.company, args.max_retries)


if __name__ == "__main__":
    main()
