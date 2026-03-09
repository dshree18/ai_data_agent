import json
import re
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from utils.models import CompanyData


def extract_json(text: str) -> dict:
    """Extract JSON from LLM response, handles markdown code blocks."""
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        text = match.group(1)
    # Find JSON object in text
    match2 = re.search(r"\{[\s\S]*\}", text)
    if match2:
        text = match2.group(0)
    return json.loads(text.strip())


def call_llm_structured(
    llm: BaseChatModel,
    prompt_template,
    input_vars: dict,
) -> CompanyData:
    """
    Calls LLM and parses response into CompanyData.
    Uses raw JSON parsing for better compatibility across providers.
    """
    # Try structured output first (works well with Groq)
    try:
        structured_llm = llm.with_structured_output(CompanyData)
        chain = prompt_template | structured_llm
        result = chain.invoke(input_vars)
        # Check if we got meaningful data
        data_dict = result.model_dump()
        filled = sum(1 for v in data_dict.values() if v is not None)
        if filled > 5:
            return result
        # If too few fields filled, fall through to raw JSON
        print("  ⚠️  Structured output returned too few fields, trying raw JSON...")
    except Exception as e:
        print(f"  ⚠️  Structured output failed ({str(e)[:60]}), trying raw JSON...")

    # Fallback: raw JSON parsing (works better with Gemini, OpenRouter)
    chain = prompt_template | StrOutputParser()
    raw_text = chain.invoke(input_vars)
    try:
        data_dict = extract_json(raw_text)
        return CompanyData(**data_dict)
    except Exception as e:
        print(f"  ⚠️  JSON parse failed: {e}")
        # Last resort: return whatever we can
        return CompanyData(company_name=input_vars.get("company_name"))


def call_llm_raw(
    llm: BaseChatModel,
    prompt_template,
    input_vars: dict,
) -> dict:
    """Calls LLM and returns raw JSON dict."""
    chain = prompt_template | StrOutputParser()
    raw_text = chain.invoke(input_vars)
    return extract_json(raw_text)
