#!/usr/bin/env python3
"""
=============================================================
LangGraph Agent — AI Data Agent
=============================================================
Graph Flow:
  __start__
      ↓
  init_state
      ↓
  generate_groq ──────────────────────┐
  generate_gemini ─────────────────── │ (parallel)
  generate_huggingface ───────────────┘
      ↓
  quorum_check   ← do 2/3 LLMs agree?
      ↓
  finalize       ← consolidate + save JSON + Excel
      ↓
  pytest_check   ← run pytest, collect failed fields
      ↓
  repair         ← retry only failed fields (loop back)
      ↓
  __end__

Usage:
    python langgraph_agent.py --company "Infosys"
    python langgraph_agent.py --company "TCS" --max-repairs 3
=============================================================
"""

import argparse
import json
import os
import re
import subprocess
import sys
from typing import Any, Optional
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage

from utils.models import CompanyData
from utils.consolidator import consolidate_company_data, get_coverage_report

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================
# GRAPH STATE — matches teammate's LangSmith schema
# =============================================================
class AgentState(TypedDict):
    company_name:        str
    required_fields:     list[str]
    provider_order:      list[str]
    raw_outputs:         dict[str, dict]   # {provider: raw_json}
    validated_outputs:   dict[str, dict]   # {provider: cleaned_json}
    provider_errors:     dict[str, str]    # {provider: error_msg}
    repair_attempts:     int
    consolidated_output: dict              # final merged data
    pydantic_report:     dict              # coverage report
    pytest_report:       dict              # pytest results
    pytest_failed_fields: list[str]        # fields that failed pytest


# =============================================================
# HELPERS
# =============================================================
def safe_name(company_name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in company_name)


def extract_json(text: str) -> dict:
    if not text:
        raise ValueError("Empty response")
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1)
    m2 = re.search(r"\{[\s\S]*\}", text)
    if m2:
        text = m2.group(0)
    return json.loads(text.strip())


def build_prompt(company_name: str, fields: list[str] = None) -> str:
    """Build LLM prompt — full 163 fields or specific failed fields."""
    if fields:
        field_list = "\n".join(f"  - {f}" for f in fields)
        return f"""You are a business intelligence researcher.

Research the company "{company_name}" and provide ONLY these specific fields:
{field_list}

Return ONLY a JSON object with these fields as keys.
Use null for any field you cannot find reliable data for.
No markdown, no explanation — just the JSON."""
    else:
        return f"""You are a business intelligence researcher.

Research the company "{company_name}" and return a JSON object with ALL of these fields.
Use null for fields where data is unavailable.
Return ONLY valid JSON — no markdown, no explanation.

Fields required:
company_name, short_name, logo_url, category, year_of_incorporation,
overview_of_company, nature_of_company, company_headquarters,
countries_operating_in, number_of_offices_beyond_hq, office_locations,
employee_size, hiring_velocity, employee_turnover, average_retention_tenure,
pain_points_being_addressed, focus_sectors_industries, services_offerings_products,
top_customers_by_client_segments, core_value_proposition, vision, mission,
values, unique_differentiators, competitive_advantages, weaknesses_gaps_in_offering,
key_challenges_and_unmet_needs, key_competitors, technology_partners,
interesting_facts, recent_news, website_url, quality_of_website, website_rating,
website_traffic_rank, social_media_followers_combined, glassdoor_rating,
indeed_rating, google_reviews_rating, linkedin_profile_url, twitter_x_handle,
facebook_page_url, instagram_page_url, ceo_name, ceo_linkedin_url,
key_business_leaders, warm_introduction_pathways, decision_maker_accessibility,
company_contact_email, company_phone_number, primary_contact_person_name,
primary_contact_person_title, primary_contact_person_email,
primary_contact_person_phone_number, awards_recognitions, brand_sentiment_score,
event_participation, regulatory_compliance_status, legal_issues_controversies,
annual_revenues, annual_profits, revenue_mix, company_valuation,
year_over_year_growth_rate, profitability_status, market_share_percent,
key_investors_backers, recent_funding_rounds, total_capital_raised,
esg_practices_or_ratings, sales_motion, customer_acquisition_cost_cac,
customer_lifetime_value_clv, cac_ltv_ratio, churn_rate, net_promoter_score_nps,
customer_concentration_risk, burn_rate, runway, burn_multiplier,
intellectual_property, rd_investment, ai_ml_adoption_level, tech_stack_tools_used,
cybersecurity_posture, supply_chain_dependencies, geopolitical_risks, macro_risks,
diversity_metrics, remote_work_policy, training_development_spend,
partnership_ecosystem, exit_strategy_history, carbon_footprint_environmental_impact,
ethical_sourcing_practices, benchmark_vs_peers, future_projections,
strategic_priorities, industry_associations_memberships,
case_studies_public_success_stories, go_to_market_strategy, innovation_roadmap,
product_pipeline, board_of_directors_advisors, company_introduction_marketing_videos,
customer_testimonial, industry_benchmark_technology_adoption_rating,
total_addressable_market_tam, serviceable_addressable_market_sam,
serviceable_obtainable_market_som, work_culture, manager_quality,
psychological_safety, feedback_culture, diversity_inclusion, ethical_standards,
typical_working_hours, overtime_expectations, weekend_work,
remote_hybrid_on_site_flexibility, leave_policy, burnout_risk,
central_vs_peripheral_location, public_transport_access,
cab_availability_company_cab_policy, commute_time_from_airport, office_zone_type,
area_safety, company_safety_policies, office_infrastructure_safety,
emergency_response_preparedness, health_support, onboarding_training_quality,
learning_culture, exposure_quality, mentorship_availability, internal_mobility,
promotion_clarity, tools_technology_access, role_clarity, early_ownership,
work_impact, execution_vs_thinking_balance, automation_level,
cross_functional_exposure, company_maturity, brand_value, client_quality,
layoff_history, fixed_vs_variable_pay, bonus_predictability,
esops_long_term_incentives, family_health_insurance, relocation_support,
lifestyle_wellness_benefits, exit_opportunities, skill_relevance,
external_recognition, network_strength, global_exposure, mission_clarity,
sustainability_csr, crisis_behavior"""


# =============================================================
# NODE 1 — init_state
# =============================================================
def init_state(state: AgentState) -> AgentState:
    print(f"\n{'='*60}")
    print(f"  🚀 LangGraph Agent Starting")
    print(f"  Company: {state['company_name']}")
    print(f"{'='*60}")

    return {
        **state,
        "provider_order":      ["groq", "gemini", "huggingface"],
        "required_fields":     list(CompanyData.model_fields.keys()),
        "raw_outputs":         {},
        "validated_outputs":   {},
        "provider_errors":     {},
        "repair_attempts":     0,
        "consolidated_output": {},
        "pydantic_report":     {},
        "pytest_report":       {},
        "pytest_failed_fields": [],
    }


# =============================================================
# NODE 2 — generate_groq
# =============================================================
def generate_groq(state: AgentState) -> AgentState:
    print(f"\n  🤖 Node: generate_groq")
    raw_outputs     = dict(state.get("raw_outputs", {}))
    validated       = dict(state.get("validated_outputs", {}))
    errors          = dict(state.get("provider_errors", {}))
    failed_fields   = state.get("pytest_failed_fields", [])

    groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key or "your_" in groq_key:
        print(f"  ⏭️  Groq skipped — no API key")
        errors["groq"] = "No API key"
        return {**state, "provider_errors": errors}

    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=0.0,
            api_key=groq_key,
            max_tokens=8000,
        )
        prompt  = build_prompt(state["company_name"], failed_fields or None)
        resp    = llm.invoke([HumanMessage(content=prompt)])
        data    = extract_json(resp.content)
        result  = CompanyData(**data)
        raw_outputs["groq"]   = data
        validated["groq"]     = result.model_dump()
        print(f"  ✅ Groq → {result.coverage_pct()}% coverage")
    except Exception as e:
        errors["groq"] = str(e)[:80]
        print(f"  ❌ Groq error: {str(e)[:60]}")

    return {**state, "raw_outputs": raw_outputs,
            "validated_outputs": validated, "provider_errors": errors}


# =============================================================
# NODE 3 — generate_gemini
# =============================================================
def generate_gemini(state: AgentState) -> AgentState:
    print(f"\n  🤖 Node: generate_gemini")
    raw_outputs   = dict(state.get("raw_outputs", {}))
    validated     = dict(state.get("validated_outputs", {}))
    errors        = dict(state.get("provider_errors", {}))
    failed_fields = state.get("pytest_failed_fields", [])

    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if not gemini_key or "your_" in gemini_key:
        print(f"  ⏭️  Gemini skipped — no API key")
        errors["gemini"] = "No API key"
        return {**state, "provider_errors": errors}

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp"),
            temperature=0.3,
            google_api_key=gemini_key,
            max_output_tokens=8000,
            convert_system_message_to_human=True,
        )
        prompt  = build_prompt(state["company_name"], failed_fields or None)
        resp    = llm.invoke([HumanMessage(content=prompt)])
        
        # Handle empty response with retry
        if not resp or not resp.content or resp.content.strip() == "":
            raise ValueError("Empty response from Gemini")
        
        data    = extract_json(resp.content)
        result  = CompanyData(**data)
        raw_outputs["gemini"]  = data
        validated["gemini"]    = result.model_dump()
        print(f"  ✅ Gemini → {result.coverage_pct()}% coverage")
    except Exception as e:
        errors["gemini"] = str(e)[:80]
        print(f"  ❌ Gemini error: {str(e)[:60]}")

    return {**state, "raw_outputs": raw_outputs,
            "validated_outputs": validated, "provider_errors": errors}


# =============================================================
# NODE 4 — generate_huggingface
# =============================================================
def generate_huggingface(state: AgentState) -> AgentState:
    print(f"\n  🤖 Node: generate_huggingface")
    raw_outputs   = dict(state.get("raw_outputs", {}))
    validated     = dict(state.get("validated_outputs", {}))
    errors        = dict(state.get("provider_errors", {}))
    failed_fields = state.get("pytest_failed_fields", [])

    hf_key = os.getenv("HF_API_KEY", "")
    if not hf_key or "your_" in hf_key or "hf_" not in hf_key:
        print(f"  ⏭️  HuggingFace skipped — no API key")
        errors["huggingface"] = "No API key"
        return {**state, "provider_errors": errors}

    try:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=os.getenv("HF_MODEL", "meta-llama/Llama-3.2-3B-Instruct"),
            temperature=0.3,
            api_key=hf_key,
            base_url="https://router.huggingface.co/v1",
            max_tokens=8000,
            timeout=300,
        )
        prompt  = build_prompt(state["company_name"], failed_fields or None)
        resp    = llm.invoke([HumanMessage(content=prompt)])
        
        # Handle empty response
        if not resp or not resp.content:
            raise ValueError("Empty response from HuggingFace")
        
        data    = extract_json(resp.content)
        result  = CompanyData(**data)
        raw_outputs["huggingface"]  = data
        validated["huggingface"]    = result.model_dump()
        print(f"  ✅ HuggingFace → {result.coverage_pct()}% coverage")
    except Exception as e:
        errors["huggingface"] = str(e)[:80]
        print(f"  ❌ HuggingFace error: {str(e)[:60]}")

    return {**state, "raw_outputs": raw_outputs,
            "validated_outputs": validated, "provider_errors": errors}


# =============================================================
# NODE 5 — quorum_check
# =============================================================
def quorum_check(state: AgentState) -> AgentState:
    print(f"\n  🔍 Node: quorum_check")
    validated = state.get("validated_outputs", {})
    errors    = state.get("provider_errors", {})

    succeeded = list(validated.keys())
    failed    = list(errors.keys())

    print(f"  ✅ Succeeded: {succeeded}")
    print(f"  ❌ Failed:    {failed}")
    print(f"  📊 Quorum:   {len(succeeded)}/3 providers")

    if len(succeeded) == 0:
        print(f"  ⚠️  No providers succeeded! Using empty output.")

    return {**state}


# =============================================================
# NODE 6 — finalize
# =============================================================
def finalize(state: AgentState) -> AgentState:
    print(f"\n  💾 Node: finalize")
    validated      = state.get("validated_outputs", {})
    company_name   = state["company_name"]

    # Consolidate all provider outputs — first wins on conflict
    sources = []
    for provider in ["groq", "gemini", "huggingface"]:
        if provider in validated:
            sources.append(CompanyData(**validated[provider]))

    if not sources:
        print(f"  ⚠️  No valid outputs to consolidate!")
        merged = CompanyData(company_name=company_name)
    else:
        merged = consolidate_company_data(sources)

    report = get_coverage_report(merged)
    print(f"  📊 Coverage: {report['filled_fields']}/163 ({report['coverage_pct']}%)")

    # Save final JSON
    safe  = safe_name(company_name)
    path  = os.path.join(OUTPUT_DIR, f"{safe}_final.json")
    with open(path, "w") as f:
        json.dump(merged.model_dump(), f, indent=2)
    print(f"  💾 Saved: {path}")

    # Save individual provider JSONs
    for provider, data in validated.items():
        num = {"groq": 1, "gemini": 2, "huggingface": 3}.get(provider, 9)
        p   = os.path.join(OUTPUT_DIR, f"{safe}_agent{num}.json")
        with open(p, "w") as f:
            json.dump(data, f, indent=2)

    return {
        **state,
        "consolidated_output": merged.model_dump(),
        "pydantic_report":     report,
    }


# =============================================================
# NODE 7 — pytest_check
# =============================================================
def pytest_check(state: AgentState) -> AgentState:
    print(f"\n  🧪 Node: pytest_check")

    result  = subprocess.run(
        ["pytest", "tests/test_master.py", "-v", "--tb=short"],
        capture_output=True, text=True
    )
    output  = result.stdout + result.stderr
    lines   = output.split("\n")

    # Collect failed fields
    failed_fields = []
    failed_tests  = []
    passed_tests  = []

    for line in lines:
        if "FAILED" in line:
            failed_tests.append(line.strip())
            # Extract field from parametrized test e.g. [company_name]
            m = re.search(r'\[(\w+)\]', line)
            if m:
                field = m.group(1)
                if field in CompanyData.model_fields:
                    failed_fields.append(field)
        elif "PASSED" in line:
            passed_tests.append(line.strip())

    # Also get null fields from final JSON if coverage test failed
    coverage_failed = any("coverage" in t.lower() for t in failed_tests)
    if coverage_failed:
        null_fields = get_null_fields_from_final(state["company_name"])
        failed_fields.extend(null_fields)
        failed_fields = list(set(failed_fields))

    pytest_report = {
        "passed":        len(passed_tests),
        "failed":        len(failed_tests),
        "failed_tests":  failed_tests,
        "all_passed":    result.returncode == 0,
    }

    print(f"  ✅ Passed: {len(passed_tests)}")
    print(f"  ❌ Failed: {len(failed_tests)}")
    if failed_fields:
        print(f"  🔧 Fields to repair: {len(failed_fields)}")

    return {
        **state,
        "pytest_report":        pytest_report,
        "pytest_failed_fields": failed_fields,
    }


def get_null_fields_from_final(company_name: str) -> list[str]:
    safe = safe_name(company_name)
    path = os.path.join(OUTPUT_DIR, f"{safe}_final.json")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        data = json.load(f)
    result = CompanyData(**data)
    return result.get_null_fields()


# =============================================================
# NODE 8 — repair
# =============================================================
def repair(state: AgentState) -> AgentState:
    attempts      = state.get("repair_attempts", 0) + 1
    failed_fields = state.get("pytest_failed_fields", [])
    company_name  = state["company_name"]

    print(f"\n  🔧 Node: repair (attempt {attempts})")
    print(f"  🔧 Repairing {len(failed_fields)} fields...")

    # Re-run LLMs for only failed fields
    repaired = {}

    # Try Groq
    groq_key = os.getenv("GROQ_API_KEY", "")
    if groq_key and "your_" not in groq_key:
        try:
            from langchain_groq import ChatGroq
            llm    = ChatGroq(
                model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                temperature=0.0,
                api_key=groq_key,
                max_tokens=4000,
            )
            prompt = build_prompt(company_name, failed_fields)
            resp   = llm.invoke([HumanMessage(content=prompt)])
            data   = extract_json(resp.content)
            for field, val in data.items():
                if val and field not in repaired:
                    repaired[field] = str(val).strip()
            print(f"  ✅ Groq repair → {len(repaired)} fields filled")
        except Exception as e:
            print(f"  ❌ Groq repair error: {str(e)[:60]}")

    # Try Gemini
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if gemini_key and "your_" not in gemini_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm    = ChatGoogleGenerativeAI(
                model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp"),
                temperature=0.3,
                google_api_key=gemini_key,
                max_output_tokens=4000,
            )
            prompt = build_prompt(company_name, failed_fields)
            resp   = llm.invoke([HumanMessage(content=prompt)])
            data   = extract_json(resp.content)
            for field, val in data.items():
                if val and field not in repaired:
                    repaired[field] = str(val).strip()
            print(f"  ✅ Gemini repair → {len(repaired)} fields filled")
        except Exception as e:
            print(f"  ❌ Gemini repair error: {str(e)[:60]}")

    # Update final JSON with repaired values
    safe    = safe_name(company_name)
    path    = os.path.join(OUTPUT_DIR, f"{safe}_final.json")
    current = {}
    if os.path.exists(path):
        with open(path) as f:
            current = json.load(f)

    updated_count = 0
    for field, value in repaired.items():
        if current.get(field) is None and value:
            current[field]  = value
            updated_count  += 1

    updated = CompanyData(**current)
    with open(path, "w") as f:
        json.dump(updated.model_dump(), f, indent=2)

    report = get_coverage_report(updated)
    print(f"  📊 Coverage after repair: {report['coverage_pct']}%")
    print(f"  💾 Updated {updated_count} fields")

    return {
        **state,
        "consolidated_output": updated.model_dump(),
        "pydantic_report":     report,
        "repair_attempts":     attempts,
        "pytest_failed_fields": [],  # reset — pytest_check will re-evaluate
    }


# =============================================================
# ROUTING LOGIC
# =============================================================
def should_repair(state: AgentState) -> str:
    """After pytest_check — repair or end?"""
    pytest_report  = state.get("pytest_report", {})
    repair_attempts = state.get("repair_attempts", 0)
    max_repairs    = state.get("max_repairs", 3)

    all_passed = pytest_report.get("all_passed", False)
    failed     = pytest_report.get("failed", 0)

    if all_passed:
        print(f"\n  🎉 All tests passing! Going to END.")
        return "end"
    elif repair_attempts >= max_repairs:
        print(f"\n  ⚠️  Max repairs ({max_repairs}) reached. Going to END.")
        return "end"
    elif failed > 0:
        print(f"\n  🔧 {failed} tests failed. Going to REPAIR.")
        return "repair"
    else:
        return "end"


# =============================================================
# BUILD GRAPH
# =============================================================
def build_graph(max_repairs: int = 3):
    graph = StateGraph(AgentState)

    # Add all nodes
    graph.add_node("init_state",          init_state)
    graph.add_node("generate_groq",       generate_groq)
    graph.add_node("generate_gemini",     generate_gemini)
    graph.add_node("generate_huggingface",generate_huggingface)
    graph.add_node("quorum_check",        quorum_check)
    graph.add_node("finalize",            finalize)
    graph.add_node("pytest_check",        pytest_check)
    graph.add_node("repair",              repair)

    # Entry point
    graph.set_entry_point("init_state")

    # Linear flow
    graph.add_edge("init_state",           "generate_groq")
    graph.add_edge("generate_groq",        "generate_gemini")
    graph.add_edge("generate_gemini",      "generate_huggingface")
    graph.add_edge("generate_huggingface", "quorum_check")
    graph.add_edge("quorum_check",         "finalize")
    graph.add_edge("finalize",             "pytest_check")

    # Conditional: repair loop or end
    graph.add_conditional_edges(
        "pytest_check",
        should_repair,
        {
            "repair": "repair",
            "end":    END,
        }
    )

    # After repair → go back to pytest_check
    graph.add_edge("repair", "pytest_check")

    return graph.compile()


# =============================================================
# MAIN
# =============================================================
def run(company_name: str, max_repairs: int = 3):
    app = build_graph(max_repairs)

    initial_state: AgentState = {
        "company_name":         company_name,
        "required_fields":      [],
        "provider_order":       [],
        "raw_outputs":          {},
        "validated_outputs":    {},
        "provider_errors":      {},
        "repair_attempts":      0,
        "consolidated_output":  {},
        "pydantic_report":      {},
        "pytest_report":        {},
        "pytest_failed_fields": [],
        "max_repairs":          max_repairs,
    }

    print(f"\n🚀 Running LangGraph for: {company_name}")
    final_state = app.invoke(initial_state)

    # Print final summary
    print(f"\n{'='*60}")
    print(f"  📊 FINAL SUMMARY")
    print(f"{'='*60}")
    report = final_state.get("pydantic_report", {})
    pytest = final_state.get("pytest_report", {})
    print(f"  Company      : {company_name}")
    print(f"  Coverage     : {report.get('coverage_pct', 0)}%")
    print(f"  Fields filled: {report.get('filled_fields', 0)}/163")
    print(f"  Pytest passed: {pytest.get('passed', 0)}")
    print(f"  Pytest failed: {pytest.get('failed', 0)}")
    print(f"  Repair runs  : {final_state.get('repair_attempts', 0)}")
    print(f"  Output file  : output/{safe_name(company_name)}_final.json")
    print(f"{'='*60}\n")

    return final_state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LangGraph AI Data Agent")
    parser.add_argument("--company",      required=True, help="Company name")
    parser.add_argument("--max-repairs",  type=int, default=3, help="Max repair attempts")
    args = parser.parse_args()
    run(args.company, args.max_repairs)