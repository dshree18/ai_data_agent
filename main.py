#!/usr/bin/env python3
"""
AI Data Agent - Full Pipeline

Flow:
  Agent 1 (Generation):
    ├── Groq    → company_agent1.json
    └── Together → company_agent2.json
          ↓
  Agent 2 (Consolidation - Groq Judge):
    └── company_final.json
          ↓
  DuckDuckGo → fills missing fields
          ↓
  Pydantic validation → Excel + JSON
          ↓
  Pytest tests

Usage:
    python main.py --company "Infosys"
    python main.py --batch "Infosys,TCS,Wipro"
    python main.py --company "Infosys" --no-search
"""

import argparse
import json
import os
from agents.agent1_collector import run_all_agents
from agents.agent2_judge import run_judge
from utils.excel_writer import write_company_excel
from utils.consolidator import get_coverage_report, compare_results


def run_pipeline(
    company_name: str,
    no_search: bool = False,
    output_dir: str = "output"
):
    safe = "".join(c if c.isalnum() else "_" for c in company_name)

    print(f"\n{'='*60}")
    print(f"  AI Data Agent - Full Pipeline")
    print(f"  Company : {company_name}")
    print(f"  Output  : {output_dir}/")
    print(f"{'='*60}")

    # ── Step 1: Agent 1 — Generation ─────────────────────────
    agent1_results = run_all_agents(company_name, output_dir)

    if not agent1_results:
        print("ERROR: All generation agents failed. Check your API keys in .env")
        return None

    # ── Step 2: Coverage comparison ───────────────────────────
    comparison = compare_results(agent1_results)
    labels = ["Groq", "HuggingFace", "Gemini"]
    files  = [f"{safe}_agent1.json", f"{safe}_agent2.json", f"{safe}_agent3.json"]
    print("Generation Coverage:")
    for i, (agent, stats) in enumerate(comparison.items()):
        label = labels[i] if i < len(labels) else agent
        fname = files[i] if i < len(files) else ""
        print(f"   {label:12} -> {stats['filled']:3}/163 ({stats['coverage_pct']:5}%) -> {fname}")

    # ── Step 3: Agent 2 — Consolidation ──────────────────────
    final = run_judge(company_name, agent1_results, output_dir)

    # ── Step 4: DuckDuckGo — Fill missing fields ──────────────
    if not no_search:
        missing = len(final.get_null_fields())
        if missing > 0:
            print(f"\nWeb Search - filling {missing} missing fields...")
            try:
                from utils.web_search import fill_missing_fields
                final = fill_missing_fields(final, company_name)
                # Re-save final after web search
                import json as _json
                fpath = os.path.join(output_dir, f"{safe}_final.json")
                with open(fpath, "w") as f:
                    _json.dump(final.model_dump(), f, indent=2)
            except ImportError:
                print("  ⚠️  Run: pip install ddgs")
        else:
            print("\nAll fields filled - skipping web search")

    # ── Step 5: Excel export ──────────────────────────────────
    excel_path = write_company_excel(final, output_dir=output_dir)

    # ── Step 6: Final summary ─────────────────────────────────
    report = get_coverage_report(final)
    print(f"\n{'='*60}")
    print(f"  Output Files:")
    print(f"{'-'*60}")
    print(f"  {safe}_agent1.json   <- Groq raw output")
    print(f"  {safe}_agent2.json   <- HuggingFace raw output")
    print(f"  {safe}_agent3.json   <- Gemini raw output")
    print(f"  {safe}_final.json    <- consolidated output")
    print(f"  {safe}_data.xlsx     <- Excel report")
    print(f"{'-'*60}")
    print(f"  Final Coverage: {report['filled_fields']}/163 ({report['coverage_pct']}%)")
    if report["missing"]:
        print(f"  Missing: {', '.join(report['missing'])}")
    print(f"{'-'*60}")
    print(f"  Run tests: pytest tests/test_master.py -v")
    print(f"{'='*60}\n")
    return final


def main():
    parser = argparse.ArgumentParser(description="AI Data Agent")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--company", type=str, help="Single company name")
    group.add_argument("--batch",   type=str, help="Comma-separated companies")
    parser.add_argument("--no-search",  action="store_true", help="Skip DuckDuckGo search")
    parser.add_argument("--output-dir", type=str, default="output")

    args = parser.parse_args()

    if args.company:
        run_pipeline(args.company, args.no_search, args.output_dir)
    elif args.batch:
        companies = [c.strip() for c in args.batch.split(",")]
        for company in companies:
            run_pipeline(company, args.no_search, args.output_dir)


if __name__ == "__main__":
    main()
