from utils.models import CompanyData


def consolidate_company_data(results: list[CompanyData]) -> CompanyData:
    """
    Simple consolidation fallback:
    Takes first non-null value for each field across all results.
    Results should be sorted by confidence (best first).
    """
    if not results:
        raise ValueError("No results to consolidate")
    if len(results) == 1:
        return results[0]

    base = results[0].model_dump()
    for result in results[1:]:
        candidate = result.model_dump()
        for key, val in candidate.items():
            if base.get(key) is None and val is not None:
                base[key] = val

    return CompanyData(**base)


def get_coverage_report(data: CompanyData) -> dict:
    data_dict = data.model_dump()
    total = len(data_dict)
    filled = sum(1 for v in data_dict.values() if v is not None)
    null_fields = [k for k, v in data_dict.items() if v is None]
    return {
        "total_fields": total,
        "filled_fields": filled,
        "null_fields": len(null_fields),
        "coverage_pct": round(filled / total * 100, 1),
        "missing": null_fields,
    }


def compare_results(results: list[CompanyData]) -> dict:
    """Compare coverage across multiple agent results."""
    comparison = {}
    for i, result in enumerate(results, 1):
        report = get_coverage_report(result)
        comparison[f"agent_{i}"] = {
            "filled": report["filled_fields"],
            "coverage_pct": report["coverage_pct"],
        }
    return comparison
