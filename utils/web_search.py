"""
DuckDuckGo Web Search utility.
No API key needed — completely free.
Used to fill missing fields after LLM agents run.
"""
from ddgs import DDGS
from utils.models import CompanyData


# Maps each missing field to a search query template
FIELD_SEARCH_QUERIES = {
    # Identity
    "logo_url":                              "{company} official logo png",
    "year_of_incorporation":                 "{company} year founded incorporated",
    "overview_of_company":                   "{company} company overview about",
    "nature_of_company":                     "{company} public private listed company type",

    # Location
    "company_headquarters":                  "{company} headquarters location address",
    "countries_operating_in":                "{company} countries operations global presence",
    "number_of_offices_beyond_hq":           "{company} number of offices worldwide",
    "office_locations":                      "{company} office locations cities",

    # HR
    "employee_size":                         "{company} total number of employees 2024",
    "hiring_velocity":                       "{company} hiring growth recruitment 2024",
    "employee_turnover":                     "{company} employee attrition turnover rate",
    "average_retention_tenure":              "{company} average employee tenure retention",

    # Business
    "pain_points_being_addressed":           "{company} problems solving customer pain points",
    "focus_sectors_industries":              "{company} focus industries sectors verticals",
    "services_offerings_products":           "{company} products services offerings",
    "top_customers_by_client_segments":      "{company} top clients customers list",
    "core_value_proposition":                "{company} value proposition why choose",
    "vision":                                "{company} vision statement",
    "mission":                               "{company} mission statement",
    "values":                                "{company} company values culture",
    "unique_differentiators":                "{company} unique differentiators competitive edge",
    "competitive_advantages":                "{company} competitive advantages strengths",
    "weaknesses_gaps_in_offering":           "{company} weaknesses gaps challenges",
    "key_challenges_and_unmet_needs":        "{company} key challenges unmet needs",
    "key_competitors":                       "{company} main competitors rivals",
    "technology_partners":                   "{company} technology partners ecosystem",
    "interesting_facts":                     "{company} interesting facts history milestones",
    "recent_news":                           "{company} latest news 2024 2025",

    # Web & Social
    "website_url":                           "{company} official website",
    "website_traffic_rank":                  "{company} website traffic rank alexa similarweb",
    "social_media_followers_combined":       "{company} social media followers linkedin twitter",
    "glassdoor_rating":                      "{company} glassdoor rating reviews",
    "indeed_rating":                         "{company} indeed rating reviews",
    "google_reviews_rating":                 "{company} google reviews rating",
    "linkedin_profile_url":                  "{company} linkedin company page",
    "twitter_x_handle":                      "{company} twitter X handle official",
    "facebook_page_url":                     "{company} facebook official page",
    "instagram_page_url":                    "{company} instagram official page",

    # Leadership
    "ceo_name":                              "{company} CEO name 2024",
    "ceo_linkedin_url":                      "{company} CEO linkedin profile",
    "key_business_leaders":                  "{company} leadership team executives",
    "board_of_directors_advisors":           "{company} board of directors advisors",

    # Brand
    "awards_recognitions":                   "{company} awards recognitions achievements",
    "brand_sentiment_score":                 "{company} brand reputation sentiment",
    "event_participation":                   "{company} events conferences participation 2024",
    "regulatory_compliance_status":          "{company} regulatory compliance certifications",
    "legal_issues_controversies":            "{company} legal issues controversies lawsuits",

    # Financials
    "annual_revenues":                       "{company} annual revenue 2024",
    "annual_profits":                        "{company} annual profit net income 2024",
    "revenue_mix":                           "{company} revenue breakdown segments",
    "company_valuation":                     "{company} valuation market cap 2024",
    "year_over_year_growth_rate":            "{company} revenue growth rate YoY 2024",
    "profitability_status":                  "{company} profitable EBITDA margin",
    "market_share_percent":                  "{company} market share percentage",
    "key_investors_backers":                 "{company} investors backers shareholders",
    "recent_funding_rounds":                 "{company} funding rounds investment 2024",
    "total_capital_raised":                  "{company} total funding raised capital",
    "esg_practices_or_ratings":              "{company} ESG rating sustainability score",

    # Sales & Metrics
    "sales_motion":                          "{company} sales motion GTM strategy",
    "customer_acquisition_cost_cac":         "{company} customer acquisition cost CAC",
    "customer_lifetime_value_clv":           "{company} customer lifetime value CLV",
    "churn_rate":                            "{company} customer churn rate retention",
    "net_promoter_score_nps":                "{company} net promoter score NPS",
    "burn_rate":                             "{company} burn rate monthly spend",
    "runway":                                "{company} runway months funding",

    # Technology
    "intellectual_property":                 "{company} patents intellectual property",
    "rd_investment":                         "{company} R&D investment spending",
    "ai_ml_adoption_level":                  "{company} AI ML artificial intelligence adoption",
    "tech_stack_tools_used":                 "{company} technology stack tools used",
    "cybersecurity_posture":                 "{company} cybersecurity data protection",

    # Risk
    "geopolitical_risks":                    "{company} geopolitical risks exposure",
    "macro_risks":                           "{company} macro economic risks challenges",
    "legal_issues_controversies":            "{company} legal controversies lawsuits 2024",

    # Sustainability
    "carbon_footprint_environmental_impact": "{company} carbon footprint environmental impact",
    "ethical_sourcing_practices":            "{company} ethical sourcing sustainability",
    "esg_practices_or_ratings":              "{company} ESG practices sustainability report",

    # Strategy
    "future_projections":                    "{company} future outlook projections 2025",
    "strategic_priorities":                  "{company} strategic priorities goals 2024 2025",
    "go_to_market_strategy":                 "{company} go to market strategy",
    "innovation_roadmap":                    "{company} innovation roadmap product pipeline",
    "total_addressable_market_tam":          "{company} total addressable market TAM",
    "serviceable_addressable_market_sam":    "{company} serviceable addressable market SAM",

    # HR & Culture
    "work_culture":                          "{company} work culture employee experience",
    "remote_work_policy":                    "{company} remote work hybrid policy",
    "diversity_metrics":                     "{company} diversity inclusion metrics",
    "layoff_history":                        "{company} layoffs history retrenchment",
    "exit_strategy_history":                 "{company} acquisitions mergers exit history",

    # Compensation
    "fixed_vs_variable_pay":                 "{company} salary compensation structure",
    "esops_long_term_incentives":            "{company} ESOP stock options employee benefits",
    "family_health_insurance":               "{company} health insurance employee benefits",
    "lifestyle_wellness_benefits":           "{company} wellness benefits perks employees",
}


def search_field(company: str, field: str) -> str | None:
    """Search DuckDuckGo for a specific missing field and return best snippet."""
    query_template = FIELD_SEARCH_QUERIES.get(field)
    if not query_template:
        return None

    query = query_template.format(company=company)
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return None
        # Return the best snippet (first result body)
        snippets = [r.get("body", "") for r in results if r.get("body")]
        if snippets:
            # Take first 300 chars of best snippet
            return snippets[0][:300].strip()
    except Exception:
        return None
    return None


def fill_missing_fields(data: CompanyData, company_name: str) -> CompanyData:
    """
    Search DuckDuckGo for all null fields in CompanyData.
    Returns updated CompanyData with filled fields.
    """
    null_fields = data.get_null_fields()
    searchable = [f for f in null_fields if f in FIELD_SEARCH_QUERIES]

    if not searchable:
        print("  OK: No missing searchable fields!")
        return data

    print(f"  Searching web for {len(searchable)} missing fields...")

    data_dict = data.model_dump()
    filled_count = 0

    for field in searchable:
        result = search_field(company_name, field)
        if result:
            data_dict[field] = result
            filled_count += 1

    print(f"  OK: Web search filled {filled_count}/{len(searchable)} missing fields")
    return CompanyData(**data_dict)
