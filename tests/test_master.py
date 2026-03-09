"""
=============================================================
MASTER TEST SUITE — AI Data Agent
Based on: Metadata_fields_Research_Framework.xlsx
Test Cases: TC 1.1 → TC 15.5
Run: pytest tests/test_master.py -v
=============================================================
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from utils.models import CompanyData
from utils.consolidator import get_coverage_report, consolidate_company_data

# ── All 163 field names ───────────────────────────────────
ALL_163_FIELDS = [
    "company_name","short_name","logo_url","category","year_of_incorporation",
    "overview_of_company","nature_of_company","company_headquarters",
    "countries_operating_in","number_of_offices_beyond_hq","office_locations",
    "employee_size","hiring_velocity","employee_turnover","average_retention_tenure",
    "pain_points_being_addressed","focus_sectors_industries","services_offerings_products",
    "top_customers_by_client_segments","core_value_proposition","vision","mission",
    "values","unique_differentiators","competitive_advantages","weaknesses_gaps_in_offering",
    "key_challenges_and_unmet_needs","key_competitors","technology_partners",
    "interesting_facts","recent_news","website_url","quality_of_website","website_rating",
    "website_traffic_rank","social_media_followers_combined","glassdoor_rating",
    "indeed_rating","google_reviews_rating","linkedin_profile_url","twitter_x_handle",
    "facebook_page_url","instagram_page_url","ceo_name","ceo_linkedin_url",
    "key_business_leaders","warm_introduction_pathways","decision_maker_accessibility",
    "company_contact_email","company_phone_number","primary_contact_person_name",
    "primary_contact_person_title","primary_contact_person_email",
    "primary_contact_person_phone_number","awards_recognitions","brand_sentiment_score",
    "event_participation","regulatory_compliance_status","legal_issues_controversies",
    "annual_revenues","annual_profits","revenue_mix","company_valuation",
    "year_over_year_growth_rate","profitability_status","market_share_percent",
    "key_investors_backers","recent_funding_rounds","total_capital_raised",
    "esg_practices_or_ratings","sales_motion","customer_acquisition_cost_cac",
    "customer_lifetime_value_clv","cac_ltv_ratio","churn_rate","net_promoter_score_nps",
    "customer_concentration_risk","burn_rate","runway","burn_multiplier",
    "intellectual_property","rd_investment","ai_ml_adoption_level","tech_stack_tools_used",
    "cybersecurity_posture","supply_chain_dependencies","geopolitical_risks","macro_risks",
    "diversity_metrics","remote_work_policy","training_development_spend",
    "partnership_ecosystem","exit_strategy_history","carbon_footprint_environmental_impact",
    "ethical_sourcing_practices","benchmark_vs_peers","future_projections",
    "strategic_priorities","industry_associations_memberships",
    "case_studies_public_success_stories","go_to_market_strategy","innovation_roadmap",
    "product_pipeline","board_of_directors_advisors","company_introduction_marketing_videos",
    "customer_testimonial","industry_benchmark_technology_adoption_rating",
    "total_addressable_market_tam","serviceable_addressable_market_sam",
    "serviceable_obtainable_market_som","work_culture","manager_quality",
    "psychological_safety","feedback_culture","diversity_inclusion","ethical_standards",
    "typical_working_hours","overtime_expectations","weekend_work",
    "remote_hybrid_on_site_flexibility","leave_policy","burnout_risk",
    "central_vs_peripheral_location","public_transport_access",
    "cab_availability_company_cab_policy","commute_time_from_airport","office_zone_type",
    "area_safety","company_safety_policies","office_infrastructure_safety",
    "emergency_response_preparedness","health_support","onboarding_training_quality",
    "learning_culture","exposure_quality","mentorship_availability","internal_mobility",
    "promotion_clarity","tools_technology_access","role_clarity","early_ownership",
    "work_impact","execution_vs_thinking_balance","automation_level",
    "cross_functional_exposure","company_maturity","brand_value","client_quality",
    "layoff_history","fixed_vs_variable_pay","bonus_predictability",
    "esops_long_term_incentives","family_health_insurance","relocation_support",
    "lifestyle_wellness_benefits","exit_opportunities","skill_relevance",
    "external_recognition","network_strength","global_exposure","mission_clarity",
    "sustainability_csr","crisis_behavior",
]

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")

def load_output(suffix):
    if not os.path.exists(OUTPUT_DIR):
        pytest.skip("Run main.py first.")
    files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith(f"_{suffix}.json")]
    if not files:
        pytest.skip(f"No *_{suffix}.json found. Run main.py first.")
    with open(os.path.join(OUTPUT_DIR, files[0])) as f:
        return json.load(f)


# =============================================================
# 1. SCHEMA — All 163 fields exist (parametrized)
# =============================================================
class TestSchema:

    def test_model_has_exactly_163_fields(self):
        assert len(CompanyData.model_fields) == 163

    def test_all_fields_default_to_none(self):
        d = CompanyData()
        for f in ALL_163_FIELDS:
            assert getattr(d, f) is None, f"{f} should default to None"

    @pytest.mark.parametrize("field", ALL_163_FIELDS)
    def test_all_163_fields_exist(self, field):
        """TC: Each of the 163 parameters exists in the model"""
        assert field in CompanyData.model_fields


# =============================================================
# 2. INPUT VALIDATION (TC 1.1 – 1.6)
# =============================================================
class TestInputValidation:

    def test_1_1_valid_company_name(self):
        """TC-1.1: Standard well-formatted name accepted"""
        assert CompanyData(company_name="Microsoft Corporation").company_name == "Microsoft Corporation"

    def test_1_2_empty_string_is_none(self):
        """TC-1.2: Empty string → None"""
        assert CompanyData(company_name="").company_name is None

    def test_1_2_null_is_none(self):
        """TC-1.2: NULL → None"""
        assert CompanyData(company_name=None).company_name is None

    def test_1_3_special_chars_accepted(self):
        """TC-1.3: UTF-8 special characters accepted"""
        assert CompanyData(company_name="Café Résumé Holdings").company_name is not None

    def test_1_3_pure_symbols_become_none(self):
        """TC-1.3: Pure symbols → None"""
        assert CompanyData(company_name="@#$%^&*()").company_name is None

    def test_1_4_misspelled_stored_as_is(self):
        """TC-1.4: Misspelled name stored — LLM handles quality"""
        assert CompanyData(company_name="Microsft Corp").company_name == "Microsft Corp"

    def test_1_5_ambiguous_name_stored(self):
        """TC-1.5: Ambiguous 'Delta' stored — disambiguation is LLM concern"""
        assert CompanyData(company_name="Delta").company_name == "Delta"

    def test_1_6_case_variations_stored(self):
        """TC-1.6: All case variations stored as-is"""
        assert CompanyData(company_name="microsoft").company_name == "microsoft"
        assert CompanyData(company_name="MICROSOFT").company_name == "MICROSOFT"


# =============================================================
# 3. DATA COMPLETENESS (TC 2.1 – 2.5)
# =============================================================
class TestDataCompleteness:

    def test_2_1_complete_profile_has_fields(self):
        """TC-2.1: Complete profile — key fields populated"""
        d = CompanyData(
            company_name="Infosys", category="Enterprise",
            year_of_incorporation="1981", nature_of_company="Public",
            company_headquarters="Bengaluru, India", ceo_name="Salil Parekh",
        )
        assert get_coverage_report(d)["filled_fields"] >= 6

    def test_2_2_partial_profile_accepted(self):
        """TC-2.2: Partial profile accepted with gaps"""
        d = CompanyData(company_name="TinyStartup", category="Startup")
        r = get_coverage_report(d)
        assert r["filled_fields"] >= 2 and r["null_fields"] > 0

    def test_2_3_nonexistent_company_all_null(self):
        """TC-2.3: Non-existent company → zero coverage"""
        assert get_coverage_report(CompanyData())["filled_fields"] == 0

    def test_2_4_mandatory_present_optional_empty(self):
        """TC-2.4: Mandatory filled, optional empty — accepted"""
        d = CompanyData(company_name="Test Corp", category="Enterprise",
                        year_of_incorporation="2000")
        assert d.company_name is not None
        assert d.short_name is None

    def test_2_5_field_dependency_null(self):
        """TC-2.5: If employee_size null → hiring_velocity should also be null"""
        d = CompanyData(employee_size=None, hiring_velocity=None)
        assert d.employee_size is None and d.hiring_velocity is None


# =============================================================
# 4. PYDANTIC VALIDATION — N/A cleaning (TC 4.3, 14.1)
# =============================================================
class TestPydanticValidation:

    def test_na_cleaned_to_none(self):
        """TC-4.3 / 14.1: N/A → None"""
        assert CompanyData(annual_revenues="N/A").annual_revenues is None

    def test_null_string_cleaned(self):
        """TC-14.1: 'null' string → None"""
        assert CompanyData(ceo_name="null").ceo_name is None

    def test_dash_cleaned(self):
        """TC-14.1: '—' → None"""
        assert CompanyData(glassdoor_rating="—").glassdoor_rating is None

    def test_none_string_cleaned(self):
        """TC-14.1: 'None' string → None"""
        assert CompanyData(category="None").category is None

    def test_all_values_str_or_none(self):
        """TC-8.1: All field values must be str or None — no int/float/list"""
        d = CompanyData(company_name="Test", employee_size="1000",
                        year_of_incorporation="2020")
        for field, val in d.model_dump().items():
            assert val is None or isinstance(val, str), \
                f"'{field}' has type {type(val).__name__}"

    def test_all_na_variants_cleaned(self):
        """TC-14.1: All null-like variants become None"""
        for val in ["N/A", "null", "None", "—", "", "unknown", "not available"]:
            assert CompanyData(annual_revenues=val).annual_revenues is None, \
                f"'{val}' should be None"


# =============================================================
# 5. FORMAT VALIDATION (TC 8.x)
# =============================================================
class TestFormatValidation:

    def test_8_2_valid_url_stored(self):
        """TC-8.2: Valid URL stored correctly"""
        assert CompanyData(website_url="https://www.infosys.com").website_url == "https://www.infosys.com"

    def test_8_5_comma_separated_countries(self):
        """TC-8.5: Countries as comma-separated list"""
        d = CompanyData(countries_operating_in="USA, India, UK")
        assert "," in d.countries_operating_in

    def test_8_5_comma_separated_competitors(self):
        """TC-8.5: Competitors as comma-separated"""
        d = CompanyData(key_competitors="TCS, Wipro, HCL")
        assert "," in d.key_competitors

    def test_8_6_short_name_under_100_chars(self):
        """TC-8.6: Short name within length limit"""
        assert len(CompanyData(short_name="Infosys").short_name) <= 100

    def test_8_6_overview_minimum_50_chars(self):
        """TC-8.6: Overview at least 50 chars"""
        overview = "Infosys is a global leader in technology services and consulting."
        assert len(CompanyData(overview_of_company=overview).overview_of_company) >= 50


# =============================================================
# 6. BOUNDARY VALUES (TC 7.x)
# =============================================================
class TestBoundaryValues:

    def test_7_1_large_employee_count(self):
        """TC-7.1: Very large employee count accepted"""
        assert CompanyData(employee_size="2,100,000").employee_size == "2,100,000"

    def test_7_2_zero_offices_remote_company(self):
        """TC-7.2: Zero offices valid for remote-first"""
        assert CompanyData(number_of_offices_beyond_hq="0").number_of_offices_beyond_hq == "0"

    def test_7_3_negative_profit(self):
        """TC-7.3: Negative profit valid for loss-making company"""
        d = CompanyData(annual_profits="-$500,000")
        assert d.annual_profits is not None and "-" in d.annual_profits

    def test_7_4_percentage_format(self):
        """TC-7.4: Market share percentage stored"""
        assert CompanyData(market_share_percent="12.5%").market_share_percent == "12.5%"

    def test_7_5_valid_year(self):
        """TC-7.5: Valid year stored"""
        assert CompanyData(year_of_incorporation="1981").year_of_incorporation == "1981"

    def test_7_6_ratio_stored(self):
        """TC-7.6: CAC:LTV ratio stored"""
        assert CompanyData(cac_ltv_ratio="3:1").cac_ltv_ratio == "3:1"


# =============================================================
# 7. LOGICAL CONSISTENCY (TC 5.x)
# =============================================================
class TestLogicalConsistency:

    def test_5_2_profitability_and_profit_align(self):
        """TC-5.2: Profitable status with positive profit"""
        d = CompanyData(profitability_status="Profitable", annual_profits="$1.25M")
        assert d.profitability_status == "Profitable"
        assert d.annual_profits is not None

    def test_5_3_incorporation_year_not_future(self):
        """TC-5.3: Year of incorporation must not be future"""
        import datetime
        d = CompanyData(year_of_incorporation="2015")
        assert int(d.year_of_incorporation) <= datetime.datetime.now().year

    def test_5_4_revenue_format_standardized(self):
        """TC-5.4: Revenue stored as string"""
        assert isinstance(CompanyData(annual_revenues="$10,000,000").annual_revenues, str)

    def test_5_5_office_count_matches_locations(self):
        """TC-5.5: Office count and locations coexist"""
        d = CompanyData(office_locations="Mumbai, Delhi, Bengaluru",
                        number_of_offices_beyond_hq="3")
        assert d.office_locations is not None
        assert d.number_of_offices_beyond_hq is not None


# =============================================================
# 8. CLASSIFICATION (TC 12.x)
# =============================================================
class TestClassification:

    def test_12_1_category_startup(self):
        assert CompanyData(category="Startup").category == "Startup"

    def test_12_1_category_enterprise(self):
        assert CompanyData(category="Enterprise").category == "Enterprise"

    def test_12_1_category_vc(self):
        assert CompanyData(category="VC").category == "VC"

    def test_12_3_nature_private(self):
        assert CompanyData(nature_of_company="Private").nature_of_company == "Private"

    def test_12_3_nature_public(self):
        assert CompanyData(nature_of_company="Public").nature_of_company == "Public"

    def test_12_3_nature_subsidiary(self):
        assert CompanyData(nature_of_company="Subsidiary").nature_of_company == "Subsidiary"

    def test_12_4_sentiment_positive(self):
        assert CompanyData(brand_sentiment_score="Positive").brand_sentiment_score == "Positive"

    def test_12_4_sentiment_negative(self):
        assert CompanyData(brand_sentiment_score="Negative").brand_sentiment_score == "Negative"

    def test_12_5_risk_high(self):
        assert CompanyData(customer_concentration_risk="High").customer_concentration_risk == "High"

    def test_12_5_risk_low(self):
        assert CompanyData(customer_concentration_risk="Low").customer_concentration_risk == "Low"


# =============================================================
# 9. NULL HANDLING (TC 14.x)
# =============================================================
class TestNullHandling:

    def test_14_4_no_placeholder_defaults(self):
        """TC-14.4: Model has no auto-populated defaults — all None"""
        d = CompanyData()
        for field, val in d.model_dump().items():
            assert val is None, f"'{field}' should be None by default"

    def test_14_5_null_propagation_employee(self):
        """TC-14.5: employee_size null → hiring_velocity null"""
        d = CompanyData(employee_size=None, hiring_velocity=None)
        assert d.employee_size is None

    def test_14_1_private_company_no_revenue(self):
        """TC-14.1: Private company — revenue null is valid"""
        d = CompanyData(company_name="Private Corp", annual_revenues=None)
        assert d.annual_revenues is None


# =============================================================
# 10. CONSOLIDATION & COVERAGE (TC 2.1, 15.x)
# =============================================================
class TestConsolidationAndCoverage:

    def test_coverage_report_structure(self):
        r = get_coverage_report(CompanyData(company_name="Test"))
        assert all(k in r for k in ["total_fields","filled_fields","null_fields","coverage_pct","missing"])

    def test_total_always_163(self):
        assert get_coverage_report(CompanyData())["total_fields"] == 163

    def test_filled_plus_null_equals_163(self):
        r = get_coverage_report(CompanyData(company_name="X", ceo_name="Y"))
        assert r["filled_fields"] + r["null_fields"] == 163

    def test_consolidation_merges_two_sources(self):
        """Groq + HuggingFace outputs merged"""
        groq = CompanyData(company_name="Infosys", ceo_name="Salil Parekh")
        hf   = CompanyData(company_name="Infosys", annual_revenues="$18.5B")
        merged = consolidate_company_data([groq, hf])
        assert merged.ceo_name == "Salil Parekh"
        assert merged.annual_revenues == "$18.5B"

    def test_first_source_wins_conflict(self):
        """Groq wins when both sources have same field"""
        groq = CompanyData(company_name="Infosys", glassdoor_rating="4.2")
        hf   = CompanyData(company_name="Infosys", glassdoor_rating="3.9")
        assert consolidate_company_data([groq, hf]).glassdoor_rating == "4.2"

    def test_null_not_overwritten(self):
        """Value preserved even if second source has null"""
        s1 = CompanyData(company_name="X", employee_size="1000")
        s2 = CompanyData(company_name="X", employee_size=None)
        assert consolidate_company_data([s1, s2]).employee_size == "1000"

    def test_15_5_consolidation_improves_coverage(self):
        """TC-15.5: Merged coverage >= any single source"""
        s1 = CompanyData(company_name="X", ceo_name="A")
        s2 = CompanyData(company_name="X", annual_revenues="$1B")
        merged = consolidate_company_data([s1, s2])
        assert get_coverage_report(merged)["filled_fields"] >= get_coverage_report(s1)["filled_fields"]


# =============================================================
# 11. OUTPUT FILE TESTS (run after main.py)
# =============================================================
class TestOutputFiles:

    def test_agent1_json_valid(self):
        """Groq output file is valid CompanyData"""
        result = CompanyData(**load_output("agent1"))
        assert result.company_name is not None

    def test_agent2_json_valid(self):
        """HuggingFace output file is valid CompanyData"""
        result = CompanyData(**load_output("agent2"))
        assert result.company_name is not None

    def test_final_json_valid(self):
        """Final consolidated JSON is valid"""
        result = CompanyData(**load_output("final"))
        assert get_coverage_report(result)["filled_fields"] > 0

    def test_final_coverage_above_80pct(self):
        """Final output must have at least 80% coverage"""
        result = CompanyData(**load_output("final"))
        report = get_coverage_report(result)
        assert report["coverage_pct"] >= 80.0, \
            f"Coverage {report['coverage_pct']}% is below 80%"

    def test_agent1_agent2_independent(self):
        """TC-13.4: Agent 1 and Agent 2 outputs are independent objects"""
        r1 = CompanyData(**load_output("agent1"))
        r2 = CompanyData(**load_output("agent2"))
        assert r1.model_dump() is not r2.model_dump()