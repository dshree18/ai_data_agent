"""
CompanyData Pydantic model — all 163 fields from Metadata_fields_Research_Framework.xlsx
"""
from pydantic import BaseModel, field_validator
from typing import Optional
import re

NULL_LIKE = {"n/a", "na", "null", "none", "—", "-", "not available", "not found",
             "not applicable", "unknown", "", "undefined", "nil"}


def is_pure_symbols(s: str) -> bool:
    """Check if string contains only symbols, no letters or numbers"""
    return bool(re.match(r'^[^a-zA-Z0-9]+$', s, re.ASCII))


def clean_val(v):
    if v is None:
        return None
    s = str(v).strip()
    if s.lower() in NULL_LIKE:
        return None
    # Clean pure symbols to None
    if is_pure_symbols(s):
        return None
    return s if s else None


class CompanyData(BaseModel):
    # — 1. Company Basics ————————————————————————————————
    company_name:                          Optional[str] = None
    short_name:                            Optional[str] = None
    logo_url:                              Optional[str] = None
    category:                              Optional[str] = None
    year_of_incorporation:                 Optional[str] = None
    overview_of_company:                   Optional[str] = None
    nature_of_company:                     Optional[str] = None
    company_headquarters:                  Optional[str] = None
    countries_operating_in:                Optional[str] = None
    number_of_offices_beyond_hq:          Optional[str] = None
    office_locations:                      Optional[str] = None

    # — 2. HR & Workforce ————————————————————————————————
    employee_size:                         Optional[str] = None
    hiring_velocity:                       Optional[str] = None
    employee_turnover:                     Optional[str] = None
    average_retention_tenure:             Optional[str] = None

    # — 3. Business ————————————————————————————————
    pain_points_being_addressed:           Optional[str] = None
    focus_sectors_industries:              Optional[str] = None
    services_offerings_products:           Optional[str] = None
    top_customers_by_client_segments:      Optional[str] = None
    core_value_proposition:                Optional[str] = None
    vision:                                Optional[str] = None
    mission:                               Optional[str] = None
    values:                                Optional[str] = None
    unique_differentiators:               Optional[str] = None
    competitive_advantages:               Optional[str] = None
    weaknesses_gaps_in_offering:          Optional[str] = None
    key_challenges_and_unmet_needs:       Optional[str] = None
    key_competitors:                      Optional[str] = None
    technology_partners:                   Optional[str] = None
    interesting_facts:                     Optional[str] = None
    recent_news:                           Optional[str] = None

    # — 4. Web & Social ————————————————————————————————
    website_url:                           Optional[str] = None
    quality_of_website:                    Optional[str] = None
    website_rating:                        Optional[str] = None
    website_traffic_rank:                  Optional[str] = None
    social_media_followers_combined:        Optional[str] = None
    glassdoor_rating:                      Optional[str] = None
    indeed_rating:                         Optional[str] = None
    google_reviews_rating:                  Optional[str] = None
    linkedin_profile_url:                  Optional[str] = None
    twitter_x_handle:                      Optional[str] = None
    facebook_page_url:                     Optional[str] = None
    instagram_page_url:                    Optional[str] = None

    # — 5. Leadership & Contacts ————————————————————————————
    ceo_name:                              Optional[str] = None
    ceo_linkedin_url:                      Optional[str] = None
    key_business_leaders:                  Optional[str] = None
    warm_introduction_pathways:            Optional[str] = None
    decision_maker_accessibility:          Optional[str] = None
    company_contact_email:                 Optional[str] = None
    company_phone_number:                  Optional[str] = None
    primary_contact_person_name:            Optional[str] = None
    primary_contact_person_title:          Optional[str] = None
    primary_contact_person_email:          Optional[str] = None
    primary_contact_person_phone_number:    Optional[str] = None

    # — 6. Brand ————————————————————————————————
    awards_recognitions:                   Optional[str] = None
    brand_sentiment_score:                 Optional[str] = None
    event_participation:                   Optional[str] = None
    regulatory_compliance_status:          Optional[str] = None
    legal_issues_controversies:           Optional[str] = None

    # — 7. Financials ————————————————————————————————
    annual_revenues:                       Optional[str] = None
    annual_profits:                        Optional[str] = None
    revenue_mix:                          Optional[str] = None
    company_valuation:                     Optional[str] = None
    year_over_year_growth_rate:            Optional[str] = None
    profitability_status:                  Optional[str] = None
    market_share_percent:                   Optional[str] = None
    key_investors_backers:                 Optional[str] = None
    recent_funding_rounds:                 Optional[str] = None
    total_capital_raised:                  Optional[str] = None
    esg_practices_or_ratings:             Optional[str] = None

    # — 8. Sales & Metrics ————————————————————————————
    sales_motion:                          Optional[str] = None
    customer_acquisition_cost_cac:         Optional[str] = None
    customer_lifetime_value_clv:           Optional[str] = None
    cac_ltv_ratio:                         Optional[str] = None
    churn_rate:                             Optional[str] = None
    net_promoter_score_nps:                Optional[str] = None
    customer_concentration_risk:           Optional[str] = None
    burn_rate:                             Optional[str] = None
    runway:                                Optional[str] = None
    burn_multiplier:                       Optional[str] = None

    # — 9. Technology ————————————————————————————————
    intellectual_property:                  Optional[str] = None
    rd_investment:                         Optional[str] = None
    ai_ml_adoption_level:                  Optional[str] = None
    tech_stack_tools_used:                 Optional[str] = None
    cybersecurity_posture:                   Optional[str] = None
    supply_chain_dependencies:             Optional[str] = None

    # — 10. Risk ————————————————————————————————
    geopolitical_risks:                    Optional[str] = None
    macro_risks:                          Optional[str] = None

    # — 11. People & Culture ————————————————————————————
    diversity_metrics:                     Optional[str] = None
    remote_work_policy:                    Optional[str] = None
    training_development_spend:            Optional[str] = None
    partnership_ecosystem:                 Optional[str] = None
    exit_strategy_history:                 Optional[str] = None

    # — 12. Sustainability ————————————————————————————
    carbon_footprint_environmental_impact: Optional[str] = None
    ethical_sourcing_practices:            Optional[str] = None

    # — 13. Strategy ————————————————————————————————
    benchmark_vs_peers:                    Optional[str] = None
    future_projections:                    Optional[str] = None
    strategic_priorities:                  Optional[str] = None
    industry_associations_memberships:     Optional[str] = None
    case_studies_public_success_stories:   Optional[str] = None
    go_to_market_strategy:                 Optional[str] = None
    innovation_roadmap:                   Optional[str] = None
    product_pipeline:                      Optional[str] = None
    board_of_directors_advisors:          Optional[str] = None
    company_introduction_marketing_videos: Optional[str] = None
    customer_testimonial:                  Optional[str] = None
    industry_benchmark_technology_adoption_rating: Optional[str] = None

    # — 14. Market ————————————————————————————————
    total_addressable_market_tam:          Optional[str] = None
    serviceable_addressable_market_sam:    Optional[str] = None
    serviceable_obtainable_market_som:     Optional[str] = None

    # — 15. Work Environment ————————————————————————————
    work_culture:                          Optional[str] = None
    manager_quality:                       Optional[str] = None
    psychological_safety:                  Optional[str] = None
    feedback_culture:                     Optional[str] = None
    diversity_inclusion:                   Optional[str] = None
    ethical_standards:                     Optional[str] = None
    typical_working_hours:                 Optional[str] = None
    overtime_expectations:                 Optional[str] = None
    weekend_work:                         Optional[str] = None
    remote_hybrid_on_site_flexibility:     Optional[str] = None
    leave_policy:                          Optional[str] = None
    burnout_risk:                          Optional[str] = None

    # — 16. Office & Safety ————————————————————————————
    central_vs_peripheral_location:         Optional[str] = None
    public_transport_access:               Optional[str] = None
    cab_availability_company_cab_policy:  Optional[str] = None
    commute_time_from_airport:             Optional[str] = None
    office_zone_type:                      Optional[str] = None
    area_safety:                          Optional[str] = None
    company_safety_policies:               Optional[str] = None
    office_infrastructure_safety:          Optional[str] = None
    emergency_response_preparedness:       Optional[str] = None
    health_support:                       Optional[str] = None

    # — 17. Growth & Career ————————————————————————————
    onboarding_training_quality:           Optional[str] = None
    learning_culture:                      Optional[str] = None
    exposure_quality:                      Optional[str] = None
    mentorship_availability:               Optional[str] = None
    internal_mobility:                     Optional[str] = None
    promotion_clarity:                     Optional[str] = None
    tools_technology_access:               Optional[str] = None
    role_clarity:                         Optional[str] = None
    early_ownership:                      Optional[str] = None
    work_impact:                          Optional[str] = None
    execution_vs_thinking_balance:        Optional[str] = None
    automation_level:                      Optional[str] = None
    cross_functional_exposure:             Optional[str] = None
    company_maturity:                      Optional[str] = None

    # — 18. Brand & Reputation ———————————————————————————
    brand_value:                          Optional[str] = None
    client_quality:                       Optional[str] = None
    layoff_history:                       Optional[str] = None

    # — 19. Compensation ——————————————————————————————
    fixed_vs_variable_pay:                 Optional[str] = None
    bonus_predictability:                  Optional[str] = None
    esops_long_term_incentives:           Optional[str] = None
    family_health_insurance:               Optional[str] = None
    relocation_support:                   Optional[str] = None
    lifestyle_wellness_benefits:          Optional[str] = None

    # — 20. Career Value ——————————————————————————————
    exit_opportunities:                    Optional[str] = None
    skill_relevance:                       Optional[str] = None
    external_recognition:                  Optional[str] = None
    network_strength:                      Optional[str] = None
    global_exposure:                       Optional[str] = None
    mission_clarity:                       Optional[str] = None
    sustainability_csr:                    Optional[str] = None
    crisis_behavior:                       Optional[str] = None

    @field_validator('*', mode='before')
    @classmethod
    def clean_fields(cls, v):
        return clean_val(v)

    def get_filled_fields(self) -> list:
        return [k for k, v in self.model_dump().items() if v is not None]

    def get_null_fields(self) -> list:
        return [k for k, v in self.model_dump().items() if v is None]

    def coverage_pct(self) -> float:
        filled = len(self.get_filled_fields())
        return round(filled / len(self.model_fields) * 100, 1)
