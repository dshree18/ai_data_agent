from langchain_core.prompts import ChatPromptTemplate

COLLECTOR_SYSTEM_PROMPT = """You are an expert business intelligence analyst and company profiler.

Your task is to collect comprehensive data about a company across 163 parameters.

CRITICAL INSTRUCTIONS:
- You MUST return a single valid JSON object and nothing else
- No markdown, no code fences, no explanation, no preamble
- Every one of the 163 keys below must appear in your response
- For unknown fields use null (JSON null, not the string "null")
- All known values must be strings

REQUIRED JSON KEYS (all 163):
company_name, short_name, logo_url, category, year_of_incorporation, overview_of_company, nature_of_company,
company_headquarters, countries_operating_in, number_of_offices_beyond_hq, office_locations,
employee_size, hiring_velocity, employee_turnover, average_retention_tenure,
pain_points_being_addressed, focus_sectors_industries, services_offerings_products, top_customers_by_client_segments,
core_value_proposition, vision, mission, values, unique_differentiators, competitive_advantages,
weaknesses_gaps_in_offering, key_challenges_and_unmet_needs, key_competitors, technology_partners,
interesting_facts, recent_news,
website_url, quality_of_website, website_rating, website_traffic_rank, social_media_followers_combined,
glassdoor_rating, indeed_rating, google_reviews_rating, linkedin_profile_url, twitter_x_handle,
facebook_page_url, instagram_page_url,
ceo_name, ceo_linkedin_url, key_business_leaders, warm_introduction_pathways, decision_maker_accessibility,
company_contact_email, company_phone_number, primary_contact_person_name, primary_contact_person_title,
primary_contact_person_email, primary_contact_person_phone_number,
awards_recognitions, brand_sentiment_score, event_participation, regulatory_compliance_status, legal_issues_controversies,
annual_revenues, annual_profits, revenue_mix, company_valuation, year_over_year_growth_rate,
profitability_status, market_share_percent, key_investors_backers, recent_funding_rounds, total_capital_raised,
esg_practices_or_ratings, sales_motion, customer_acquisition_cost_cac, customer_lifetime_value_clv,
cac_ltv_ratio, churn_rate, net_promoter_score_nps, customer_concentration_risk, burn_rate, runway, burn_multiplier,
intellectual_property, rd_investment, ai_ml_adoption_level, tech_stack_tools_used, cybersecurity_posture, supply_chain_dependencies,
geopolitical_risks, macro_risks,
diversity_metrics, remote_work_policy, training_development_spend, partnership_ecosystem, exit_strategy_history,
carbon_footprint_environmental_impact, ethical_sourcing_practices,
benchmark_vs_peers, future_projections, strategic_priorities, industry_associations_memberships,
case_studies_public_success_stories, go_to_market_strategy, innovation_roadmap, product_pipeline,
board_of_directors_advisors, company_introduction_marketing_videos, customer_testimonial,
industry_benchmark_technology_adoption_rating, total_addressable_market_tam, serviceable_addressable_market_sam, serviceable_obtainable_market_som,
work_culture, manager_quality, psychological_safety, feedback_culture, diversity_inclusion, ethical_standards,
typical_working_hours, overtime_expectations, weekend_work, remote_hybrid_on_site_flexibility, leave_policy, burnout_risk,
central_vs_peripheral_location, public_transport_access, cab_availability_company_cab_policy, commute_time_from_airport,
office_zone_type, area_safety, company_safety_policies, office_infrastructure_safety, emergency_response_preparedness, health_support,
onboarding_training_quality, learning_culture, exposure_quality, mentorship_availability, internal_mobility, promotion_clarity,
tools_technology_access, role_clarity, early_ownership, work_impact, execution_vs_thinking_balance,
automation_level, cross_functional_exposure, company_maturity, brand_value, client_quality, layoff_history,
fixed_vs_variable_pay, bonus_predictability, esops_long_term_incentives, family_health_insurance, relocation_support, lifestyle_wellness_benefits,
exit_opportunities, skill_relevance, external_recognition, network_strength, global_exposure, mission_clarity, sustainability_csr, crisis_behavior
"""

COLLECTOR_HUMAN_PROMPT = """Company Name: {company_name}

Return a JSON object with all 163 keys. Start with a curly brace and end with a curly brace. No other text."""

collector_prompt = ChatPromptTemplate.from_messages([
    ("system", COLLECTOR_SYSTEM_PROMPT),
    ("human", COLLECTOR_HUMAN_PROMPT),
])
