import os
from datetime import datetime
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from utils.models import CompanyData

HEADER_FILL = PatternFill("solid", fgColor="1F3864")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
SECTION_FILL = PatternFill("solid", fgColor="D6E4F0")
SECTION_FONT = Font(bold=True, color="1F3864", size=10)
NULL_FILL = PatternFill("solid", fgColor="FFF2CC")
ALT_FILL = PatternFill("solid", fgColor="F2F7FC")
THIN = Side(style="thin", color="CCCCCC")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

SECTIONS = {
    "Identity & Overview": ["company_name","short_name","logo_url","category","year_of_incorporation","overview_of_company","nature_of_company"],
    "Location & Presence": ["company_headquarters","countries_operating_in","number_of_offices_beyond_hq","office_locations"],
    "People & HR": ["employee_size","hiring_velocity","employee_turnover","average_retention_tenure"],
    "Business": ["pain_points_being_addressed","focus_sectors_industries","services_offerings_products","top_customers_by_client_segments","core_value_proposition","vision","mission","values","unique_differentiators","competitive_advantages","weaknesses_gaps_in_offering","key_challenges_and_unmet_needs","key_competitors","technology_partners","interesting_facts","recent_news"],
    "Web & Social": ["website_url","quality_of_website","website_rating","website_traffic_rank","social_media_followers_combined","glassdoor_rating","indeed_rating","google_reviews_rating","linkedin_profile_url","twitter_x_handle","facebook_page_url","instagram_page_url"],
    "Leadership & Contacts": ["ceo_name","ceo_linkedin_url","key_business_leaders","warm_introduction_pathways","decision_maker_accessibility","company_contact_email","company_phone_number","primary_contact_person_name","primary_contact_person_title","primary_contact_person_email","primary_contact_person_phone_number"],
    "Brand & Reputation": ["awards_recognitions","brand_sentiment_score","event_participation","regulatory_compliance_status","legal_issues_controversies"],
    "Financials": ["annual_revenues","annual_profits","revenue_mix","company_valuation","year_over_year_growth_rate","profitability_status","market_share_percent","key_investors_backers","recent_funding_rounds","total_capital_raised","esg_practices_or_ratings"],
    "Sales & Customer Metrics": ["sales_motion","customer_acquisition_cost_cac","customer_lifetime_value_clv","cac_ltv_ratio","churn_rate","net_promoter_score_nps","customer_concentration_risk","burn_rate","runway","burn_multiplier"],
    "Technology & Innovation": ["intellectual_property","rd_investment","ai_ml_adoption_level","tech_stack_tools_used","cybersecurity_posture","supply_chain_dependencies"],
    "Risk": ["geopolitical_risks","macro_risks"],
    "Culture & People Practices": ["diversity_metrics","remote_work_policy","training_development_spend","partnership_ecosystem","exit_strategy_history"],
    "Sustainability": ["carbon_footprint_environmental_impact","ethical_sourcing_practices"],
    "Strategy & Market": ["benchmark_vs_peers","future_projections","strategic_priorities","industry_associations_memberships","case_studies_public_success_stories","go_to_market_strategy","innovation_roadmap","product_pipeline","board_of_directors_advisors","company_introduction_marketing_videos","customer_testimonial","industry_benchmark_technology_adoption_rating","total_addressable_market_tam","serviceable_addressable_market_sam","serviceable_obtainable_market_som"],
    "Work Culture & Environment": ["work_culture","manager_quality","psychological_safety","feedback_culture","diversity_inclusion","ethical_standards","typical_working_hours","overtime_expectations","weekend_work","remote_hybrid_on_site_flexibility","leave_policy","burnout_risk"],
    "Office & Location Safety": ["central_vs_peripheral_location","public_transport_access","cab_availability_company_cab_policy","commute_time_from_airport","office_zone_type","area_safety","company_safety_policies","office_infrastructure_safety","emergency_response_preparedness","health_support"],
    "Growth & Learning": ["onboarding_training_quality","learning_culture","exposure_quality","mentorship_availability","internal_mobility","promotion_clarity","tools_technology_access","role_clarity","early_ownership","work_impact","execution_vs_thinking_balance","automation_level","cross_functional_exposure","company_maturity","brand_value","client_quality","layoff_history"],
    "Compensation & Benefits": ["fixed_vs_variable_pay","bonus_predictability","esops_long_term_incentives","family_health_insurance","relocation_support","lifestyle_wellness_benefits"],
    "Career & External Value": ["exit_opportunities","skill_relevance","external_recognition","network_strength","global_exposure","mission_clarity","sustainability_csr","crisis_behavior"],
}


def write_company_excel(company_data: CompanyData, output_dir: str = "output") -> str:
    os.makedirs(output_dir, exist_ok=True)
    company_name = company_data.company_name or "unknown"
    safe_name = "".join(c if c.isalnum() else "_" for c in company_name)
    filepath = os.path.join(output_dir, f"{safe_name}_data.xlsx")

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Company Intelligence"
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 70

    # Title row
    ws.merge_cells("A1:B1")
    cell = ws["A1"]
    cell.value = f"Company Intelligence Report — {company_name}"
    cell.font = HEADER_FONT
    cell.fill = HEADER_FILL
    cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 32

    ws["A2"] = "Generated"
    ws["B2"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ws["A2"].font = Font(italic=True, color="888888")
    ws["B2"].font = Font(italic=True, color="888888")

    data_dict = company_data.model_dump()
    row = 4

    for section, fields in SECTIONS.items():
        # Section header
        ws.merge_cells(f"A{row}:B{row}")
        sec = ws[f"A{row}"]
        sec.value = f"  ▸  {section}"
        sec.fill = SECTION_FILL
        sec.font = SECTION_FONT
        sec.alignment = Alignment(vertical="center")
        ws.row_dimensions[row].height = 22
        row += 1

        for i, field in enumerate(fields):
            value = data_dict.get(field)
            label = field.replace("_", " ").title()
            ca, cb = ws[f"A{row}"], ws[f"B{row}"]
            ca.value = label
            cb.value = value if value is not None else "—"
            ca.border = cb.border = BORDER
            ca.alignment = Alignment(wrap_text=True, vertical="top")
            cb.alignment = Alignment(wrap_text=True, vertical="top")
            if i % 2 == 0:
                ca.fill = ALT_FILL
                cb.fill = ALT_FILL
            if value is None:
                cb.fill = NULL_FILL
            ws.row_dimensions[row].height = 18
            row += 1

        row += 1  # spacer between sections

    # Raw sheet
    ws2 = wb.create_sheet("Raw JSON")
    ws2.column_dimensions["A"].width = 40
    ws2.column_dimensions["B"].width = 80
    ws2["A1"].value = "Parameter"
    ws2["B1"].value = "Value"
    ws2["A1"].font = ws2["B1"].font = HEADER_FONT
    ws2["A1"].fill = ws2["B1"].fill = HEADER_FILL
    for i, (k, v) in enumerate(data_dict.items(), start=2):
        ws2[f"A{i}"] = k
        ws2[f"B{i}"] = str(v) if v is not None else ""
        ws2[f"A{i}"].alignment = ws2[f"B{i}"].alignment = Alignment(wrap_text=True)
        if i % 2 == 0:
            ws2[f"A{i}"].fill = ws2[f"B{i}"].fill = ALT_FILL

    wb.save(filepath)
    print(f"OK: Excel saved: {filepath}")
    return filepath
