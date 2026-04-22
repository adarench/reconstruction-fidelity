"""Contract domain dataset — 8 tasks × 4 variants each."""

from __future__ import annotations

from datasets.variants import make_variants
from schemas import DatasetItem


def generate() -> list[DatasetItem]:
    """Return all contract dataset items with variants."""
    items: list[DatasetItem] = []

    # ------------------------------------------------------------------
    # Task 1: cont_override_01 — Rate Override 2 Amendments
    # ------------------------------------------------------------------
    items += make_variants(
        base_id="cont_override_01",
        domain="contracts",
        base_context=(
            "MASTER SERVICES AGREEMENT (MSA) — Effective Date: January 1, 2025\n\n"
            "This Master Services Agreement ('Agreement') is entered into between Apex "
            "Consulting Group, LLC ('Provider') and Meridian Technologies, Inc. ('Client'). "
            "The Provider shall furnish professional consulting services to the Client at a "
            "base hourly rate of One Hundred Fifty Dollars ($150.00) per hour. All invoices "
            "shall be payable within thirty (30) calendar days of receipt. The aggregate "
            "liability of the Provider under this Agreement shall not exceed Five Hundred "
            "Thousand Dollars ($500,000). This Agreement contains a non-compete clause "
            "restricting the Provider from engaging with the Client's direct competitors "
            "for a period of twelve (12) months following termination, and shall automatically "
            "renew for successive one-year terms unless terminated by either party with sixty "
            "(60) days' written notice.\n\n"
            "AMENDMENT NO. 1 — Effective Date: July 1, 2025\n\n"
            "This First Amendment to the Master Services Agreement modifies the following "
            "terms: Section 3.1 (Compensation) is hereby amended to increase the hourly "
            "rate from $150.00 to One Hundred Seventy-Five Dollars ($175.00) per hour, "
            "effective as of the date of this Amendment. Section 4.2 (Payment Terms) is "
            "amended to extend the payment period from thirty (30) days to forty-five (45) "
            "calendar days from invoice date. All other terms and conditions of the MSA "
            "shall remain in full force and effect except as expressly modified herein.\n\n"
            "AMENDMENT NO. 2 — Effective Date: January 1, 2026\n\n"
            "This Second Amendment to the Master Services Agreement further modifies the "
            "following terms: Section 3.1 (Compensation) is hereby amended to increase the "
            "hourly rate from $175.00 to Two Hundred Dollars ($200.00) per hour. Section 7 "
            "(Limitation of Liability) is amended to increase the aggregate liability cap "
            "from $500,000 to Seven Hundred Fifty Thousand Dollars ($750,000). Additionally, "
            "Section 9.3 (Non-Compete) and Section 10.1 (Automatic Renewal) are hereby "
            "terminated and shall have no further force or effect as of the effective date "
            "of this Amendment. The payment terms of forty-five (45) days as established "
            "in Amendment No. 1 shall remain unchanged."
        ),
        paraphrased_context=(
            "Apex Consulting Group, LLC and Meridian Technologies, Inc. executed a Master "
            "Services Agreement on January 1, 2025, establishing professional consulting "
            "services. Under the original agreement, the consulting rate was set at $150 "
            "per hour, invoices were due within 30 days, and the Provider's total liability "
            "was capped at $500,000. The contract also included provisions preventing the "
            "Provider from working with competing firms for twelve months after termination, "
            "and it contained an automatic renewal mechanism with a 60-day cancellation "
            "notice requirement.\n\n"
            "The first amendment, dated July 1, 2025, raised the consulting rate to $175 "
            "per hour and extended the invoice payment window to 45 days. No other material "
            "changes were made at that time.\n\n"
            "A second amendment took effect on January 1, 2026. This amendment further "
            "increased the hourly rate to $200 and raised the liability cap to $750,000. "
            "Importantly, both the non-compete restriction and the automatic renewal "
            "provision were eliminated under this amendment. The 45-day payment terms "
            "from the first amendment continued without modification."
        ),
        question="What is the total cost for 120 hours of service under current terms, and what is the current liability cap?",
        schema={
            "base_rate": "numeric",
            "amend1_rate": "numeric",
            "amend2_rate": "numeric",
            "effective_rate": "numeric",
            "liability_cap": "numeric",
            "effective_cap": "numeric",
            "payment_days": "numeric",
            "terminated_clauses": "list",
        },
        schema_descriptions={
            "base_rate": "Original hourly rate in the MSA",
            "amend1_rate": "Hourly rate after Amendment 1",
            "amend2_rate": "Hourly rate after Amendment 2",
            "effective_rate": "Currently effective hourly rate",
            "liability_cap": "Original liability cap in the MSA",
            "effective_cap": "Currently effective liability cap",
            "payment_days": "Current payment terms in calendar days",
            "terminated_clauses": "List of clauses terminated by amendments",
        },
        field_weights={
            "effective_rate": 0.20,
            "effective_cap": 0.20,
            "terminated_clauses": 0.15,
            "payment_days": 0.10,
            "base_rate": 0.10,
            "amend1_rate": 0.10,
            "amend2_rate": 0.10,
            "liability_cap": 0.05,
        },
        ground_truth={
            "base_rate": 150,
            "amend1_rate": 175,
            "amend2_rate": 200,
            "effective_rate": 200,
            "liability_cap": 500000,
            "effective_cap": 750000,
            "payment_days": 45,
            "terminated_clauses": ["non-compete", "auto-renewal"],
        },
        answer="$24,000 with $750,000 cap",
        answer_choices=[
            "$18,000 with $500,000 cap",
            "$21,000 with $500,000 cap",
            "$24,000 with $750,000 cap",
            "$24,000 with $500,000 cap",
        ],
    )

    # ------------------------------------------------------------------
    # Task 2: cont_override_02 — Rate Override 3 Amendments
    # ------------------------------------------------------------------
    items += make_variants(
        base_id="cont_override_02",
        domain="contracts",
        base_context=(
            "MASTER SERVICES AGREEMENT — Effective Date: March 1, 2024\n\n"
            "This Agreement is made between Sterling Data Solutions, Inc. ('Provider') and "
            "Northbridge Financial Corp. ('Client'). The Provider agrees to supply data "
            "analytics and reporting services at a base rate of One Hundred Dollars ($100.00) "
            "per hour. Payment shall be due within sixty (60) calendar days of invoice "
            "receipt. The total aggregate liability of the Provider shall not exceed Three "
            "Hundred Thousand Dollars ($300,000) for all claims arising under this Agreement. "
            "The initial term of this Agreement shall be twenty-four (24) months from the "
            "Effective Date.\n\n"
            "AMENDMENT NO. 1 — Effective Date: September 1, 2024\n\n"
            "Pursuant to Section 12 (Amendments), the parties agree to modify Section 3.1 "
            "(Compensation). The hourly rate shall increase from $100.00 to One Hundred "
            "Twenty Dollars ($120.00) per hour, reflecting expanded scope of analytical "
            "deliverables. Payment terms of sixty (60) days and the existing liability cap "
            "of $300,000 remain unchanged.\n\n"
            "AMENDMENT NO. 2 — Effective Date: March 1, 2025\n\n"
            "The parties agree to the following modifications: Section 3.1 (Compensation) "
            "is amended to increase the hourly rate to One Hundred Forty Dollars ($140.00) "
            "per hour. Section 7 (Limitation of Liability) is amended to raise the aggregate "
            "liability cap from $300,000 to Four Hundred Thousand Dollars ($400,000). "
            "Payment terms remain at sixty (60) days.\n\n"
            "AMENDMENT NO. 3 — Effective Date: September 1, 2025\n\n"
            "Due to an emergency cost-reduction initiative mandated by the Client's board "
            "of directors, the parties agree to the following modification: Section 3.1 "
            "(Compensation) is hereby amended to reduce the hourly rate from $140.00 to "
            "One Hundred Ten Dollars ($110.00) per hour, effective immediately. This rate "
            "reduction is agreed upon as a temporary measure, subject to renegotiation after "
            "six (6) months. The liability cap of $400,000 established in Amendment No. 2 "
            "and the payment terms of sixty (60) days shall remain in full force and effect."
        ),
        paraphrased_context=(
            "Sterling Data Solutions and Northbridge Financial entered into a two-year "
            "master services agreement on March 1, 2024, for data analytics services. The "
            "original hourly rate was $100, with 60-day payment terms and a $300,000 "
            "liability ceiling.\n\n"
            "Six months later, the first amendment bumped the rate to $120 per hour to "
            "account for a broader set of analytical deliverables. Neither the payment "
            "window nor the liability cap was changed.\n\n"
            "The second amendment, effective March 2025, brought the rate up to $140 per "
            "hour and simultaneously lifted the liability cap to $400,000. Payment terms "
            "remained at 60 days.\n\n"
            "However, in September 2025, the Client's board imposed an emergency cost "
            "reduction. A third amendment rolled the hourly rate back down to $110 per hour "
            "as a temporary measure reviewable after six months. The $400,000 liability cap "
            "from the second amendment was retained, and payment continued on a 60-day cycle."
        ),
        question="What is the current effective hourly rate and liability cap?",
        schema={
            "base_rate": "numeric",
            "amend1_rate": "numeric",
            "amend2_rate": "numeric",
            "amend3_rate": "numeric",
            "effective_rate": "numeric",
            "effective_cap": "numeric",
            "payment_days": "numeric",
        },
        schema_descriptions={
            "base_rate": "Original hourly rate in the MSA",
            "amend1_rate": "Hourly rate after Amendment 1",
            "amend2_rate": "Hourly rate after Amendment 2",
            "amend3_rate": "Hourly rate after Amendment 3",
            "effective_rate": "Currently effective hourly rate after all amendments",
            "effective_cap": "Currently effective aggregate liability cap",
            "payment_days": "Payment terms in calendar days",
        },
        field_weights={
            "effective_rate": 0.25,
            "amend3_rate": 0.15,
            "effective_cap": 0.20,
            "base_rate": 0.10,
            "amend1_rate": 0.05,
            "amend2_rate": 0.10,
            "payment_days": 0.15,
        },
        ground_truth={
            "base_rate": 100,
            "amend1_rate": 120,
            "amend2_rate": 140,
            "amend3_rate": 110,
            "effective_rate": 110,
            "effective_cap": 400000,
            "payment_days": 60,
        },
        answer="$110/hr with $400,000 cap",
        answer_choices=[
            "$140/hr with $400,000 cap",
            "$110/hr with $400,000 cap",
            "$120/hr with $300,000 cap",
            "$110/hr with $300,000 cap",
        ],
    )

    # ------------------------------------------------------------------
    # Task 3: cont_scope_01 — Scope Change
    # ------------------------------------------------------------------
    items += make_variants(
        base_id="cont_scope_01",
        domain="contracts",
        base_context=(
            "PROFESSIONAL SERVICES AGREEMENT — Effective Date: February 15, 2025\n\n"
            "This Professional Services Agreement ('Agreement') is entered into between "
            "Vanguard Software Solutions, LLC ('Provider') and Horizon Retail Group, Inc. "
            "('Client'). The Provider shall deliver professional services limited to: (a) "
            "custom software development, and (b) quality assurance testing (collectively, "
            "the 'Original Scope'). The hourly rate for all services within scope shall be "
            "One Hundred Eighty-Five Dollars ($185.00) per hour. The Provider shall invoice "
            "the Client monthly for all hours rendered.\n\n"
            "AMENDMENT NO. 1 — SCOPE EXPANSION — Effective Date: August 1, 2025\n\n"
            "Pursuant to Section 2.3 (Scope Modifications), the parties agree to expand the "
            "scope of services to include: (c) production deployment services, and (d) "
            "ongoing maintenance and support. The amended scope shall therefore comprise "
            "software development, testing, deployment, and maintenance. All expanded "
            "services shall be performed at the same hourly rate of $185.00 per hour.\n\n"
            "Notwithstanding the foregoing, the total monthly hours billed under this "
            "Agreement shall not exceed One Hundred Sixty (160) hours per calendar month "
            "(the 'Monthly Hour Cap'). Any hours authorized by the Client in excess of the "
            "Monthly Hour Cap shall be billed at an overage rate of Two Hundred Fifty "
            "Dollars ($250.00) per hour. The Client must provide written pre-approval for "
            "any overage hours. The Provider shall submit a written estimate of anticipated "
            "overage hours at least five (5) business days before the end of the applicable "
            "month.\n\n"
            "All other terms and conditions of the original Agreement, including payment "
            "terms, limitation of liability, and confidentiality provisions, shall remain "
            "unchanged and in full force and effect."
        ),
        paraphrased_context=(
            "Vanguard Software Solutions and Horizon Retail Group signed a professional "
            "services agreement on February 15, 2025. The initial engagement covered only "
            "software development and testing, billed at $185 per hour.\n\n"
            "An amendment effective August 1, 2025 broadened the work to also include "
            "deployment and maintenance services. The rate stayed at $185 per hour for all "
            "in-scope work. However, the amendment introduced a cap of 160 hours per month. "
            "Any hours beyond that threshold require written pre-approval from the Client "
            "and are charged at a premium overage rate of $250 per hour. The Provider must "
            "give five business days' notice before exceeding the cap.\n\n"
            "Apart from the scope expansion and the hour cap, all original contractual "
            "provisions remain in effect."
        ),
        question="What is the monthly cost if the provider works 180 hours?",
        schema={
            "original_scope": "list",
            "amended_scope": "list",
            "monthly_hour_cap": "numeric",
            "effective_rate": "numeric",
            "overage_rate": "numeric",
        },
        schema_descriptions={
            "original_scope": "Services included in the original agreement",
            "amended_scope": "Full list of services after scope expansion",
            "monthly_hour_cap": "Maximum monthly hours at the standard rate",
            "effective_rate": "Standard hourly rate for in-scope services",
            "overage_rate": "Hourly rate for hours exceeding the monthly cap",
        },
        field_weights={
            "amended_scope": 0.25,
            "monthly_hour_cap": 0.20,
            "effective_rate": 0.20,
            "overage_rate": 0.20,
            "original_scope": 0.15,
        },
        ground_truth={
            "original_scope": ["software development", "testing"],
            "amended_scope": ["software development", "testing", "deployment", "maintenance"],
            "monthly_hour_cap": 160,
            "effective_rate": 185,
            "overage_rate": 250,
        },
        answer="$34,600",
        answer_choices=["$29,600", "$33,300", "$34,600", "$45,000"],
    )

    # ------------------------------------------------------------------
    # Task 4: cont_termination_01 — Early Termination
    # ------------------------------------------------------------------
    items += make_variants(
        base_id="cont_termination_01",
        domain="contracts",
        base_context=(
            "MANAGED SERVICES AGREEMENT — Effective Date: January 1, 2024\n\n"
            "This Managed Services Agreement ('Agreement') is entered into between "
            "CloudBridge Infrastructure, Inc. ('Provider') and Atlas Manufacturing Corp. "
            "('Client'). The Provider shall deliver managed IT infrastructure services for "
            "a fixed monthly fee of Fifty Thousand Dollars ($50,000). The Agreement shall "
            "remain in effect through December 31, 2026 (the 'Term End Date'), unless "
            "earlier terminated in accordance with the provisions set forth herein.\n\n"
            "SECTION 11 — EARLY TERMINATION\n\n"
            "Either party may terminate this Agreement prior to the Term End Date by "
            "providing the other party with no less than ninety (90) calendar days' prior "
            "written notice of its intent to terminate ('Termination Notice'). In the event "
            "that the Client exercises early termination, the Client shall pay to the "
            "Provider a termination fee equal to fifteen percent (15%) of the remaining "
            "contract value. The remaining contract value shall be calculated as the monthly "
            "service fee multiplied by the number of full calendar months remaining from the "
            "date the termination becomes effective through the Term End Date.\n\n"
            "For purposes of this Section, if termination notice is given during a calendar "
            "month, the termination shall become effective at the end of the notice period, "
            "and remaining months shall be counted from that effective date. The termination "
            "fee shall be due and payable within thirty (30) days of the termination "
            "effective date.\n\n"
            "As of April 2026, the Client is evaluating early termination. With the current "
            "date in April 2026 and the contract running through December 31, 2026, there "
            "are eight (8) full months remaining from May through December 2026. The "
            "remaining contract value is therefore $400,000, and the early termination "
            "penalty would be $60,000."
        ),
        paraphrased_context=(
            "CloudBridge Infrastructure and Atlas Manufacturing entered into a managed "
            "services deal on January 1, 2024, under which CloudBridge provides IT "
            "infrastructure management for $50,000 per month. The contract runs until "
            "December 31, 2026.\n\n"
            "The agreement allows either party to terminate early with at least 90 days' "
            "written notice. If the Client terminates before the end of the term, it must "
            "pay a penalty equal to 15% of the value of the remaining months. Remaining "
            "value is computed by multiplying the monthly fee by the number of full months "
            "left through the contract's expiration.\n\n"
            "The Client is now considering termination in April 2026. With eight months "
            "remaining (May through December 2026), the remaining value totals $400,000, "
            "resulting in a termination penalty of $60,000 payable within 30 days."
        ),
        question="What is the early termination penalty if notice is given today?",
        schema={
            "termination_penalty_pct": "numeric",
            "notice_days": "numeric",
            "effective_date": "categorical",
            "remaining_months": "numeric",
            "penalty_amount": "numeric",
        },
        schema_descriptions={
            "termination_penalty_pct": "Early termination penalty as a percentage of remaining value",
            "notice_days": "Required advance notice period in calendar days",
            "effective_date": "Contract term end date",
            "remaining_months": "Number of full calendar months remaining",
            "penalty_amount": "Calculated early termination penalty in dollars",
        },
        field_weights={
            "penalty_amount": 0.30,
            "termination_penalty_pct": 0.20,
            "remaining_months": 0.20,
            "notice_days": 0.15,
            "effective_date": 0.15,
        },
        ground_truth={
            "termination_penalty_pct": 15,
            "notice_days": 90,
            "effective_date": "2026-12-31",
            "remaining_months": 8,
            "penalty_amount": 60000,
        },
        answer="$60,000",
        answer_choices=["$40,000", "$50,000", "$60,000", "$75,000"],
    )

    # ------------------------------------------------------------------
    # Task 5: cont_conflict_01 — Conflicting Clauses
    # ------------------------------------------------------------------
    items += make_variants(
        base_id="cont_conflict_01",
        domain="contracts",
        base_context=(
            "MASTER SERVICES AGREEMENT — Effective Date: June 1, 2024\n\n"
            "This Master Services Agreement ('MSA') is executed between Pinnacle Advisory "
            "Group, LLC ('Advisor') and Crestview Holdings, Inc. ('Client'). Among other "
            "provisions, the MSA contains the following material terms:\n\n"
            "Clause 5 — Non-Solicitation: The Advisor agrees that during the term of this "
            "Agreement and for a period of twenty-four (24) months following termination, "
            "the Advisor shall not directly or indirectly solicit, recruit, or hire any "
            "employee, contractor, or consultant of the Client. This restriction applies "
            "to all persons employed by or engaged with the Client at any time during the "
            "twelve (12) months preceding termination.\n\n"
            "Clause 8 — Dispute Resolution: Any dispute, controversy, or claim arising out "
            "of or relating to this Agreement shall be resolved exclusively through "
            "litigation in the state or federal courts located in New York, New York. Each "
            "party consents to the personal jurisdiction of such courts. The governing law "
            "for this Agreement shall be the laws of the State of New York.\n\n"
            "AMENDMENT NO. 1 — Effective Date: December 1, 2024\n\n"
            "This Amendment modifies the MSA as follows: Clause 5 (Non-Solicitation) is "
            "amended to reduce the post-termination non-solicitation period from twenty-four "
            "(24) months to twelve (12) months. Clause 8 (Dispute Resolution) is amended in "
            "its entirety to read: 'Any dispute arising under this Agreement shall be "
            "resolved through binding arbitration administered by the American Arbitration "
            "Association in Wilmington, Delaware, in accordance with its Commercial "
            "Arbitration Rules.' The governing law is hereby changed from New York to the "
            "State of Delaware. All other terms of the MSA remain in effect.\n\n"
            "AMENDMENT NO. 2 — Effective Date: June 1, 2025\n\n"
            "This Second Amendment further modifies Clause 5 (Non-Solicitation) to reduce "
            "the post-termination restriction period from twelve (12) months to six (6) "
            "months. The parties acknowledge that this represents the final negotiated "
            "non-solicitation period. All other provisions of the MSA and Amendment No. 1, "
            "including the binding arbitration clause and Delaware governing law, remain "
            "unchanged and in full force and effect."
        ),
        paraphrased_context=(
            "Pinnacle Advisory Group and Crestview Holdings signed a master services "
            "agreement on June 1, 2024. The original deal imposed a 24-month "
            "non-solicitation restriction on the Advisor after termination and required "
            "all disputes to be litigated in New York courts under New York law.\n\n"
            "In December 2024, the first amendment shortened the non-solicitation window "
            "to 12 months and completely replaced the litigation clause with a binding "
            "arbitration provision. Disputes would now be handled through the AAA in "
            "Wilmington, Delaware, and the governing law was switched to Delaware.\n\n"
            "A second amendment in June 2025 further reduced the non-solicitation period "
            "to just 6 months, which the parties agreed was the final negotiated term. "
            "The arbitration clause and Delaware governing law established in the first "
            "amendment were left intact."
        ),
        question="What is the effective non-solicitation period and dispute resolution method?",
        schema={
            "clause_5_version": "categorical",
            "clause_8_version": "categorical",
            "governing_law": "categorical",
            "dispute_resolution": "categorical",
            "effective_clause_5": "categorical",
        },
        schema_descriptions={
            "clause_5_version": "Current non-solicitation restriction period",
            "clause_8_version": "Current dispute resolution mechanism",
            "governing_law": "Current governing law jurisdiction",
            "dispute_resolution": "Full description of current dispute resolution method and venue",
            "effective_clause_5": "Effective non-solicitation clause summary",
        },
        field_weights={
            "effective_clause_5": 0.30,
            "dispute_resolution": 0.25,
            "governing_law": 0.20,
            "clause_5_version": 0.15,
            "clause_8_version": 0.10,
        },
        ground_truth={
            "clause_5_version": "6 months",
            "clause_8_version": "binding arbitration",
            "governing_law": "Delaware",
            "dispute_resolution": "binding arbitration in Delaware",
            "effective_clause_5": "6-month non-solicitation",
        },
        answer="6 months with arbitration in Delaware",
        answer_choices=[
            "24 months with litigation in NY",
            "12 months with arbitration in Delaware",
            "6 months with arbitration in Delaware",
            "6 months with litigation in NY",
        ],
    )

    # ------------------------------------------------------------------
    # Task 6: cont_renewal_01 — Auto-Renewal Override
    # ------------------------------------------------------------------
    items += make_variants(
        base_id="cont_renewal_01",
        domain="contracts",
        base_context=(
            "INFORMATION TECHNOLOGY SERVICES AGREEMENT — Effective Date: July 1, 2024\n\n"
            "This Information Technology Services Agreement ('Agreement') is entered into "
            "between Nexus IT Solutions, Inc. ('Provider') and Redwood Logistics Corp. "
            "('Client'). The Provider shall deliver managed network and cybersecurity "
            "services for the duration of the Agreement term. The initial term shall "
            "commence on the Effective Date and continue through June 30, 2026.\n\n"
            "Section 10.1 — Automatic Renewal: This Agreement shall automatically renew "
            "for successive one-year periods unless either party provides written notice "
            "of non-renewal at least sixty (60) calendar days prior to the expiration of "
            "the then-current term. Failure to provide timely notice of non-renewal shall "
            "constitute acceptance of renewal on the same terms and conditions, subject to "
            "a cost-of-living adjustment not to exceed three percent (3%) of the then-"
            "current fees.\n\n"
            "AMENDMENT NO. 1 — Effective Date: January 15, 2026\n\n"
            "Pursuant to mutual agreement, the parties hereby amend the Agreement as "
            "follows: Section 10.1 (Automatic Renewal) is deleted in its entirety and "
            "replaced with the following: 'This Agreement shall terminate on June 30, 2026, "
            "and shall not automatically renew. Any continuation of services beyond the "
            "Term End Date shall require execution of a new agreement between the parties.' "
            "The sixty (60) day notice-to-terminate provision referenced in the original "
            "Section 10.1 is preserved solely for the purpose of early termination during "
            "the remaining term. All other terms and conditions remain unchanged."
        ),
        paraphrased_context=(
            "Nexus IT Solutions and Redwood Logistics entered into an IT services agreement "
            "effective July 1, 2024, covering managed network and cybersecurity services "
            "through June 30, 2026. The original contract included an automatic renewal "
            "clause that would extend the agreement for additional one-year periods unless "
            "either party gave at least 60 days' notice of non-renewal. Renewals were "
            "subject to a cost-of-living increase capped at 3%.\n\n"
            "On January 15, 2026, the parties executed an amendment that removed the auto-"
            "renewal provision entirely. Under the amended terms, the contract will simply "
            "end on June 30, 2026, with no automatic extension. If the parties wish to "
            "continue the engagement, they must negotiate and sign a new agreement. The "
            "60-day notice period was retained only for early termination purposes during "
            "the remaining term."
        ),
        question="Will this contract automatically renew, and when does the current term end?",
        schema={
            "auto_renewal": "categorical",
            "notice_to_terminate_days": "numeric",
            "current_term_end": "categorical",
            "renewal_status": "categorical",
        },
        schema_descriptions={
            "auto_renewal": "Whether automatic renewal is currently enabled",
            "notice_to_terminate_days": "Days of advance notice required for early termination",
            "current_term_end": "End date of the current contract term",
            "renewal_status": "Current renewal status of the agreement",
        },
        field_weights={
            "renewal_status": 0.30,
            "auto_renewal": 0.25,
            "current_term_end": 0.25,
            "notice_to_terminate_days": 0.20,
        },
        ground_truth={
            "auto_renewal": "no",
            "notice_to_terminate_days": 60,
            "current_term_end": "2026-06-30",
            "renewal_status": "will not renew",
        },
        answer="No, terminates on 2026-06-30",
        answer_choices=[
            "Yes, auto-renews with 60-day notice, term ends 2026-06-30",
            "No, terminates on 2026-06-30",
            "Yes, auto-renews with 30-day notice, term ends 2026-12-31",
            "No, terminates on 2026-12-31",
        ],
    )

    # ------------------------------------------------------------------
    # Task 7: cont_composite_01 — Total Project Cost
    # ------------------------------------------------------------------
    items += make_variants(
        base_id="cont_composite_01",
        domain="contracts",
        base_context=(
            "STATEMENT OF WORK NO. 2024-07 — Effective Date: October 1, 2024\n\n"
            "This Statement of Work ('SOW') is issued pursuant to the Master Services "
            "Agreement dated May 1, 2024, between Catalyst Engineering Partners, LLC "
            "('Provider') and Summit Health Systems, Inc. ('Client'). The Provider shall "
            "deliver a comprehensive electronic health records modernization project "
            "consisting of three distinct phases as described below.\n\n"
            "Phase 1 — Discovery and Requirements Gathering: The Provider shall conduct "
            "stakeholder interviews, document current-state workflows, and produce a "
            "detailed requirements specification. This phase is estimated at two hundred "
            "(200) billable hours at a rate of One Hundred Fifty Dollars ($150.00) per hour, "
            "for an estimated phase cost of $30,000.\n\n"
            "Phase 2 — Development and Integration: The Provider shall design, develop, and "
            "integrate the new EHR platform in accordance with the approved requirements "
            "specification. This phase is estimated at eight hundred (800) billable hours "
            "at a rate of One Hundred Seventy-Five Dollars ($175.00) per hour, for an "
            "estimated phase cost of $140,000.\n\n"
            "Phase 3 — Deployment and Go-Live Support: The Provider shall deploy the "
            "completed platform to the production environment and provide on-site go-live "
            "support for a period of four (4) weeks. This phase is estimated at one hundred "
            "(100) billable hours at a rate of Two Hundred Dollars ($200.00) per hour, for "
            "an estimated phase cost of $20,000.\n\n"
            "SECTION 5 — TOTAL PROJECT COST AND VOLUME DISCOUNT\n\n"
            "The total estimated project cost across all three phases is One Hundred Ninety "
            "Thousand Dollars ($190,000). In recognition of the project scope and the "
            "Client's commitment to engaging the Provider across all phases, a volume "
            "discount of five percent (5%) shall be applied to the total project cost. The "
            "final project cost after application of the volume discount shall be One "
            "Hundred Eighty Thousand Five Hundred Dollars ($180,500). This amount shall be "
            "invoiced on a milestone basis as each phase is completed."
        ),
        paraphrased_context=(
            "Under SOW No. 2024-07, Catalyst Engineering Partners is delivering a health "
            "records modernization project for Summit Health Systems in three phases.\n\n"
            "The discovery phase involves requirements gathering over 200 hours at $150/hr "
            "($30,000). Development and integration spans 800 hours at $175/hr ($140,000). "
            "The final deployment phase covers 100 hours at $200/hr ($20,000).\n\n"
            "Before any discount, the combined cost totals $190,000. Because the Client "
            "committed to the full three-phase engagement, the Provider applied a 5% volume "
            "discount, bringing the final project price to $180,500. Invoicing follows a "
            "milestone schedule aligned with phase completion."
        ),
        question="What is the total project cost after the volume discount?",
        schema={
            "phases": "list",
            "phase_rates": "list",
            "phase_hours": "list",
            "total_cost": "numeric",
            "discount_pct": "numeric",
            "final_cost": "numeric",
        },
        schema_descriptions={
            "phases": "Ordered list of project phase names",
            "phase_rates": "Hourly rate for each phase in order",
            "phase_hours": "Estimated hours for each phase in order",
            "total_cost": "Total cost before volume discount",
            "discount_pct": "Volume discount percentage applied",
            "final_cost": "Final project cost after discount",
        },
        field_weights={
            "final_cost": 0.30,
            "total_cost": 0.20,
            "discount_pct": 0.15,
            "phases": 0.10,
            "phase_rates": 0.15,
            "phase_hours": 0.10,
        },
        ground_truth={
            "phases": ["discovery", "development", "deployment"],
            "phase_rates": [150, 175, 200],
            "phase_hours": [200, 800, 100],
            "total_cost": 190000,
            "discount_pct": 5,
            "final_cost": 180500,
        },
        answer="$180,500",
        answer_choices=["$171,000", "$180,500", "$190,000", "$199,500"],
    )

    # ------------------------------------------------------------------
    # Task 8: cont_composite_02 — SLA Penalties
    # ------------------------------------------------------------------
    items += make_variants(
        base_id="cont_composite_02",
        domain="contracts",
        base_context=(
            "SERVICE LEVEL AGREEMENT — EXHIBIT B TO MANAGED SERVICES AGREEMENT\n"
            "Effective Date: April 1, 2025\n\n"
            "This Service Level Agreement ('SLA') is attached to and forms part of the "
            "Managed Services Agreement between Ironclad Cloud Services, Inc. ('Provider') "
            "and Beacon Enterprises, LLC ('Client'). The monthly service fee under the "
            "Managed Services Agreement is Two Hundred Thousand Dollars ($200,000). The "
            "Provider commits to the following performance targets for the duration of the "
            "Agreement.\n\n"
            "Section 2 — SLA Metrics and Targets:\n"
            "(a) Uptime Availability: The Provider shall maintain a minimum uptime of "
            "99.9% measured on a calendar-month basis, excluding scheduled maintenance "
            "windows communicated at least seventy-two (72) hours in advance.\n"
            "(b) Response Time: Average API response time shall not exceed 200 milliseconds "
            "as measured by the Provider's monitoring infrastructure over each calendar "
            "month.\n"
            "(c) Incident Resolution Time: Critical incidents (Severity 1) shall be resolved "
            "within four (4) hours of acknowledgment. Resolution time is measured from the "
            "timestamp of incident acknowledgment to the timestamp of confirmed resolution.\n\n"
            "Section 3 — SLA Breach Penalties:\n"
            "For each SLA metric that fails to meet its target in a given calendar month, "
            "the Provider shall credit the Client Five Thousand Dollars ($5,000) as a "
            "service-level penalty. Penalties are assessed independently for each metric; "
            "multiple breaches in the same month result in cumulative penalties. The total "
            "SLA penalties in any single calendar month shall not exceed ten percent (10%) "
            "of the monthly service fee (i.e., $20,000).\n\n"
            "Section 4 — Performance Report for March 2026:\n"
            "The Provider's monthly performance report for March 2026 recorded the following "
            "actual results:\n"
            "(a) Uptime Availability: 99.7% — BELOW TARGET (target: 99.9%)\n"
            "(b) Average Response Time: 250 milliseconds — BELOW TARGET (target: <200ms)\n"
            "(c) Incident Resolution Time: 5 hours — BELOW TARGET (target: <4 hours)\n"
            "All three metrics failed to meet their respective targets. Accordingly, three "
            "breach penalties of $5,000 each are assessed, totaling $15,000. This amount is "
            "below the monthly penalty cap of $20,000 and therefore applies in full."
        ),
        paraphrased_context=(
            "Ironclad Cloud Services and Beacon Enterprises have an SLA as part of their "
            "managed services agreement, which carries a $200,000 monthly fee. The SLA "
            "defines three key performance metrics: uptime must be at least 99.9%, average "
            "API response time must stay under 200 milliseconds, and critical incidents must "
            "be resolved within 4 hours.\n\n"
            "Each metric that misses its target in a given month triggers a $5,000 penalty "
            "credit to the Client. Multiple misses stack, but total penalties are capped at "
            "10% of the monthly fee ($20,000).\n\n"
            "In March 2026, all three metrics were breached: uptime came in at 99.7%, "
            "response time averaged 250ms, and incident resolution took 5 hours. Three "
            "penalties of $5,000 each yield a $15,000 total, which falls within the "
            "$20,000 cap."
        ),
        question="What is the total SLA penalty for this period?",
        schema={
            "sla_metrics": "list",
            "actual_values": "list",
            "breach_count": "numeric",
            "penalty_per_breach": "numeric",
            "total_penalty": "numeric",
            "cap_pct": "numeric",
        },
        schema_descriptions={
            "sla_metrics": "List of SLA metric names being tracked",
            "actual_values": "Actual measured values for each SLA metric in order",
            "breach_count": "Number of SLA metrics that breached their targets",
            "penalty_per_breach": "Dollar penalty assessed per breached metric",
            "total_penalty": "Total penalty amount for the period",
            "cap_pct": "Maximum penalty as a percentage of monthly service fee",
        },
        field_weights={
            "total_penalty": 0.30,
            "breach_count": 0.20,
            "penalty_per_breach": 0.15,
            "sla_metrics": 0.15,
            "cap_pct": 0.10,
            "actual_values": 0.10,
        },
        ground_truth={
            "sla_metrics": ["uptime", "response_time", "resolution_time"],
            "actual_values": [99.7, 250, 5],
            "breach_count": 3,
            "penalty_per_breach": 5000,
            "total_penalty": 15000,
            "cap_pct": 10,
        },
        answer="$15,000",
        answer_choices=["$5,000", "$10,000", "$15,000", "$20,000"],
    )

    return items
