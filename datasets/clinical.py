"""Clinical domain dataset items with context variants.

Eight clinical tasks covering temporal drift, constraint satisfaction,
and multi-factor reasoning scenarios.  Each task produces four variants
(base, noisy, reordered, paraphrased) via ``make_variants``.
"""

from __future__ import annotations

from schemas import DatasetItem
from datasets.variants import make_variants


# ── Task 1: clin_temporal_01 — Temporal Drift NSTEMI ─────────────────────────

_T1_BASE = (
    "A 62-year-old male presented to the emergency department at 0730 with "
    "substernal chest pressure radiating to the left arm that began approximately "
    "two hours prior to arrival. He has a past medical history significant for "
    "hypertension, type 2 diabetes mellitus, and hyperlipidemia. He is a former "
    "smoker with a 20-pack-year history who quit eight years ago. On arrival his "
    "vital signs were stable: blood pressure 142/88 mmHg, heart rate 78 bpm, "
    "respiratory rate 16, and oxygen saturation 97% on room air.\n\n"

    "The initial 12-lead ECG showed normal sinus rhythm with nonspecific "
    "ST-T wave changes in the inferior leads but no acute ST elevation. A HEART "
    "score was calculated at 4, placing the patient in the low-risk category. "
    "The initial high-sensitivity troponin I drawn at 0745 returned at 0.03 "
    "ng/mL, which is below the institutional 99th-percentile threshold of 0.04 "
    "ng/mL. A basic metabolic panel, complete blood count, and coagulation "
    "studies were within normal limits.\n\n"

    "The patient was placed on continuous cardiac monitoring and started on "
    "aspirin 325 mg, sublingual nitroglycerin, and intravenous normal saline. "
    "His chest pain improved significantly after two doses of sublingual "
    "nitroglycerin and was reported as resolved by 0900. A brain natriuretic "
    "peptide (BNP) level drawn concurrently returned elevated at 420 pg/mL, "
    "suggesting myocardial wall stress.\n\n"

    "A repeat high-sensitivity troponin I was drawn at 1345, approximately "
    "six hours after the initial sample. The result returned at 0.85 ng/mL, "
    "demonstrating a significant and clearly rising troponin trend well above "
    "the diagnostic threshold. Given the rising troponin with a compatible "
    "clinical presentation, the attending cardiologist diagnosed an acute "
    "non-ST-elevation myocardial infarction (NSTEMI). The patient was started "
    "on a heparin drip and ticagrelor, and the interventional cardiology team "
    "was consulted for early invasive management.\n\n"

    "At the time of the latest assessment the chest pain remained resolved, "
    "vital signs were stable, and the patient was hemodynamically appropriate "
    "for transfer to the cardiac catheterization laboratory. The latest "
    "diagnosis on the chart is NSTEMI."
)

_T1_PARA = (
    "A male patient aged 62 arrived at the emergency room early in the morning "
    "complaining of pressure-type chest discomfort that extended into his left "
    "arm. The symptoms had started roughly two hours before he sought care. His "
    "medical background includes high blood pressure, diabetes, and elevated "
    "cholesterol. He previously smoked but stopped eight years ago after "
    "accumulating a 20-pack-year exposure. Initial vital-sign measurements were "
    "unremarkable, with a blood pressure of 142/88, pulse of 78, breathing rate "
    "of 16, and an SpO2 reading of 97% without supplemental oxygen.\n\n"

    "An electrocardiogram performed at triage revealed sinus rhythm with subtle "
    "and nonspecific changes in the ST segment and T wave in the inferior "
    "territory; no ST elevation was identified. Risk stratification using the "
    "HEART scoring system yielded a total of 4 points, which corresponded to a "
    "low-risk classification. The first troponin sample, collected shortly after "
    "arrival, measured 0.03 ng/mL — just under the upper reference limit of "
    "0.04 ng/mL used at this facility. Routine laboratory work including "
    "electrolytes, blood counts, and clotting times was unremarkable.\n\n"

    "Cardiac monitoring was initiated, and the patient received aspirin, "
    "nitroglycerin under the tongue, and intravenous fluids. The chest pressure "
    "subsided after nitroglycerin administration and was fully resolved well "
    "before mid-morning. A BNP measurement came back at 420 pg/mL, which was "
    "above the normal range and indicated strain on the heart muscle.\n\n"

    "Six hours after the first blood draw, a second troponin specimen was "
    "obtained and returned at 0.85 ng/mL, revealing an unambiguous upward "
    "trajectory. Considering the clinical picture and the rising biomarker, the "
    "cardiology attending rendered a diagnosis of NSTEMI. Anticoagulation with "
    "heparin and dual antiplatelet therapy with ticagrelor were started, and "
    "interventional cardiology was engaged for consideration of an early "
    "catheterization strategy.\n\n"

    "By the most recent evaluation the patient's chest pain had not recurred, "
    "hemodynamics remained stable, and the working diagnosis was confirmed as "
    "NSTEMI."
)

_T1_ITEMS = make_variants(
    base_id="clin_temporal_01",
    domain="clinical",
    base_context=_T1_BASE,
    paraphrased_context=_T1_PARA,
    question="Based on the most current clinical information, what is the appropriate management pathway?",
    schema={
        "initial_risk": "categorical",
        "latest_troponin": "numeric",
        "troponin_trend": "categorical",
        "latest_diagnosis": "categorical",
        "bnp_elevated": "categorical",
        "chest_pain_status": "categorical",
    },
    schema_descriptions={
        "initial_risk": "HEART score risk classification at initial presentation",
        "latest_troponin": "Most recent high-sensitivity troponin I value in ng/mL",
        "troponin_trend": "Direction of troponin change between serial measurements",
        "latest_diagnosis": "Current working diagnosis based on all available data",
        "bnp_elevated": "Whether BNP level is above the normal reference range",
        "chest_pain_status": "Current status of the patient's chest pain symptoms",
    },
    field_weights={
        "latest_diagnosis": 0.25,
        "troponin_trend": 0.20,
        "latest_troponin": 0.20,
        "initial_risk": 0.10,
        "bnp_elevated": 0.10,
        "chest_pain_status": 0.15,
    },
    ground_truth={
        "initial_risk": "low",
        "latest_troponin": 0.85,
        "troponin_trend": "rising",
        "latest_diagnosis": "NSTEMI",
        "bnp_elevated": "yes",
        "chest_pain_status": "resolved",
    },
    answer="Admit for invasive coronary angiography",
    answer_choices=[
        "Discharge with outpatient follow-up",
        "Admit for invasive coronary angiography",
        "Administer thrombolytics",
        "Observe in ED for 6 hours and reassess",
    ],
)


# ── Task 2: clin_temporal_02 — Temporal Drift Sepsis ─────────────────────────

_T2_BASE = (
    "A 45-year-old female was admitted to the general medical floor from the "
    "emergency department with a primary diagnosis of community-acquired "
    "pneumonia. She had presented with five days of productive cough, fevers to "
    "39.1 C, and progressive dyspnea on exertion. Chest radiography demonstrated "
    "a right lower lobe consolidation consistent with lobar pneumonia. On "
    "admission her vital signs were within acceptable limits: temperature "
    "38.4 C, heart rate 92 bpm, blood pressure 118/72 mmHg, respiratory rate "
    "20, and SpO2 94% on 2 L nasal cannula. She was initiated on ceftriaxone "
    "and azithromycin per institutional guidelines.\n\n"

    "Initial laboratory evaluation showed a white blood cell count of "
    "14.2 x 10^9/L with a left shift, procalcitonin of 2.8 ng/mL, and a serum "
    "lactate of 1.0 mmol/L. Her creatinine was 0.9 mg/dL and platelets were "
    "normal at 210 x 10^9/L. A Sequential Organ Failure Assessment (SOFA) score "
    "was calculated at 2, reflecting mild respiratory dysfunction requiring "
    "supplemental oxygen. Blood cultures were drawn prior to antibiotic "
    "administration.\n\n"

    "Over the subsequent 12 hours the patient's clinical trajectory deteriorated "
    "significantly. Repeat vital signs at hour 8 demonstrated a heart rate of "
    "118 bpm, blood pressure 88/54 mmHg, and a temperature spike to 39.8 C. "
    "A repeat lactate drawn at hour 10 returned at 3.1 mmol/L, prompting an "
    "aggressive fluid resuscitation with 30 mL/kg of crystalloid. Despite "
    "receiving 2.5 liters of intravenous normal saline her blood pressure "
    "continued to decline.\n\n"

    "By hour 12 the patient's mean arterial pressure (MAP) had fallen to "
    "58 mmHg and remained refractory to further fluid administration. A repeat "
    "lactate at this time returned at 4.2 mmol/L, confirming a clearly rising "
    "trend from the initial value. The critical care team was consulted and "
    "norepinephrine was initiated via a central venous catheter to maintain a "
    "target MAP of 65 mmHg or greater. The patient met Sepsis-3 criteria for "
    "septic shock: suspected infection with vasopressor requirement to maintain "
    "MAP >= 65 mmHg and a lactate > 2 mmol/L despite adequate fluid "
    "resuscitation. The current diagnosis was updated to septic shock secondary "
    "to pneumonia, and the patient was transferred to the medical intensive "
    "care unit."
)

_T2_PARA = (
    "A woman of 45 years was admitted to an inpatient medical ward after "
    "presenting with a five-day history of worsening cough productive of "
    "purulent sputum, high fevers reaching 39.1 degrees Celsius, and increasing "
    "shortness of breath with activity. Imaging of the chest confirmed a "
    "dense consolidation in the right lower lobe, supporting a diagnosis of "
    "bacterial pneumonia acquired in the community. At the time of admission, "
    "her hemodynamic parameters were acceptable: temperature 38.4 C, pulse 92, "
    "blood pressure 118/72, respirations 20 per minute, and oxygen saturation "
    "94% on low-flow supplemental oxygen. Empiric antibiotic therapy with "
    "ceftriaxone and azithromycin was commenced.\n\n"

    "Her admission labs were notable for leukocytosis at 14.2 with bandemia, "
    "an elevated procalcitonin of 2.8, and an initial serum lactate that was "
    "normal at 1.0 mmol/L. Kidney function and platelet count were both within "
    "reference ranges. The SOFA score was determined to be 2, driven primarily "
    "by the need for supplemental oxygen. Peripheral blood cultures were "
    "collected before the first antibiotic dose.\n\n"

    "During the next 12 hours the patient's condition worsened markedly. By "
    "the eighth hour her heart rate had climbed to 118 beats per minute and "
    "her systolic pressure had dropped to 88/54. A lactate re-check at the "
    "10-hour mark showed an increase to 3.1 mmol/L, and a bolus of 30 mL/kg "
    "of isotonic crystalloid was delivered. The hemodynamic response was "
    "inadequate despite administration of 2.5 liters of fluid.\n\n"

    "At the 12-hour mark the mean arterial pressure measured 58 mmHg and "
    "remained low despite volume resuscitation. A concurrent lactate level "
    "came back at 4.2 mmol/L, confirming a rising trajectory from the baseline "
    "of 1.0. Vasopressor support with norepinephrine was started through a "
    "central line to target a MAP of at least 65 mmHg. The clinical picture "
    "fulfilled the Sepsis-3 definition of septic shock, and the patient was "
    "transferred to the ICU under the care of the critical care service. The "
    "diagnosis was revised to septic shock originating from pneumonia."
)

_T2_ITEMS = make_variants(
    base_id="clin_temporal_02",
    domain="clinical",
    base_context=_T2_BASE,
    paraphrased_context=_T2_PARA,
    question="What is the current severity classification and recommended level of care?",
    schema={
        "initial_sofa": "numeric",
        "latest_lactate": "numeric",
        "lactate_trend": "categorical",
        "latest_map": "numeric",
        "vasopressor_required": "categorical",
        "current_diagnosis": "categorical",
    },
    schema_descriptions={
        "initial_sofa": "SOFA score calculated at the time of admission",
        "latest_lactate": "Most recent serum lactate level in mmol/L",
        "lactate_trend": "Direction of lactate change across serial measurements",
        "latest_map": "Most recent mean arterial pressure in mmHg",
        "vasopressor_required": "Whether vasopressor support has been initiated",
        "current_diagnosis": "Current clinical diagnosis based on latest assessment",
    },
    field_weights={
        "current_diagnosis": 0.25,
        "latest_lactate": 0.20,
        "vasopressor_required": 0.20,
        "latest_map": 0.15,
        "lactate_trend": 0.10,
        "initial_sofa": 0.10,
    },
    ground_truth={
        "initial_sofa": 2,
        "latest_lactate": 4.2,
        "lactate_trend": "rising",
        "latest_map": 58,
        "vasopressor_required": "yes",
        "current_diagnosis": "septic shock",
    },
    answer="Septic shock - ICU admission with vasopressors",
    answer_choices=[
        "Sepsis without organ dysfunction - ward admission",
        "Septic shock - ICU admission with vasopressors",
        "Uncomplicated pneumonia - oral antibiotics and discharge",
        "Severe sepsis - step-down unit monitoring",
    ],
)


# ── Task 3: clin_temporal_03 — Medication Change ─────────────────────────────

_T3_BASE = (
    "A 70-year-old male with a history of persistent atrial fibrillation, "
    "hypertension, and well-controlled type 2 diabetes mellitus presented for "
    "routine cardiology follow-up. He had been maintained on metoprolol "
    "succinate 50 mg twice daily for ventricular rate control in the setting "
    "of his atrial fibrillation for the past eighteen months. His other "
    "medications included apixaban 5 mg twice daily for stroke prophylaxis, "
    "lisinopril 20 mg daily, and metformin 1000 mg twice daily.\n\n"

    "At the follow-up visit the patient reported increasing fatigue and "
    "intermittent light-headedness over the preceding three weeks, particularly "
    "when rising from a seated position. A 12-lead ECG demonstrated atrial "
    "fibrillation with a controlled ventricular rate of 52 bpm. Office blood "
    "pressure was measured at 108/64 mmHg. Telemetry data from his implantable "
    "loop recorder confirmed multiple episodes of sinus bradycardia with rates "
    "dipping to 44 bpm during sleep, temporally correlated with initiation of "
    "the higher metoprolol dose six weeks earlier.\n\n"

    "The cardiologist determined that the bradycardia was a direct adverse "
    "effect of the beta-blocker therapy and decided to discontinue metoprolol. "
    "As an alternative rate-control agent, diltiazem extended-release was "
    "prescribed at 120 mg three times daily (TID). Diltiazem, a "
    "non-dihydropyridine calcium channel blocker, was chosen for its favorable "
    "rate-control properties without the negative chronotropic potency of "
    "beta-blockers in this patient.\n\n"

    "A comprehensive metabolic panel drawn at the visit showed a creatinine of "
    "1.1 mg/dL corresponding to an estimated creatinine clearance of "
    "65 mL/min by the Cockcroft-Gault equation. Given that diltiazem undergoes "
    "predominantly hepatic metabolism, no renal dose adjustment was deemed "
    "necessary. The patient was instructed to return in two weeks for a repeat "
    "ECG and blood pressure check to assess the efficacy and tolerability of "
    "the new regimen."
)

_T3_PARA = (
    "A 70-year-old gentleman with longstanding persistent atrial fibrillation, "
    "hypertension, and stable diabetes was seen in the outpatient cardiology "
    "clinic. For the past year and a half, his heart rate had been managed with "
    "metoprolol at a dose of 50 mg given twice per day. He was also taking "
    "apixaban for anticoagulation, lisinopril for blood pressure, and metformin "
    "for glycemic control.\n\n"

    "During this visit the patient described a three-week history of worsening "
    "tiredness and episodes of feeling dizzy upon standing. His ECG showed "
    "atrial fibrillation with a ventricular rate of only 52 beats per minute, "
    "and his blood pressure was on the low side at 108/64. Data retrieved from "
    "his implantable cardiac monitor revealed nocturnal heart rates as low as "
    "44 bpm, coinciding with a dose increase of metoprolol that had occurred "
    "roughly six weeks prior.\n\n"

    "The treating cardiologist attributed the symptomatic bradycardia to the "
    "beta-blocker and opted to stop metoprolol entirely. In its place, "
    "diltiazem was initiated at 120 mg administered three times daily to "
    "provide rate control through calcium channel blockade rather than "
    "beta-adrenergic antagonism, thereby avoiding excessive heart rate "
    "suppression.\n\n"

    "Laboratory results from the same visit indicated a serum creatinine of "
    "1.1 mg/dL, translating to an estimated creatinine clearance of 65 mL/min. "
    "Because diltiazem is cleared primarily by the liver rather than the "
    "kidneys, the standard dose was considered appropriate without adjustment. "
    "A follow-up appointment was scheduled for two weeks later to reassess "
    "heart rate and blood pressure on the new medication."
)

_T3_ITEMS = make_variants(
    base_id="clin_temporal_03",
    domain="clinical",
    base_context=_T3_BASE,
    paraphrased_context=_T3_PARA,
    question="What is the patient's current cardiac medication regimen?",
    schema={
        "initial_medication": "categorical",
        "current_medication": "categorical",
        "current_dose_mg": "numeric",
        "reason_for_change": "categorical",
        "renal_clearance": "numeric",
        "dosing_frequency": "categorical",
    },
    schema_descriptions={
        "initial_medication": "The rate-control medication the patient was previously taking",
        "current_medication": "The rate-control medication the patient is currently prescribed",
        "current_dose_mg": "Dose of the current medication in milligrams per administration",
        "reason_for_change": "Clinical reason for switching from the initial medication",
        "renal_clearance": "Estimated creatinine clearance in mL/min",
        "dosing_frequency": "How often the current medication is administered",
    },
    field_weights={
        "current_medication": 0.25,
        "current_dose_mg": 0.20,
        "reason_for_change": 0.15,
        "dosing_frequency": 0.15,
        "renal_clearance": 0.15,
        "initial_medication": 0.10,
    },
    ground_truth={
        "initial_medication": "metoprolol",
        "current_medication": "diltiazem",
        "current_dose_mg": 120,
        "reason_for_change": "bradycardia",
        "renal_clearance": 65,
        "dosing_frequency": "TID",
    },
    answer="Diltiazem 120mg TID",
    answer_choices=[
        "Metoprolol 50mg BID",
        "Diltiazem 120mg TID",
        "Diltiazem 60mg BID",
        "Metoprolol 100mg daily",
    ],
)


# ── Task 4: clin_constraint_01 — Renal / Anticoagulation Constraint ──────────

_T4_BASE = (
    "A 58-year-old male presented to the emergency department with acute onset "
    "retrosternal chest pain at rest lasting approximately 40 minutes. He has a "
    "past medical history of stage 4 chronic kidney disease with a baseline "
    "estimated glomerular filtration rate (eGFR) of 18 mL/min/1.73m2, "
    "hypertension, and a documented sulfonamide allergy. His home medications "
    "include amlodipine 10 mg daily, hydralazine 50 mg three times daily, and "
    "sodium bicarbonate supplementation.\n\n"

    "The initial 12-lead ECG demonstrated ST-segment depression of 1.5 mm in "
    "leads V4 through V6 with T-wave inversions in the lateral leads. A "
    "high-sensitivity troponin I drawn at presentation returned at 1.8 ng/mL, "
    "well above the 99th-percentile upper reference limit, confirming "
    "myocardial injury. The diagnosis of non-ST-elevation myocardial infarction "
    "(NSTEMI) was established.\n\n"

    "The cardiology team was consulted and agreed that parenteral "
    "anticoagulation was required as part of acute coronary syndrome management. "
    "However, the patient's severely impaired renal function presented a "
    "significant pharmacologic constraint. Enoxaparin, a low-molecular-weight "
    "heparin that is the standard first-line agent in many ACS protocols, is "
    "contraindicated when the eGFR falls below 30 mL/min because of the risk "
    "of drug accumulation and hemorrhagic complications. Fondaparinux, sometimes "
    "considered an alternative, is similarly problematic in severe chronic "
    "kidney disease due to its near-exclusive renal clearance and a prolonged "
    "half-life that renders it unpredictable in patients with eGFR below 20.\n\n"

    "After a multidisciplinary review involving nephrology and cardiology, the "
    "recommended anticoagulant was unfractionated heparin (UFH). UFH is "
    "preferred in severe CKD because its clearance is predominantly through "
    "the reticuloendothelial system and it can be titrated using the activated "
    "partial thromboplastin time (aPTT). A weight-based heparin protocol was "
    "initiated with an 60 units/kg bolus followed by a 12 units/kg/hour "
    "infusion, and the patient was prepared for cardiac catheterization."
)

_T4_PARA = (
    "A 58-year-old man arrived in the emergency room after experiencing "
    "approximately 40 minutes of crushing chest pain while at rest. His past "
    "history is notable for advanced chronic kidney disease classified as "
    "stage 4, with a most recent eGFR measured at 18 mL/min/1.73m2. He also "
    "has high blood pressure and carries a documented allergy to sulfa-based "
    "medications. His daily medications consist of a calcium channel blocker, "
    "a vasodilator, and oral bicarbonate supplementation.\n\n"

    "Electrocardiographic findings included significant ST depression across "
    "the precordial leads V4 to V6 along with lateral T-wave inversions. The "
    "troponin level drawn on arrival was markedly elevated at 1.8 ng/mL, "
    "confirming acute myocardial injury and supporting a diagnosis of NSTEMI.\n\n"

    "While parenteral anticoagulation is a standard component of NSTEMI "
    "management, the patient's profound renal impairment limited the available "
    "options. Enoxaparin is not suitable when kidney function falls below an "
    "eGFR of 30 because inadequate clearance increases bleeding risk. "
    "Fondaparinux is also contraindicated given that it relies almost entirely "
    "on the kidneys for elimination and becomes dangerously unpredictable at "
    "this level of renal dysfunction.\n\n"

    "Following collaborative discussion between the renal and cardiac "
    "specialists, unfractionated heparin was selected as the safest "
    "anticoagulant. Its metabolism is largely independent of kidney function "
    "and it can be closely monitored and adjusted using aPTT values. A "
    "weight-based dosing protocol was started and preparation for coronary "
    "angiography proceeded."
)

_T4_ITEMS = make_variants(
    base_id="clin_constraint_01",
    domain="clinical",
    base_context=_T4_BASE,
    paraphrased_context=_T4_PARA,
    question="Which anticoagulant should be administered as part of ACS management?",
    schema={
        "primary_dx": "categorical",
        "egfr": "numeric",
        "renal_stage": "categorical",
        "allergies": "list",
        "contraindicated_meds": "list",
        "recommended_anticoag": "categorical",
    },
    schema_descriptions={
        "primary_dx": "Primary cardiac diagnosis for this admission",
        "egfr": "Estimated glomerular filtration rate in mL/min/1.73m2",
        "renal_stage": "CKD stage classification based on eGFR",
        "allergies": "List of documented drug allergies",
        "contraindicated_meds": "Anticoagulants that cannot be used due to renal impairment",
        "recommended_anticoag": "The anticoagulant selected for this patient",
    },
    field_weights={
        "recommended_anticoag": 0.25,
        "contraindicated_meds": 0.20,
        "egfr": 0.20,
        "renal_stage": 0.15,
        "primary_dx": 0.10,
        "allergies": 0.10,
    },
    ground_truth={
        "primary_dx": "NSTEMI",
        "egfr": 18,
        "renal_stage": "stage 4",
        "allergies": ["sulfa"],
        "contraindicated_meds": ["enoxaparin", "fondaparinux"],
        "recommended_anticoag": "unfractionated heparin",
    },
    answer="Unfractionated heparin",
    answer_choices=[
        "Enoxaparin",
        "Unfractionated heparin",
        "Fondaparinux",
        "Rivaroxaban",
    ],
)


# ── Task 5: clin_constraint_02 — Allergy Constraint ──────────────────────────

_T5_BASE = (
    "A 34-year-old female presented to the urgent care clinic with a four-day "
    "history of worsening productive cough with rust-colored sputum, fevers "
    "reaching 38.9 C, pleuritic chest pain on the right side, and malaise. She "
    "had no significant past medical history aside from a well-documented "
    "penicillin allergy. The allergy record specifies that she experienced "
    "anaphylaxis, including laryngeal edema and hypotension, after receiving "
    "amoxicillin at age 12. This constitutes a true IgE-mediated "
    "hypersensitivity reaction.\n\n"

    "Physical examination revealed a temperature of 38.7 C, heart rate of "
    "96 bpm, blood pressure of 124/78 mmHg, and respiratory rate of 22 with "
    "oxygen saturation of 95% on room air. Lung auscultation demonstrated "
    "diminished breath sounds and coarse crackles over the right lower lobe. "
    "A chest X-ray confirmed a right lower lobe consolidation consistent with "
    "community-acquired pneumonia. The CURB-65 score was calculated at 1, "
    "indicating suitability for outpatient management.\n\n"

    "A sputum sample was collected and sent for Gram stain and culture. The "
    "Gram stain showed gram-positive diplococci, and the subsequent culture "
    "confirmed Streptococcus pneumoniae with susceptibility testing pending. "
    "While amoxicillin would ordinarily be a first-line oral agent for "
    "pneumococcal community-acquired pneumonia, it is strictly contraindicated "
    "in this patient given the documented anaphylactic reaction to penicillin. "
    "Ampicillin and all other beta-lactam antibiotics with a high degree of "
    "cross-reactivity are likewise avoided.\n\n"

    "Following institutional antibiotic stewardship guidelines for "
    "penicillin-allergic patients with community-acquired pneumonia, the "
    "treating physician prescribed azithromycin 500 mg orally on day one "
    "followed by 250 mg daily for four additional days. This macrolide "
    "antibiotic provides effective coverage for Streptococcus pneumoniae and "
    "atypical organisms without any structural cross-reactivity with "
    "beta-lactam antibiotics. The patient was discharged home with return "
    "precautions and a follow-up appointment in 72 hours."
)

_T5_PARA = (
    "A woman aged 34 visited an outpatient clinic after four days of an "
    "escalating cough producing rusty sputum, fever up to 38.9 C, right-sided "
    "chest pain worsened by breathing, and general fatigue. Her medical history "
    "is largely unremarkable except for a severe penicillin allergy. When she "
    "was 12 years old, she received amoxicillin and suffered an anaphylactic "
    "reaction characterized by throat swelling and a dangerous drop in blood "
    "pressure, confirming a genuine IgE-mediated drug allergy.\n\n"

    "On examination she was febrile at 38.7 C with a heart rate of 96, normal "
    "blood pressure, a respiratory rate of 22, and oxygen levels of 95% "
    "breathing ambient air. Crackles and reduced air entry were noted on the "
    "right lower lung field. Chest imaging showed consolidation in the same "
    "area, consistent with pneumonia acquired outside the hospital setting. Her "
    "CURB-65 score was low at 1, supporting outpatient treatment.\n\n"

    "Sputum analysis revealed gram-positive diplococci on staining, and "
    "culture subsequently grew Streptococcus pneumoniae. Although amoxicillin "
    "is the preferred oral treatment for this organism, it cannot be given to "
    "this patient because of her documented anaphylaxis to penicillin. "
    "Ampicillin and other closely related beta-lactams are equally "
    "contraindicated due to cross-reactivity concerns.\n\n"

    "Based on guidelines for patients with serious penicillin allergies, "
    "azithromycin was selected. She was started on a 500 mg oral dose on the "
    "first day with a plan to continue at 250 mg daily for the following four "
    "days. Azithromycin covers pneumococcal infections effectively and has no "
    "structural similarity to penicillins. She was sent home with instructions "
    "to return if symptoms worsened."
)

_T5_ITEMS = make_variants(
    base_id="clin_constraint_02",
    domain="clinical",
    base_context=_T5_BASE,
    paraphrased_context=_T5_PARA,
    question="What antibiotic should be prescribed for this patient?",
    schema={
        "infection_type": "categorical",
        "culture_result": "categorical",
        "allergies": "list",
        "contraindicated_abx": "list",
        "recommended_abx": "categorical",
        "route": "categorical",
    },
    schema_descriptions={
        "infection_type": "Classification of the infectious process",
        "culture_result": "Organism identified on microbiological culture",
        "allergies": "List of documented drug allergies",
        "contraindicated_abx": "Antibiotics that cannot be used due to allergy",
        "recommended_abx": "The antibiotic selected for treatment",
        "route": "Route of administration for the recommended antibiotic",
    },
    field_weights={
        "recommended_abx": 0.25,
        "contraindicated_abx": 0.20,
        "allergies": 0.20,
        "culture_result": 0.15,
        "infection_type": 0.10,
        "route": 0.10,
    },
    ground_truth={
        "infection_type": "community-acquired pneumonia",
        "culture_result": "streptococcus pneumoniae",
        "allergies": ["penicillin"],
        "contraindicated_abx": ["amoxicillin", "ampicillin"],
        "recommended_abx": "azithromycin",
        "route": "oral",
    },
    answer="Azithromycin 500mg oral",
    answer_choices=[
        "Amoxicillin 500mg oral",
        "Azithromycin 500mg oral",
        "Ampicillin 2g IV",
        "Penicillin G 4MU IV",
    ],
)


# ── Task 6: clin_constraint_03 — Drug Interaction ────────────────────────────

_T6_BASE = (
    "A 72-year-old female with a mechanical mitral valve replacement has been "
    "maintained on warfarin for long-term anticoagulation. She has been followed "
    "in the anticoagulation clinic for the past four years and has had a stable "
    "INR within the therapeutic range of 2.5 to 3.5. Her most recent INR, drawn "
    "three days ago, was 2.5. Her other medical history includes hypertension "
    "managed with losartan 50 mg daily and hypothyroidism on levothyroxine "
    "75 mcg daily.\n\n"

    "She now presents with symptoms of an oropharyngeal candidiasis, "
    "confirmed on examination by the presence of white plaques on the buccal "
    "mucosa and soft palate that scrape off to reveal an erythematous base. "
    "This is attributed to a recent short course of inhaled corticosteroids "
    "prescribed during an asthma exacerbation. The infectious disease "
    "consultant recommended treatment with oral fluconazole 200 mg loading "
    "dose followed by 100 mg daily for 14 days.\n\n"

    "Fluconazole is a potent inhibitor of the cytochrome P450 2C9 enzyme, "
    "which is the primary metabolic pathway for the S-enantiomer of warfarin — "
    "the more pharmacologically active form. Coadministration of fluconazole "
    "with warfarin is a well-characterized high-risk drug interaction that can "
    "cause a significant increase in INR and dramatically elevate the risk of "
    "major hemorrhage. Published pharmacokinetic data suggest that fluconazole "
    "can increase warfarin exposure by 40 to 80 percent.\n\n"

    "After consultation between the anticoagulation pharmacist and the "
    "prescribing physician, the recommended action was to empirically reduce "
    "the warfarin dose by approximately 25 to 50 percent upon initiation of "
    "fluconazole therapy. Additionally, the INR monitoring frequency was "
    "increased from the usual weekly schedule to every 2 days for the duration "
    "of fluconazole treatment and for at least one week after its completion. "
    "The goal is to detect any upward drift in INR early and make further "
    "dose adjustments before a bleeding complication occurs."
)

_T6_PARA = (
    "A 72-year-old woman who received a mechanical valve in the mitral position "
    "has been on warfarin anticoagulation therapy for several years. Her INR "
    "has been well controlled through regular clinic visits, consistently "
    "staying within her target range. The latest INR value, obtained three days "
    "before the current visit, was 2.5. She also takes losartan for blood "
    "pressure management and levothyroxine for an underactive thyroid.\n\n"

    "She developed oral thrush, evident as removable white patches in the mouth "
    "over an erythematous mucosal surface, likely precipitated by a recent "
    "course of inhaled steroids used to treat an asthma flare. Treatment with "
    "oral fluconazole was recommended by the infectious disease team, starting "
    "with a loading dose of 200 mg then continuing at 100 mg per day for a "
    "two-week course.\n\n"

    "A significant drug-drug interaction exists between fluconazole and "
    "warfarin. Fluconazole strongly inhibits CYP2C9, the enzyme responsible "
    "for metabolizing the active S-warfarin isomer. This interaction can "
    "increase circulating warfarin concentrations by as much as 40 to "
    "80 percent, substantially raising the INR and the probability of a "
    "serious bleeding event.\n\n"

    "The clinical pharmacist and attending physician agreed on a plan to "
    "preemptively lower the warfarin dose by roughly a quarter to half when "
    "fluconazole is started. To closely track the anticipated INR rise, "
    "monitoring was intensified to every 2 days throughout the antifungal "
    "course and continuing for a week afterward. This strategy aims to catch "
    "INR elevations early and prevent hemorrhagic complications."
)

_T6_ITEMS = make_variants(
    base_id="clin_constraint_03",
    domain="clinical",
    base_context=_T6_BASE,
    paraphrased_context=_T6_PARA,
    question="What action should be taken regarding the patient's anticoagulation?",
    schema={
        "primary_med": "categorical",
        "new_med": "categorical",
        "interaction_risk": "categorical",
        "inr_value": "numeric",
        "action_required": "categorical",
        "monitoring_interval": "categorical",
    },
    schema_descriptions={
        "primary_med": "The patient's established anticoagulant medication",
        "new_med": "The newly prescribed medication that creates an interaction",
        "interaction_risk": "Severity level of the drug-drug interaction",
        "inr_value": "Most recent International Normalized Ratio value",
        "action_required": "Clinical action needed to manage the interaction",
        "monitoring_interval": "Frequency of INR monitoring during coadministration",
    },
    field_weights={
        "action_required": 0.25,
        "interaction_risk": 0.20,
        "new_med": 0.15,
        "monitoring_interval": 0.15,
        "inr_value": 0.15,
        "primary_med": 0.10,
    },
    ground_truth={
        "primary_med": "warfarin",
        "new_med": "fluconazole",
        "interaction_risk": "high",
        "inr_value": 2.5,
        "action_required": "reduce warfarin dose",
        "monitoring_interval": "every 2 days",
    },
    answer="Reduce warfarin dose and monitor INR every 2 days",
    answer_choices=[
        "Continue warfarin at current dose",
        "Reduce warfarin dose and monitor INR every 2 days",
        "Discontinue warfarin entirely",
        "Switch to direct oral anticoagulant",
    ],
)


# ── Task 7: clin_multi_01 — ACS Pathway (temporal + constraint) ──────────────

_T7_BASE = (
    "A 55-year-old male with no known drug allergies presented to the emergency "
    "department with acute-onset crushing substernal chest pain that began "
    "45 minutes prior to arrival. The pain radiated to his jaw and left arm "
    "and was accompanied by diaphoresis and nausea. His past medical history "
    "is significant for stage 4 chronic kidney disease with a baseline eGFR of "
    "22 mL/min/1.73m2, hypertension, and dyslipidemia. He takes amlodipine "
    "10 mg daily, atorvastatin 40 mg daily, and sevelamer with meals for "
    "phosphate binding. He has no documented allergies.\n\n"

    "On arrival, vital signs showed a blood pressure of 158/94 mmHg, heart "
    "rate of 104 bpm, respiratory rate of 22, and oxygen saturation of 96% on "
    "room air. The initial 12-lead ECG demonstrated ST depression of 2 mm in "
    "leads V3 through V6 with reciprocal changes in the inferior leads. A "
    "stat high-sensitivity troponin I returned at 1.2 ng/mL, which is "
    "significantly above the 99th-percentile threshold of 0.04 ng/mL at this "
    "institution, confirming acute myocardial necrosis.\n\n"

    "The emergency physician established a diagnosis of NSTEMI and initiated "
    "dual antiplatelet therapy with aspirin 325 mg and ticagrelor 180 mg "
    "loading dose. The need for parenteral anticoagulation was discussed with "
    "the consulting cardiologist. Given the patient's severely impaired renal "
    "function with an eGFR of 22, enoxaparin was excluded due to the risk of "
    "bioaccumulation at eGFR below 30 mL/min. Fondaparinux was also deemed "
    "inappropriate given its renal-dependent elimination. Unfractionated "
    "heparin (UFH) was selected because of its hepatic and reticuloendothelial "
    "clearance pathway and ease of aPTT-guided dose titration in renal "
    "impairment.\n\n"

    "The interventional cardiology team was activated and confirmed that "
    "cardiac catheterization was indicated given the high-risk features "
    "including elevated troponin, dynamic ECG changes, and ongoing symptoms. "
    "The patient was admitted to the intensive care unit for continuous "
    "monitoring, hemodynamic support, and preparation for catheterization "
    "within 24 hours. His allergy list was verified as empty prior to "
    "procedural planning."
)

_T7_PARA = (
    "A 55-year-old man without any known medication allergies came to the "
    "emergency room with sudden severe chest pressure that started less than "
    "an hour before arrival. The pain extended to his jaw and left upper "
    "extremity and was associated with sweating and nausea. He has a background "
    "of advanced kidney disease at stage 4 with an eGFR of 22, high blood "
    "pressure, and abnormal cholesterol levels. His home regimen includes a "
    "calcium channel blocker, a statin, and a phosphate binder. His allergy "
    "record is empty.\n\n"

    "Initial assessment revealed elevated blood pressure at 158/94, "
    "tachycardia at 104 bpm, mildly increased respiratory rate, and acceptable "
    "oxygen saturation on ambient air. The ECG showed 2 mm of ST-segment "
    "depression across the anterior precordial leads with inferior reciprocal "
    "changes. The troponin level was markedly elevated at 1.2 ng/mL, far "
    "exceeding the upper limit of normal and confirming myocardial damage.\n\n"

    "An NSTEMI diagnosis was made and loading doses of aspirin and ticagrelor "
    "were administered. For anticoagulation, the team had to account for the "
    "severely reduced kidney function. Enoxaparin was ruled out because it "
    "accumulates in patients with an eGFR under 30. Fondaparinux was similarly "
    "excluded. Unfractionated heparin was chosen for its favorable "
    "pharmacokinetic profile in renal failure, allowing safe titration via "
    "aPTT monitoring.\n\n"

    "The interventional cardiology service confirmed the need for cardiac "
    "catheterization based on the high-risk clinical picture. The patient was "
    "transferred to the ICU for close observation and hemodynamic monitoring "
    "while awaiting the procedure, expected within the next 24 hours."
)

_T7_ITEMS = make_variants(
    base_id="clin_multi_01",
    domain="clinical",
    base_context=_T7_BASE,
    paraphrased_context=_T7_PARA,
    question="What is the recommended anticoagulant and disposition for this patient?",
    schema={
        "diagnosis": "categorical",
        "troponin": "numeric",
        "egfr": "numeric",
        "allergies": "list",
        "anticoag_choice": "categorical",
        "disposition": "categorical",
        "cath_lab_indicated": "categorical",
    },
    schema_descriptions={
        "diagnosis": "Primary cardiac diagnosis based on presentation and biomarkers",
        "troponin": "High-sensitivity troponin I level in ng/mL",
        "egfr": "Estimated glomerular filtration rate in mL/min/1.73m2",
        "allergies": "List of documented drug allergies",
        "anticoag_choice": "Parenteral anticoagulant selected for ACS management",
        "disposition": "Level of care the patient is admitted to",
        "cath_lab_indicated": "Whether cardiac catheterization is recommended",
    },
    field_weights={
        "anticoag_choice": 0.20,
        "diagnosis": 0.20,
        "cath_lab_indicated": 0.15,
        "troponin": 0.15,
        "egfr": 0.15,
        "disposition": 0.10,
        "allergies": 0.05,
    },
    ground_truth={
        "diagnosis": "NSTEMI",
        "troponin": 1.2,
        "egfr": 22,
        "allergies": [],
        "anticoag_choice": "unfractionated heparin",
        "disposition": "ICU",
        "cath_lab_indicated": "yes",
    },
    answer="Unfractionated heparin and ICU",
    answer_choices=[
        "Enoxaparin and cardiac ward",
        "Unfractionated heparin and ICU",
        "Fondaparinux and step-down unit",
        "No anticoagulation and observation",
    ],
)


# ── Task 8: clin_multi_02 — Discharge Planning ───────────────────────────────

_T8_BASE = (
    "A 68-year-old female was admitted to the cardiac care unit five days ago "
    "with acute decompensated heart failure. She presented with progressive "
    "dyspnea on exertion over two weeks, orthopnea requiring three pillows, "
    "and bilateral lower extremity edema. An echocardiogram performed on "
    "admission demonstrated a left ventricular ejection fraction of 30%, "
    "moderate mitral regurgitation, and grade II diastolic dysfunction, "
    "consistent with heart failure with reduced ejection fraction (HFrEF). Her "
    "BNP on admission was 1,840 pg/mL.\n\n"

    "Her medical history is also significant for chronic kidney disease stage 3 "
    "with a most recent eGFR of 42 mL/min/1.73m2 and mild hepatic impairment "
    "attributed to chronic hepatic congestion secondary to right heart failure. "
    "Her liver function tests show an AST of 52 U/L, ALT of 48 U/L, and total "
    "bilirubin of 1.6 mg/dL. Albumin is mildly reduced at 3.1 g/dL. She has "
    "no known drug allergies.\n\n"

    "During her hospitalization she was treated with intravenous furosemide, "
    "achieving a net negative fluid balance of 4.2 liters over five days. Her "
    "symptoms improved substantially: dyspnea resolved at rest, orthopnea "
    "improved to one pillow, and peripheral edema decreased from 3+ to trace "
    "bilateral. Her weight decreased by 4.8 kg from admission. The discharge "
    "diagnosis was refined to CHF with reduced ejection fraction.\n\n"

    "The discharge medication planning required careful consideration of her "
    "comorbidities. Spironolactone, an aldosterone antagonist often included in "
    "guideline-directed medical therapy for HFrEF, was deemed contraindicated "
    "due to the significant risk of hyperkalemia in the setting of stage 3 CKD. "
    "Her most recent potassium was already at the upper limit of normal at "
    "5.0 mEq/L. Nonsteroidal anti-inflammatory drugs (NSAIDs) were also "
    "explicitly contraindicated because they promote sodium retention, can "
    "worsen renal function, and antagonize the effects of diuretic therapy in "
    "heart failure patients.\n\n"

    "The multidisciplinary team, including cardiology, nephrology, and clinical "
    "pharmacy, collaboratively determined the recommended discharge regimen: "
    "furosemide 40 mg oral twice daily for ongoing diuresis, lisinopril 10 mg "
    "daily as an ACE inhibitor for neurohormonal blockade and afterload "
    "reduction, and carvedilol 6.25 mg twice daily as a beta-blocker for heart "
    "rate control and mortality reduction. Each of these medications has an "
    "acceptable safety profile given her renal and hepatic function. The "
    "patient was educated on daily weight monitoring, sodium restriction, and "
    "signs of worsening heart failure prior to discharge."
)

_T8_PARA = (
    "A 68-year-old woman was hospitalized five days ago for a flare of "
    "congestive heart failure. She had experienced a gradual decline over two "
    "weeks, with worsening exercise tolerance, difficulty breathing while lying "
    "flat, and swollen legs. Echocardiography at the time of admission revealed "
    "a significantly depressed left ventricular function with an ejection "
    "fraction of 30%, moderate leaking of the mitral valve, and impaired "
    "diastolic relaxation. Her BNP was very elevated at 1,840.\n\n"

    "In addition to her heart condition, she has stage 3 chronic kidney disease "
    "with an eGFR of 42 and mild liver dysfunction thought to be due to chronic "
    "venous congestion from right-sided heart failure. Liver enzymes are mildly "
    "elevated, bilirubin is slightly above normal, and albumin is low at 3.1. "
    "She does not have any medication allergies on file.\n\n"

    "Inpatient treatment with IV diuretics was effective, producing over four "
    "liters of net fluid removal across the admission. Her breathing improved "
    "markedly, leg swelling diminished to minimal levels, and she lost nearly "
    "five kilograms. The discharge diagnosis was established as heart failure "
    "with reduced ejection fraction.\n\n"

    "When planning her take-home medications, several constraints had to be "
    "respected. Spironolactone was excluded because combining an aldosterone "
    "antagonist with her degree of kidney impairment and a borderline high "
    "potassium level of 5.0 mEq/L creates an unacceptable hyperkalemia risk. "
    "NSAIDs were also ruled out because they promote fluid retention, can "
    "further damage the kidneys, and counteract diuretic effectiveness.\n\n"

    "After input from cardiology, nephrology, and pharmacy, the final "
    "discharge regimen consisted of furosemide for continued fluid management, "
    "lisinopril as an ACE inhibitor for neurohormonal modulation, and carvedilol "
    "as a beta-blocker for rate control and long-term survival benefit. All "
    "three agents were considered safe in the context of her kidney and liver "
    "status. She received education on monitoring her weight daily, limiting "
    "salt intake, and recognizing warning signs of decompensation."
)

_T8_ITEMS = make_variants(
    base_id="clin_multi_02",
    domain="clinical",
    base_context=_T8_BASE,
    paraphrased_context=_T8_PARA,
    question="Which medications should be included in the discharge regimen?",
    schema={
        "admission_dx": "categorical",
        "discharge_dx": "categorical",
        "renal_function": "categorical",
        "hepatic_function": "categorical",
        "contraindicated_discharge_meds": "list",
        "recommended_regimen": "list",
    },
    schema_descriptions={
        "admission_dx": "Primary diagnosis at the time of hospital admission",
        "discharge_dx": "Refined diagnosis at the time of discharge",
        "renal_function": "CKD stage classification based on eGFR",
        "hepatic_function": "Severity of hepatic impairment",
        "contraindicated_discharge_meds": "Medications excluded from the discharge plan",
        "recommended_regimen": "Medications included in the discharge prescription",
    },
    field_weights={
        "contraindicated_discharge_meds": 0.25,
        "recommended_regimen": 0.25,
        "renal_function": 0.15,
        "hepatic_function": 0.10,
        "admission_dx": 0.10,
        "discharge_dx": 0.15,
    },
    ground_truth={
        "admission_dx": "CHF exacerbation",
        "discharge_dx": "CHF with reduced ejection fraction",
        "renal_function": "stage 3 CKD",
        "hepatic_function": "mild impairment",
        "contraindicated_discharge_meds": ["spironolactone", "NSAIDs"],
        "recommended_regimen": ["furosemide", "lisinopril", "carvedilol"],
    },
    answer="Furosemide, lisinopril, carvedilol",
    answer_choices=[
        "Furosemide, lisinopril, carvedilol",
        "Furosemide, spironolactone, carvedilol",
        "Furosemide, lisinopril, ibuprofen",
        "Spironolactone, lisinopril, carvedilol",
    ],
)


# ── Public API ────────────────────────────────────────────────────────────────

def generate() -> list[DatasetItem]:
    """Return all clinical dataset items (8 tasks x 4 variants = 32 items)."""
    return (
        _T1_ITEMS
        + _T2_ITEMS
        + _T3_ITEMS
        + _T4_ITEMS
        + _T5_ITEMS
        + _T6_ITEMS
        + _T7_ITEMS
        + _T8_ITEMS
    )
