import unicodedata

import pandas as pd

from data_curation.data_curation_utils.text_processing.text_processing_utils.date_remover import \
    remove_full_dates_from_exam_types_v1, remove_dates_and_normalize, remove_dates_and_stats, remove_dates_and_stats_2, \
    remove_dates_and_stats_3, remove_dates_and_stats_4, remove_dates_and_stats_5, remove_years_and_stats, \
    remove_months_and_numbers_and_stats, remove_long_codes
from data_curation.data_curation_utils.text_processing.text_processing_utils.reeval_parsing import normalize_re_eval
from data_curation.data_curation_utils.text_processing.text_processing_utils.word_parsing import normalize_acquisition, \
    normalize_perio, normalize_charting, normalize_donnees, normalize_data_collection, normalize_full_mouth, \
    normalize_enrollment, normalize_pockets, normalize_recessions, normalize_eval, normalize_premolars, \
    normalize_validation, normalize_dcp, normalize_plaque, normalize_year_annual, normalize_gingival, \
    remove_doctor_names, remove_ms_names, remove_major_names, remove_captain_names, remove_cpl_sgt_names, remove_names, \
    remove_numeric_codes, normalize_mandibular, normalize_maxillary, normalize_french_text_and_symbols, \
    normalize_acquisition_to_data_collection, normalize_fmp, normalize_month, normalize_week, normalize_variables, \
    normalize_hygienist, normalize_forensic, normalize_consultation, normalize_new_patient, normalize_implant, \
    remove_isolated_numbers, normalize_cpe, normalize_follow_up, normalize_baseline, normalize_leading_punctuation, \
    normalize_french_au_to_to, normalize_french_traitement, normalize_french_externe, normalize_treatment, \
    normalize_civil_to_civilian, normalize_referral, normalize_external, normalize_rct, normalize_periodontal_screening, \
    normalize_endo_to_endodontic, normalize_limited, normalize_quadrant, normalize_extraction, normalize_surgery, \
    normalize_pit, separate_brackets_from_words, normalize_post_dash_removal, normalize_examination, \
    translate_to_english, normalize_comprehensive, normalize_local, normalize_complete, normalize_plus_spacing, \
    normalize_dash_spacing, normalize_correction, normalize_period_spacing, normalize_sextant, normalize_ortho, \
    normalize_odontogram, normalize_medical, normalize_assessment, normalize_legal, normalize_probing, \
    normalize_initial, final_modifications, normalize_outsourced_prior_phase_side


class TextProcessor:
    """
    Class to help process text of a particular column.
    """
    def __init__(self, df, column):
        self.combined_df = df
        self.column = column
        self.track_changes = None
        self.word_changes = {}

    ## ----- Process Words In Column ----- ##

    def process_text(self):
        """
        Function to process the self.column column of self.combined_df.
        """
        # Part 1: Copy column, standardize it
        column_of_interest = self.combined_df[self.column].copy()
        column_of_interest = (
            column_of_interest
            .fillna("")
            .replace("nan", "")
            .astype(str)
            .str.lower()
            .str.replace(r"√©", "e", regex=True)
            .map(self.deaccent)
        )

        # Part 2: Create a temporary DataFrame with just this column for the date removal functions
        temp_df = pd.DataFrame({self.column: column_of_interest})

        # Part 3: Process
        self.word_changes['dates_removed'] = 0

        # Part 3a: Removing Dates
        df_a, word_diff = remove_full_dates_from_exam_types_v1(temp_df, self.column)
        self.word_changes['dates_removed'] += word_diff

        df_b, word_diff = remove_dates_and_normalize(df_a, self.column)
        self.word_changes['dates_removed'] += word_diff

        df_c, word_diff = remove_dates_and_stats(df_b, self.column)
        self.word_changes['dates_removed'] += word_diff

        df_a, word_diff = remove_dates_and_stats_2(df_c, self.column)
        self.word_changes['dates_removed'] += word_diff

        df_b, word_diff = remove_dates_and_stats_3(df_a, self.column)
        self.word_changes['dates_removed'] += word_diff

        df_c, word_diff = remove_dates_and_stats_4(df_b, self.column)
        self.word_changes['dates_removed'] += word_diff

        df_a, word_diff = remove_dates_and_stats_5(df_c, self.column)
        self.word_changes['dates_removed'] += word_diff

        df_b, word_diff = remove_years_and_stats(df_a, self.column)
        self.word_changes['dates_removed'] += word_diff

        df_c, word_diff = remove_months_and_numbers_and_stats(df_b, self.column)
        self.word_changes['dates_removed'] += word_diff

        df_a, word_diff = remove_long_codes(df_c, self.column)
        self.word_changes['dates_removed'] += word_diff

        # Part 3b: Processing Words

        # Word "Acquisition"
        df_b, acq_changes = normalize_acquisition(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(acq_changes, "normalize_acquisition"))

        # Word "Perio"
        df_c, perio_changes = normalize_perio(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(perio_changes, "normalize_perio"))

        # Word "Charting"
        df_a, charting_changes = normalize_charting(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(charting_changes, "normalize_charting"))

        # Word "Donnees"
        df_b, donnees_changes = normalize_donnees(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(donnees_changes, "normalize_donnees"))

        # Word "Data Collection"
        df_c, data_collection_changes = normalize_data_collection(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(data_collection_changes, "normalize_data_collection"))

        # Word "bc" or "Full Mouth"
        df_a, full_mouth_changes = normalize_full_mouth(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(full_mouth_changes, "normalize_full_mouth"))

        # Word "Re-Eval"
        df_b, re_eval_changes = normalize_re_eval(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(re_eval_changes, "normalize_re_eval"))

        # Word "Enrollment"
        df_c, enrollment_changes = normalize_enrollment(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(enrollment_changes, "normalize_enrollment"))

        # Word "Pockets"
        df_a, pockets_changes = normalize_pockets(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(pockets_changes, "normalize_pockets"))

        # Word "Recessions"
        df_b, recessions_changes = normalize_recessions(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(recessions_changes, "normalize_recessions"))

        # Word "Eval"
        df_c, eval_changes = normalize_eval(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(eval_changes, "normalize_eval"))

        # Word "Pre-Molars"
        df_a, premolars_changes = normalize_premolars(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(premolars_changes, "normalize_premolars"))

        # Word "Validation"
        df_b, validation_changes = normalize_validation(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(validation_changes, "normalize_validation"))

        # Word "dcp"
        df_c, dcp_changes = normalize_dcp(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(dcp_changes, "normalize_dcp"))

        # Word "Plaque"
        df_a, plaque_changes = normalize_plaque(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(plaque_changes, "normalize_plaque"))

        # Word "Annual" and "1 yr"
        df_b, year_changes = normalize_year_annual(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(year_changes, "normalize_year_annual"))

        # Word "mth"
        df_c, month_changes = normalize_month(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(month_changes, "normalize_month"))

        # Word "wk"
        df_a, week_changes = normalize_week(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(week_changes, "normalize_week"))

        # Remove doctor and doctor names
        df_b, doctors_changes = remove_doctor_names(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(doctors_changes, "remove_doctor_names"))

        # Remove ms and ms names
        df_c, ms_changes = remove_ms_names(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(ms_changes, "remove_ms_names"))

        # Remove maj and major names
        df_a, major_changes = remove_major_names(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(major_changes, "remove_major_names"))

        # Remove capt and captain names
        df_b, captain_changes = remove_captain_names(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(captain_changes, "remove_captain_names"))

        # Remove sgt and cpl
        df_c, sgt_cpl_changes = remove_cpl_sgt_names(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(sgt_cpl_changes, "remove_cpl_sgt_names"))

        # Remove names
        df_a, names_changes = remove_names(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(names_changes, "remove_names"))

        # Remove numeric codes
        df_b, numeric_codes_changes = remove_numeric_codes(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(numeric_codes_changes, "remove_numeric_codes"))

        # Normalize Mandibular
        df_c, mandibular_changes = normalize_mandibular(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(mandibular_changes, "normalize_mandibular"))

        # Normalize Maxillary
        df_a, maxillary_changes = normalize_maxillary(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(maxillary_changes, "normalize_maxillary"))

        # Normalize French text and symbols
        df_b, french_changes = normalize_french_text_and_symbols(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(french_changes, "normalize_french_text_and_symbols"))

        # Normalize acquisition to data collection
        df_c, acquisition_dc_changes = normalize_acquisition_to_data_collection(df_b, self.column)
        self.word_changes.update(
            self.save_changes_to_dict(acquisition_dc_changes, "normalize_acquisition_to_data_collection"))

        # Normalize FMP
        df_a, fmp_changes = normalize_fmp(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(fmp_changes, "normalize_fmp"))

        # Normalize variables
        df_b, variables_changes = normalize_variables(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(variables_changes, "normalize_variables"))

        # Normalize hygienist
        df_c, hygienist_changes = normalize_hygienist(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(hygienist_changes, "normalize_hygienist"))

        # Normalize forensic
        df_a, forensic_changes = normalize_forensic(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(forensic_changes, "normalize_forensic"))

        # Normalize consultation
        df_b, consultation_changes = normalize_consultation(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(consultation_changes, "normalize_consultation"))

        # Normalize new patient
        df_c, new_patient_changes = normalize_new_patient(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(new_patient_changes, "normalize_new_patient"))

        # Normalize implant
        df_a, implant_changes = normalize_implant(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(implant_changes, "normalize_implant"))

        # Remove Random Numbers
        df_b, number_changes = remove_isolated_numbers(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(number_changes, "remove_isolated_numbers"))

        # Normalize CPE
        df_c, cpe_changes = normalize_cpe(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(cpe_changes, "normalize_cpe"))

        # Normalize follow up
        df_a, follow_up_changes = normalize_follow_up(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(follow_up_changes, "normalize_follow_up"))

        # Normalize baseline
        df_b, baseline_changes = normalize_baseline(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(baseline_changes, "normalize_baseline"))

        # Normalize leading punctuation
        df_c, leading_punct_changes = normalize_leading_punctuation(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(leading_punct_changes, "normalize_leading_punctuation"))

        # Normalize French au to to
        df_a, french_au_changes = normalize_french_au_to_to(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(french_au_changes, "normalize_french_au_to_to"))

        # Normalize French traitement
        df_b, french_traitement_changes = normalize_french_traitement(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(french_traitement_changes, "normalize_french_traitement"))

        # Normalize French externe
        df_c, french_externe_changes = normalize_french_externe(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(french_externe_changes, "normalize_french_externe"))

        # Normalize treatment spelling
        df_a, treatment_spelling_changes = normalize_treatment(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(treatment_spelling_changes, "normalize_treatment_spelling"))

        # Normalize civil to civilian
        df_b, civil_civilian_changes = normalize_civil_to_civilian(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(civil_civilian_changes, "normalize_civil_to_civilian"))

        # Normalize referral spelling
        df_c, referral_spelling_changes = normalize_referral(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(referral_spelling_changes, "normalize_referral_spelling"))

        # Normalize external spelling
        df_a, external_variations_changes = normalize_external(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(external_variations_changes, "normalize_external_variations"))

        # Normalize RCT
        df_b, rct_changes = normalize_rct(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(rct_changes, "normalize_rct"))

        # Normalize periodontal screening
        df_c, perio_screening_changes = normalize_periodontal_screening(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(perio_screening_changes, "normalize_periodontal_screening"))

        # Normalize endo to endodontic
        df_a, endo_changes = normalize_endo_to_endodontic(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(endo_changes, "normalize_endodontic"))

        # Normalize limited
        df_b, ltd_changes = normalize_limited(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(ltd_changes, "normalize_limited"))

        # Normalize quadrant
        df_c, quad_changes = normalize_quadrant(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(quad_changes, "normalize_quadrant"))

        # Normalize extraction
        df_a, exo_changes = normalize_extraction(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(exo_changes, "normalize_extraction"))

        # Normalize surgery
        df_b, surgery_changes = normalize_surgery(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(surgery_changes, "normalize_surgery"))

        # Normalize pit variations
        df_c, pit_changes = normalize_pit(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(pit_changes, "normalize_pit"))

        # Separate brackets from words
        df_a, brackets_changes = separate_brackets_from_words(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(brackets_changes, "separate_brackets_from_words"))

        # Remove dashes from post- words
        df_b, post_dash_changes = normalize_post_dash_removal(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(post_dash_changes, "normalize_post_dash_removal"))

        # Normalize exam to examination
        df_c, examination_changes = normalize_examination(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(examination_changes, "normalize_examination"))

        # Translate French to English
        df_a, translated_changes = translate_to_english(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(translated_changes, "translate_to_english"))

        # Normalize comprehensive spelling
        df_b, comprehensive_changes = normalize_comprehensive(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(comprehensive_changes, "normalize_comprehensive"))

        # Normalize local
        df_c, local_changes = normalize_local(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(local_changes, "normalize_local"))

        # Normalize complete
        df_a, complete_changes = normalize_complete(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(complete_changes, "normalize_complete"))

        # Normalize plus spacing
        df_b, plus_spacing_changes = normalize_plus_spacing(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(plus_spacing_changes, "normalize_plus_spacing"))

        # Normalize dash spacing
        df_c, dash_spacing_changes = normalize_dash_spacing(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(dash_spacing_changes, "normalize_dash_spacing"))

        # Normalize medical variations
        df_a, medical_variations_changes = normalize_medical(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(medical_variations_changes, "normalize_medical"))

        # Normalize corrected to correction
        df_b, corrected_changes = normalize_correction(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(corrected_changes, "normalize_correction"))

        # Normalize period spacing
        df_c, period_spacing_changes = normalize_period_spacing(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(period_spacing_changes, "normalize_period_spacing"))

        # Normalize sextant
        df_a, sextant_changes = normalize_sextant(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(sextant_changes, "normalize_sextant"))

        # Normalize orthi to ortho
        df_b, orthi_ortho_changes = normalize_ortho(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(orthi_ortho_changes, "normalize_ortho"))

        # Normalize odontogram
        df_c, odontogram_changes = normalize_odontogram(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(odontogram_changes, "normalize_odontogram"))

        # Normalize assessment
        df_a, assessment_changes = normalize_assessment(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(assessment_changes, "normalize_assessment"))

        # Normalize legale to legal
        df_b, legale_legal_changes = normalize_legal(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(legale_legal_changes, "normalize_legal"))

        # Normalize probe to probing
        df_c, probe_probing_changes = normalize_probing(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(probe_probing_changes, "normalize_probing"))

        # Normalize initial
        df_a, initial_changes = normalize_initial(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(initial_changes, "normalize_initial"))

        # Normalize gingival
        df_b, gingival_changes = normalize_gingival(df_a, self.column)
        self.word_changes.update(self.save_changes_to_dict(gingival_changes, "normalize_gingival"))

        # Miscellaneous
        df_c, misc_changes = normalize_outsourced_prior_phase_side(df_b, self.column)
        self.word_changes.update(self.save_changes_to_dict(misc_changes, "normalize_miscellaneous"))

        # Apply final modifications
        df_final, final_changes = final_modifications(df_c, self.column)
        self.word_changes.update(self.save_changes_to_dict(final_changes, "final_modifications"))

        # Create result DataFrame
        result_df = self.combined_df.copy()
        result_df[self.column] = df_final[self.column]

        self.combined_df = result_df
        return result_df

    ## ----- Helper Functions ----- ##

    @staticmethod
    def deaccent(text: str):
        """
        De-accent all words.
        """
        nkfd = unicodedata.normalize("NFKD", text)
        return "".join(c for c in nkfd if unicodedata.category(c) != "Mn")

    @staticmethod
    def save_changes_to_dict(changes_count, function_name, target_word=None):
        """
        Save normalization results to a dictionary.

        Args:
            changes_count: Number of changes made
            function_name: Name of the function that made changes
            target_word: Optional target word name

        Returns:
            Dictionary with change statistics
        """
        if target_word is None:
            # Extract word from function name like "normalize_acquisition" -> "acquisition"
            if "normalize_" in function_name.lower():
                target_word = function_name.lower().replace("normalize_", "").replace("_", " ")
            else:
                target_word = function_name.lower()

        return {target_word: changes_count}
