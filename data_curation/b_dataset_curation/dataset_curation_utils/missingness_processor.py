import pandas as pd

from data_curation.b_dataset_curation.dataset_curation_utils.base_analysis import BaseAnalysis
from data_curation.b_dataset_curation.dataset_curation_utils.pockets_dataset_curator import PocketsDatasetCurator
from utils.constants import WISDOM_TEETH
from utils.file_functions import load_csv_dataset, save_csv_dataset
from utils.paths import combined_folder_path


class MissingnessProcessor(BaseAnalysis):
    """
    Class for determining if a tooth is missing or if it's an implant
    """
    def __init__(self, curated_dataset):
        super().__init__(curated_dataset)

    def process_missingness(self):
        """
        Main function to ensure the missingness label of each tooth is accurate.
        """
        # Part 1: Prepare dataset for analysis (i.e. add sum columns, etc.)
        self.prepare_dataset()

        # Part 2: Process each research_id
        self.process_research_ids()

        # Part 3: Remove sum columns
        self.remove_sum_columns()

        return self.curated_dataset

    ### ----- Part 1 ----- ###

    def prepare_dataset(self):
        """
        Add exam level sum columns and tooth level sum columns to the dataset.
        """
        # Part 1: Add sum columns for the entire dataset
        self.add_sum_columns()

        # Part 2: Add sum columns for each tooth
        for tooth in self.tooth_order:
            self.add_sum_columns(tooth)

        return self.curated_dataset

    ### ----- Part 2 ----- ###

    def process_research_ids(self):
        """
        Process subset by extracting mismatched tooth data.
        """
        # Part 1: Get dictionary of research_ids and mismatched teeth
        mismatched_research_ids = self.get_mismatched_teeth()

        # Part 2: For each of research_id, revise each problematic tooth
        for research_id in sorted(mismatched_research_ids.keys()):

            # Part 2a: Get the problematic teeth
            research_id_group = self.curated_dataset[self.curated_dataset['research_id'] == research_id]
            mismatched_teeth = mismatched_research_ids[research_id]

            print(f" - Processing {research_id} with problematic teeth on {mismatched_teeth}")

            # Part 2b: Fix the research_id and their problematic teeth
            tooth_analyzer = ToothAnalyzer(self.curated_dataset, research_id, research_id_group, mismatched_teeth)
            revised_research_id = tooth_analyzer.revise_research_id()

            # Part 2c: Update the main dataset with revised data
            self.curated_dataset.loc[revised_research_id.index, revised_research_id.columns] = revised_research_id

    def get_mismatched_teeth(self):
        """
        Returns a dictionary mapping research_id to list of mismatched teeth. Here, a mismatched teeth is a tooth that is identified as "missing" yet has variables recorded on that exam or following exams.
        """

        df = self.curated_dataset.copy()

        # Part 1: Mismatched dict where the keys are the research_ids and the values are the mismatched_teeth
        mismatched_dict = {}

        # Part 2: Main processing block
        for tooth in self.tooth_order:

            # Part 2a: Column names
            sum_missing_col = f'sum_missing_t{tooth}'
            sum_variables_col = f'sum_variables_t{tooth}'
            sum_restore_col = f'sum_restore_t{tooth}'
            sum_condition_col = f'sum_condition_greater_than_one_t{tooth}'

            # Part 2b: Idea is if the tooth is missing, but it has variables, restored columns, or position (condition) columns.
            condition = ((df[sum_missing_col] == 1) & ((df[sum_variables_col] > 0) | (df[sum_restore_col] > 0) | (df[sum_condition_col] > 0)))

            # Part 2c: Get research_ids where condition is True
            mismatched_research_ids = df[condition]['research_id'].unique()

            # Part 2d: Add this tooth to each research_id's list
            for research_id in mismatched_research_ids:
                if research_id not in mismatched_dict:
                    mismatched_dict[research_id] = []
                mismatched_dict[research_id].append(tooth)

        print(f" --> Found {len(mismatched_dict)} research_ids with mismatched teeth")

        return mismatched_dict


class ToothAnalyzer(BaseAnalysis):
    """
    Analyzes and corrects tooth status data for a single research_id.
    """

    def __init__(self, curated_dataset, research_id, research_id_group, problematic_teeth):
        super().__init__(curated_dataset)

        # ----- ResearchID and TeethIDs ----- #
        self.research_id = research_id
        self.research_id_group = research_id_group
        self.problematic_teeth = problematic_teeth

        # ---- Type of Issues ----- #
        self.restore_cols = ['bridge', 'implant', 'crown']
        self.issues = {}

    ### ----- Revise each research_id ----- ###

    def revise_research_id(self):
        """
        Route to appropriate handler based on tooth characteristics
        """

        for tooth_id in self.problematic_teeth:
            tooth_subset = self.col_subset_of_tooth_subset(tooth_id)
            revised_tooth = self.revise_tooth(tooth_id, tooth_subset)
            tooth_cols = revised_tooth.columns
            self.research_id_group.loc[revised_tooth.index, tooth_cols] = revised_tooth

        return self.research_id_group

    ### ----- Revise each tooth_id ----- ###

    def revise_tooth(self, tooth_id, tooth_subset):
        """
        Main function to handle all cases for the tooth.
        """
        # ----- Case 1: The tooth is a wisdom tooth ----- #
        if self.is_wisdom_tooth(tooth_id):
            pass

        # ----- Case 2: The tooth has restorative work done ----- #
        elif self.has_restoration_indicators(tooth_id):
            tooth_subset = self.handle_restoration_cases(tooth_id, tooth_subset)

        # ----- Case 3: The entire column of 'missing_status' == 'missing' ----- #
        else:
            tooth_subset = self.handle_other_missing_status(tooth_id, tooth_subset)

        return tooth_subset

    @staticmethod
    def is_wisdom_tooth(tooth_id):
        """
        Check if the tooth is a wisdom tooth.
        """
        return tooth_id in WISDOM_TEETH

    def has_restoration_indicators(self, tooth_id):
        """
        Check if tooth has any restoration indicators
        """
        has_restore_sum = (self.research_id_group[f"sum_restore_t{tooth_id}"] > 0).any()
        has_restore_notes = self.research_id_group[f"t{tooth_id}_all_notes"].str.contains('|'.join(self.restore_cols), case=False, na=False).any()
        return has_restore_sum or has_restore_notes

    @staticmethod
    def has_notes(tooth_id, tooth_subset):
        """
        Check for implant or provisional indicators in notes, but only if no restoration work
        """
        if tooth_subset is None or tooth_subset.empty:
            return False

        # Check if the column exists
        notes_col = f"t{tooth_id}_all_notes"
        if notes_col not in tooth_subset.columns:
            return False

        # Convert to string and check for notes (this handles NaN and numeric values)
        notes_match = tooth_subset[notes_col].astype(str).str.contains('implant|provisional|crown|residual|extract', case=False, na=False).any()
        no_restore_work = (tooth_subset[f"sum_restore_t{tooth_id}"] == 0).all()
        return notes_match and no_restore_work

    ### ----- Case 2: Restorative Columns ----- ###

    def handle_restoration_cases(self, tooth_id, tooth_subset):
        """
        Route to specific restoration type handler
        """

        ## ----- Case 2a: implant_with_crown ----- ##
        if (tooth_subset[f"t{tooth_id}_tooth_status"] == 'implant_with_crown').any():
            return self.handle_implant_with_crown(tooth_id, tooth_subset)

        ## ----- Case 2b: implant ----- ##
        elif ((tooth_subset[f"t{tooth_id}_tooth_status"] == 'implant').any() or tooth_subset[f"t{tooth_id}_all_notes"].str.contains('implant', case=False, na=False).any()):
            return self.handle_implant(tooth_id, tooth_subset)

        ## ----- Case 2c: bridge_pontic ----- ##
        elif (self.research_id_group[f"t{tooth_id}_tooth_status"] == 'bridge_pontic').any():
            return self.handle_bridge_pontic(tooth_id, tooth_subset)

        # ## ----- Case 2d: bridge ----- ##
        # elif (self.research_id_group[f"t{tooth_id}_restore_status"] == 'bridged').any():
        #     return self.handle_bridged()
        #
        ## ----- Case 2e: complete_crown ----- ##
        elif (self.research_id_group[f"t{tooth_id}_restore_status"] == 'complete_crown').any():
            return self.handle_complete_crown(tooth_id, tooth_subset)

        return tooth_subset

    ### ----- Case 2a: implant_with_crown ----- ###

    def handle_implant_with_crown(self, tooth_id, tooth_subset):
        """
        Handle teeth with implant_with_crown status. Find the first row with "implant_with_crown" and ensure the following rows have "implant_with_crown" as well as "crown_complete".
        """
        # Handle error rows
        tooth_subset = self.handle_post_missing_variables(tooth_id, tooth_subset)

        # Find the row with "implant_with_crown"
        row_implant_w_crown = self.find_first_row(tooth_subset, f"t{tooth_id}_tooth_status", "implant_with_crown")

        # Find rows where both sum_variables_t{tooth_id} > 0 AND missing_status == 'missing'
        both_conditions_mask = ((tooth_subset[f"sum_variables_t{tooth_id}"] > 0) & (tooth_subset[f"t{tooth_id}_missing_status"] == 'missing'))

        ## ----- Case 2a.1: There are rows such that sum_variables_t{tooth_id} > 0 AND missing_status == 'missing' ----- ##
        if both_conditions_mask.any():
            row_both_conditions = tooth_subset[both_conditions_mask].iloc[0]
            tooth_subset = self.set_tooth_status(
                tooth_subset,
                tooth_id,
                row_both_conditions.name,
                direction='from',
                missing_status='missing',
                tooth_status='implant_with_crown',
                restore_status='complete_crown'
            )

        ## ----- Case 2a.2: There are rows such that sum_variables_t{tooth_id} > 0 AND missing_status == 'missing' ----- ##
        elif row_implant_w_crown is not None:
            tooth_subset = self.set_tooth_status(
                tooth_subset,
                tooth_id,
                row_implant_w_crown.name,
                direction='from',
                missing_status='missing',
                tooth_status='implant_with_crown',
                restore_status='complete_crown'
            )

        ## ----- Case 2a.1c: Other Unseen rows ----- ##
        else:
            print('huh')

        return tooth_subset

    ### ----- Case 2b: implant ----- ###

    def handle_implant(self, tooth_id, tooth_subset):
        """
        Handle teeth with implant (without crown) indicators
        """
        # Handle error rows
        tooth_subset = self.handle_post_missing_variables(tooth_id, tooth_subset)

        # Check where implant indicators come from
        implant_in_tooth_status = tooth_subset[f"t{tooth_id}_tooth_status"].str.contains('implant|provisional', case=False, na=False).any()
        implant_in_notes = tooth_subset[f"t{tooth_id}_all_notes"].astype(str).str.contains('implant|provisional', case=False, na=False).any()

        # Implant mask (to find where the implants could possible be)
        implant_mask = (
                tooth_subset[f"t{tooth_id}_tooth_status"].str.contains('implant|provisional', case=False, na=False) |
                tooth_subset[f"t{tooth_id}_all_notes"].astype(str).str.contains('implant|provisional', case=False, na=False)
        )

        # Find the first row with implant indicators
        row_implant = tooth_subset[implant_mask].iloc[0] if implant_mask.any() else None

        ## ----- Case 2b.1: Implant came from all_notes only ----- ##
        if implant_in_notes:

            ## ----- Specific research_id in notes for Case 2b.1b.1 ----- ##
            excluded_research_ids = ['2753', '4158', '6160', '6866', '8430']
            is_excluded_id = str(self.research_id) in excluded_research_ids

            ## ----- Specific keywords in notes for Case 2b.1b.2 ----- ##
            exclusion_keywords = ['extract', 'extrait', 'edentulous area not adequate for an implant','future implant']
            has_exclusion = tooth_subset[f"t{tooth_id}_all_notes"].astype(str).str.contains('|'.join(exclusion_keywords), case=False, na=False).any()

            ## ----- Case 2b.1a: Special case research IDs ----- ##
            if is_excluded_id:

                ## ----- Case 2b.1a.1: Research ID 2753 ----- ##
                if str(self.research_id) == '2753':
                    # Get the last row
                    last_row_idx = tooth_subset.index[-1]

                    # Set last row to 'extracted'
                    tooth_subset.loc[last_row_idx, f"t{tooth_id}_tooth_status"] = 'extracted'

                    # Set all previous rows to 'implant_with_crown' and 'complete_crown'
                    mask_before_last = tooth_subset.index < last_row_idx
                    tooth_subset.loc[mask_before_last, f"t{tooth_id}_tooth_status"] = 'implant_with_crown'
                    tooth_subset.loc[mask_before_last, f"t{tooth_id}_restore_status"] = 'complete_crown'

                ## ----- Case 2b.1a.2: Other excluded research IDs ----- ##
                elif str(self.research_id) == '6160' or str(self.research_id) == '8430':
                    # Find first row with sum_variables > 0
                    row_first_variables = self.find_first_row(tooth_subset, f"sum_variables_t{tooth_id}", ">0")

                    if row_first_variables is not None:
                        # From first row with variables onwards: set implant_with_crown and complete_crown
                        mask_from_first = tooth_subset.index >= row_first_variables.name
                        tooth_subset.loc[mask_from_first, f"t{tooth_id}_tooth_status"] = 'implant_with_crown'
                        tooth_subset.loc[mask_from_first, f"t{tooth_id}_restore_status"] = 'complete_crown'

                else:
                    # Handle other excluded IDs (4158, 6160, 6866)
                    pass

            ## ----- Case 2b.1b: Exclusion keywords found (extract/edentulous/future implant mentions) ----- ##
            elif has_exclusion:
                print(f"Tooth {tooth_id}: Exclusion keyword found in notes")

                # Check specifically for extraction keywords
                extraction_keywords = ['extract', 'extrait']
                has_extraction = tooth_subset[f"t{tooth_id}_all_notes"].astype(str).str.contains('|'.join(extraction_keywords), case=False, na=False).any()

                ## ----- Case 2b.1b.1: "Extract" in the all_notes columns ----- ##
                if has_extraction:
                    # Find first row with extraction mention
                    extraction_mask = tooth_subset[f"t{tooth_id}_all_notes"].astype(str).str.contains('|'.join(extraction_keywords), case=False, na=False)
                    row_extraction = tooth_subset[extraction_mask].iloc[0]

                    # At row of extraction: set tooth_status to 'extracted'
                    tooth_subset.loc[row_extraction.name, f"t{tooth_id}_tooth_status"] = 'extracted'

                    # After row of extraction: set tooth_status and restore_status to NA
                    mask_after_extraction = tooth_subset.index > row_extraction.name
                    tooth_subset.loc[mask_after_extraction, f"t{tooth_id}_tooth_status"] = pd.NA
                    tooth_subset.loc[mask_after_extraction, f"t{tooth_id}_restore_status"] = pd.NA

                    # Check if there are rows after extraction with sum_variables > 0
                    rows_after_extraction = tooth_subset[mask_after_extraction]
                    has_variables_after = (rows_after_extraction[f"sum_variables_t{tooth_id}"] > 0).any()

                    if has_variables_after:
                        # Find first row after extraction with sum_variables > 0
                        row_implant_placed = self.find_first_row(rows_after_extraction, f"sum_variables_t{tooth_id}", ">0")

                        if row_implant_placed is not None:
                            mask_from_implant = tooth_subset.index >= row_implant_placed.name
                            tooth_subset.loc[mask_from_implant, f"t{tooth_id}_tooth_status"] = 'implant_with_crown'
                            tooth_subset.loc[mask_from_implant, f"t{tooth_id}_restore_status"] = 'complete_crown'

            ## ----- Case 2b.1c: Valid implant mention in notes ----- ##
            else:
                tooth_subset = self.set_tooth_status(
                    tooth_subset,
                    tooth_id,
                    row_implant.name,
                    direction='from',
                    missing_status='missing',
                    tooth_status='implant_with_crown',
                    restore_status='complete_crown'
                )

        ## ----- Case 2b.2: Implant came from tooth_status ----- ##
        elif implant_in_tooth_status:
            tooth_subset = self.set_tooth_status(
                tooth_subset,
                tooth_id,
                row_implant.name,
                direction='from',
                missing_status='missing',
                tooth_status='implant_with_crown',
                restore_status='complete_crown'
            )

        ## ----- Case 2b.3: Other Unseen rows ----- ##
        else:
            print(f'No implant source found for tooth {tooth_id}')

        return tooth_subset

    ### ----- Case 2c: bridge_pontic ----- ###

    def handle_bridge_pontic(self, tooth_id, tooth_subset):
        """
        Handle cases where bridge_pontic appears in tooth_status
        """
        # Handle error rows
        tooth_subset = self.handle_post_missing_variables(tooth_id, tooth_subset)

        # Find first row with bridge_pontic
        row_pontic = self.find_first_row(tooth_subset, f"t{tooth_id}_tooth_status", "bridge_pontic")

        if row_pontic is not None:
            # From this row onwards: set tooth_status to bridge_pontic
            tooth_subset = self.set_tooth_status(
                tooth_subset,
                tooth_id,
                row_pontic.name,
                direction='from',
                tooth_status='bridge_pontic'
            )

        return tooth_subset

    ### ----- Case 2e: complete_crown ----- ###

    def handle_complete_crown(self, tooth_id, tooth_subset):
        """
        Handle cases where complete_crown appears in restore_status
        """
        # Handle error rows
        tooth_subset = self.handle_post_missing_variables(tooth_id, tooth_subset)

        # Find first row with complete_crown
        row_crown = self.find_first_row(tooth_subset, f"t{tooth_id}_restore_status", "complete_crown")

        if row_crown is not None:
            # From this row onwards: set implant_with_crown and complete_crown
            tooth_subset = self.set_tooth_status(
                tooth_subset,
                tooth_id,
                row_crown.name,
                direction='from',
                tooth_status='implant_with_crown',
                restore_status='complete_crown'
            )

        return tooth_subset

    ### ----- Case 3: All Missing (No Restorative Notes) ----- ###
    def handle_other_missing_status(self, tooth_id, tooth_subset):
        """
        Handle cases where all rows have missing_status == 'missing'
        """
        # Handle error rows
        tooth_subset = self.handle_post_missing_variables(tooth_id, tooth_subset)

        # Get the first row where missing_status == "missing"
        row_i = self.find_first_row(tooth_subset, f"t{tooth_id}_missing_status", "missing")

        # Check sum_variables at row i
        sum_variables_at_i = row_i[f"sum_variables_t{tooth_id}"]

        # Check if all rows after row i have sum_variables == 0
        mask_after_i = tooth_subset.index > row_i.name
        rows_after_i = tooth_subset[mask_after_i]
        all_zero_after_i = (rows_after_i[f"sum_variables_t{tooth_id}"] == 0).all() if len(rows_after_i) > 0 else True

        ## ----- Case 3a: ----- ##
        if sum_variables_at_i > 0 and all_zero_after_i:
            # Check if there is only 1 row in the whole research_id
            if len(tooth_subset) == 1:
                tooth_subset.loc[row_i.name, f"t{tooth_id}_tooth_status"] = 'implant_with_crown'
                tooth_subset.loc[row_i.name, f"t{tooth_id}_restore_status"] = 'complete_crown'
            else:
                tooth_subset.loc[row_i.name, f"t{tooth_id}_tooth_status"] = 'extracted'

        ## ----- Case 3b: At row i, sum_variables == 0 and all rows after are 0 ----- ##
        elif sum_variables_at_i == 0 and all_zero_after_i:
            # Do nothing
            pass

        ## ----- Case 3c: At row i, sum_variables == 0 but there's a row after with sum_variables > 0 ----- ##
        elif sum_variables_at_i == 0 and not all_zero_after_i:
            # Find first row after i with sum_variables > 0
            row_j = self.find_first_row(rows_after_i, f"sum_variables_t{tooth_id}", ">0")

            if row_j is not None:
                # From row j onwards: set implant_with_crown and complete_crown
                tooth_subset = self.set_tooth_status(
                    tooth_subset,
                    tooth_id,
                    row_j.name,
                    direction='from',
                    tooth_status='implant_with_crown',
                    restore_status='complete_crown'
                )

        ## ----- Case 3d: At row i, sum_variables > 0 and there are more variables after ----- ##
        else:
            # Check if all missing_status values are 'missing' or if there's at least one pd.NA
            all_missing = (tooth_subset[f"t{tooth_id}_missing_status"] == 'missing').all()
            has_na = tooth_subset[f"t{tooth_id}_missing_status"].isna().any()

            ## ----- Case 3d.1: All missing_status == 'missing' ----- ##
            if all_missing:
                # From row i onwards: set implant_with_crown and complete_crown
                tooth_subset = self.set_tooth_status(
                    tooth_subset,
                    tooth_id,
                    row_i.name,
                    direction='from',
                    tooth_status='implant_with_crown',
                    restore_status='complete_crown'
                )

            ## ----- Case 3d.2: At least one missing_status == pd.NA ----- ##
            elif has_na:
                # Get rows after row i
                mask_after_i = tooth_subset.index > row_i.name
                rows_after_i = tooth_subset[mask_after_i]

                # Check if there are consecutive rows with sum_variables == 0 immediately after row i
                if len(rows_after_i) > 0:
                    # Find consecutive zeros from the start
                    consecutive_zeros = []
                    for idx in rows_after_i.index:
                        if rows_after_i.loc[idx, f"sum_variables_t{tooth_id}"] == 0:
                            consecutive_zeros.append(idx)
                        else:
                            break

                    # If there are consecutive zeros immediately after row i
                    if len(consecutive_zeros) > 0:
                        # Set row i as 'extracted'
                        tooth_subset.loc[row_i.name, f"t{tooth_id}_tooth_status"] = 'extracted'

                        # Find first row after the zeros with sum_variables > 0
                        rows_after_zeros = tooth_subset[tooth_subset.index > consecutive_zeros[-1]]
                        row_next_variables = self.find_first_row(rows_after_zeros, f"sum_variables_t{tooth_id}", ">0")

                        if row_next_variables is not None:
                            # From that row onwards: set implant_with_crown and complete_crown
                            tooth_subset = self.set_tooth_status(
                                tooth_subset,
                                tooth_id,
                                row_next_variables.name,
                                direction='from',
                                tooth_status='implant_with_crown',
                                restore_status='complete_crown'
                            )
                    else:
                        # No consecutive zeros immediately after row i
                        # From row i onwards: set implant_with_crown and complete_crown
                        tooth_subset = self.set_tooth_status(
                            tooth_subset,
                            tooth_id,
                            row_i.name,
                            direction='from',
                            tooth_status='implant_with_crown',
                            restore_status='complete_crown'
                        )
                else:
                    # No rows after row i
                    # From row i onwards: set implant_with_crown and complete_crown
                    tooth_subset = self.set_tooth_status(
                        tooth_subset,
                        tooth_id,
                        row_i.name,
                        direction='from',
                        tooth_status='implant_with_crown',
                        restore_status='complete_crown'
                    )

        return tooth_subset

    ### ----- All Helper Functions ----- ###

    def col_subset_of_tooth_subset(self, tooth_id):
        """
        Extract relevant columns for a specific tooth
        """
        sum_missing_index = self.research_id_group.columns.get_loc('sum_missing')
        first_cols = self.research_id_group.columns[:sum_missing_index + 1]
        tooth_cols = [col for col in self.research_id_group.columns if f't{tooth_id}' in col]
        selected_cols = list(first_cols) + tooth_cols
        return self.research_id_group[selected_cols].copy()

    @staticmethod
    def find_first_row(tooth_subset, column, value):
        """
        Find first row matching condition
        """
        if value == '>0':
            matches = tooth_subset[tooth_subset[column] > 0]
        else:
            matches = tooth_subset[tooth_subset[column] == value]

        return matches.iloc[0] if len(matches) > 0 else None

    @staticmethod
    def set_tooth_status(tooth_subset, tooth_id, row_idx, direction='from', **statuses):
        """
        Set tooth status fields for rows relative to row_idx

        Args:
            tooth_subset: DataFrame subset for this tooth (modified in place)
            tooth_id: Tooth identifier
            row_idx: Reference row index
            direction: 'from' (>=), 'after' (>), 'before' (<), 'at' (==), 'to' (<=)
            **statuses: Status fields to set (e.g., missing_status='missing', tooth_status='implant_with_crown')

        Returns:
            tooth_subset: Modified DataFrame
        """
        mask_map = {
            'from': tooth_subset.index >= row_idx,
            'after': tooth_subset.index > row_idx,
            'before': tooth_subset.index < row_idx,
            'at': tooth_subset.index == row_idx,
            'to': tooth_subset.index <= row_idx,
        }

        mask = mask_map.get(direction)
        if mask is None:
            raise ValueError(f"Invalid direction: {direction}")

        for status_type, value in statuses.items():
            col_name = f"t{tooth_id}_{status_type}"
            tooth_subset.loc[mask, col_name] = value

        return tooth_subset

    def handle_post_missing_variables(self, tooth_id, tooth_subset):
        """
        Handle cases where variables exist after tooth goes missing.
        If the variables at row i match the last row before missing status,
        likely an implant was placed and variables should be cleared.

        Args:
            tooth_id: Tooth identifier
            tooth_subset: DataFrame subset for this tooth

        Returns:
            Modified tooth_subset
        """
        # Step 1: Find first instance of missing_status == 'missing'
        row_first_missing = self.find_first_row(tooth_subset, f"t{tooth_id}_missing_status", "missing")

        if row_first_missing is None:
            return tooth_subset

        # Step 2: From this row and below, find first row where sum_variables > 0
        mask_from_missing = tooth_subset.index >= row_first_missing.name
        rows_from_missing = tooth_subset[mask_from_missing]
        row_i = self.find_first_row(rows_from_missing, f"sum_variables_t{tooth_id}", ">0")

        if row_i is None:
            return tooth_subset

        # Step 3: Get all variable columns for this tooth
        all_variable_cols = (
            [col for col in tooth_subset.columns if f"t{tooth_id}" in col and any(var_type in col for var_type in ['bleeding', 'furcation', 'mag', 'mobility', 'pocket', 'recession', 'suppuration'])]
        )

        # Find columns (m columns) at row i that have values > 0 and are not missing/not_available
        m_columns = []
        for col in all_variable_cols:
            cell_value = tooth_subset.loc[row_i.name, col]
            if pd.notna(cell_value) and cell_value != 'not_available' and (
                    isinstance(cell_value, (int, float)) and cell_value > 0
            ):
                m_columns.append(col)

        if not m_columns:
            return tooth_subset

        # Step 4: Look back to find the last row before row i where sum_variables > 0
        mask_before_i = tooth_subset.index < row_i.name
        rows_before_i = tooth_subset[mask_before_i]
        rows_with_variables = rows_before_i[rows_before_i[f"sum_variables_t{tooth_id}"] > 0]

        if len(rows_with_variables) == 0:
            return tooth_subset

        row_last_before_i = rows_with_variables.iloc[-1]

        # Step 5: Compare values in m_columns between row i and row_last_before_i
        all_equal = True
        for col in m_columns:
            if tooth_subset.loc[row_i.name, col] != tooth_subset.loc[row_last_before_i.name, col]:
                all_equal = False
                break

        # Step 6: If all equal, clear the variables at row i and all rows below
        if all_equal:
            # Create mask for row i and all rows below
            mask_from_i = tooth_subset.index >= row_i.name

            for col in m_columns:
                # Determine column type and set appropriate value for row i and below
                if any(var_type in col for var_type in ['bleeding', 'furcation', 'mag', 'mobility', 'suppuration']):
                    tooth_subset.loc[mask_from_i, col] = 0
                elif any(var_type in col for var_type in ['pocket', 'recession']):
                    tooth_subset.loc[mask_from_i, col] = pd.NA

            # Subtract the number of edited columns from sum_variables for row i and below
            num_columns_edited = len(m_columns)
            tooth_subset.loc[mask_from_i, f"sum_variables_t{tooth_id}"] = tooth_subset.loc[
                                                                              mask_from_i, f"sum_variables_t{tooth_id}"] - num_columns_edited

            # Ensure sum_variables doesn't go below 0
            tooth_subset.loc[mask_from_i, f"sum_variables_t{tooth_id}"] = tooth_subset.loc[
                mask_from_i, f"sum_variables_t{tooth_id}"].clip(lower=0)

        return tooth_subset

if __name__ == "__main__":
    df = load_csv_dataset(combined_folder_path, "step_3_dataset.csv")
    # df = load_csv_dataset(combined_folder_path, "analysis_full.csv")
    x = MissingnessProcessor(df)
    y = x.process_missingness()
    save_csv_dataset(combined_folder_path, y, "processed_df.csv")