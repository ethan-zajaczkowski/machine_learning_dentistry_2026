from collections import Counter

import pandas as pd

from utils.constants import EXAM_IDENTIFIERS, EXAM_IDENTIFIERS_WITHOUT_EXAM_TYPE, WISDOM_TEETH
from utils.file_functions import save_csv_dataset
from utils.paths import interim_folder_path, combined_folder_path, teeth_related_folder
from utils.tooth_ordering_logic import generate_teeth_order


class BaseLevelDatasetCurator:
    """
    Base class to convert many interim variable datasets into one combined dataset.
    """
    def __init__(self, dataset_type, variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_exam_level_aggregate_values, index_values, include_restoration_notes):
        ## ----- Type ----- ##
        self.dataset_type = dataset_type

        ## ----- Paths ----- ##
        self.interim_folder_path = interim_folder_path
        self.combined_folder_path = combined_folder_path
        self.exam_columns = EXAM_IDENTIFIERS
        self.exam_columns_wo_exam_type = EXAM_IDENTIFIERS_WITHOUT_EXAM_TYPE

        ## ----- Variables and Datasets ----- ##
        self.variables_list = variable_list
        self.tooth_level_variables = tooth_level_variables
        self.site_level_variables = site_level_variables
        self.chart_restore_variables = ["fillings", "veneer", "crowns", "bridged", "implants", "bridged_pontic", "extraction_needed", "restore_notes"]

        ## ----- Settings ----- ##
        self.include_wisdom_teeth = include_wisdom_teeth
        self.include_exam_level_aggregate_values = include_exam_level_aggregate_values
        self.index_values = index_values
        self.include_restoration_notes = include_restoration_notes

        ## ----- Tooth Mapping Related ----- ##
        tooth_order = generate_teeth_order()
        self.q1_teeth = tooth_order['upper_right']
        self.q2_teeth = tooth_order['upper_left']
        self.q3_teeth = tooth_order['lower_right']
        self.q4_teeth = tooth_order['lower_left']
        self.maxillary_teeth = tooth_order['maxillary']
        self.mandibular_teeth = tooth_order['mandibular']
        self.tooth_order = tooth_order['complete']

        ## ----- Final Dataset ----- ##
        self.curated_dataset = None

    def save_dataset_to_combined_folder(self, name=None):
        """
        Save self.curated_dataset to the combined folder.
        """
        if name is None:
            name = f"combined_{self.dataset_type}.csv"
        save_csv_dataset(self.combined_folder_path, self.curated_dataset, name)

    def create_cluster_id(self, mode):
        """
        Create a cluster_id column by concatenating IDs based on mode.

        mode (str): either 'tooth_level' or 'site_level'
            - 'tooth_level' => for combined_tooth_level.csv, reseaerch_id + tooth_id\n
            - 'site_level' =>  for combined_site_level.csv, reseaerch_id + tooth_id + site_id
        """
        # Part 1: Validate mode
        if mode not in ['tooth_level', 'site_level']:
            raise ValueError(f"Mode must be one of 'tooth_level', 'site_level', not '{mode}'")

        # Part 2: Base information
        df_copy = self.curated_dataset.copy()

        # Part 3: Create cluster_id based on mode
        if mode == 'tooth_level':
            combined_ids = (df_copy['research_id'].astype(int).astype(str) + df_copy['tooth_id'].astype(int).astype(str))

        elif mode == 'site_level':
            combined_ids = (df_copy['research_id'].astype(int).astype(str) + df_copy['tooth_id'].astype(int).astype(str) + df_copy['site'].astype(int).astype(str))

        # Part 4: Convert to int and add to first column
        combined_ids = combined_ids.astype(int)
        df_copy.insert(0, 'cluster_id', combined_ids)

        self.curated_dataset = df_copy
        return self.curated_dataset

    ### ----- Functions For Analysis ----- ###

    # def report_unique_conditions(self):
    #     """
    #     Return all the unique tooth_condition values with their counts.
    #     """
    #     # Part 1: Get columns and generate report dictionary
    #     condition_counts = {}
    #
    #     state_cols = [col for col in self.curated_dataset.columns if "state" in col]
    #     tooth_order = generate_teeth_order()["complete"]
    #
    #     # Part 2: Drop wisdom teeth if needed
    #     if not self.include_wisdom_teeth:
    #         for tooth in WISDOM_TEETH:
    #             tooth_order.remove(tooth)
    #
    #     for tooth in tooth_order:
    #         condition_counts[tooth] = {}
    #
    #     # Part 3: Get values and columns per tooth
    #     for tooth in tooth_order:
    #
    #         # Part 3a: Tooth string
    #         tooth_str = str(tooth)
    #         state_col = next(col for col in state_cols if tooth_str in col)
    #
    #         # Part 3b: Count unique values in the state_col
    #         value_counts = self.curated_dataset[state_col].astype(str).value_counts(dropna=False).to_dict()
    #
    #         # Part 3c: Update condition_counts with the counts for this tooth
    #         condition_counts[tooth] = value_counts
    #
    #     # Part 4: Create a summary sheet that aggregates counts across all teeth
    #     overall_counts = Counter()
    #     for tooth in tooth_order:
    #         overall_counts.update(condition_counts[tooth])
    #
    #     df_summary = pd.DataFrame.from_dict(overall_counts, orient='index', columns=['Count'])
    #     df_summary.index.name = 'Condition'
    #     df_summary.index = df_summary.index.astype(str)
    #     df_summary = df_summary.sort_index()
    #
    #     # Part 5: Create tooth breakdown sheet
    #     all_conditions = set()
    #     for counts in condition_counts.values():
    #         all_conditions.update(counts.keys())
    #
    #     df_breakdown = pd.DataFrame(index=sorted(all_conditions), columns=tooth_order)
    #
    #     for tooth in tooth_order:
    #         for condition in all_conditions:
    #             df_breakdown.at[condition, tooth] = condition_counts[tooth].get(condition, 0)
    #
    #     # Part 6: Export to Excel with two sheets
    #     filepath = teeth_related_folder / "summary_of_tooth_state_labels.xlsx"
    #     with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
    #         df_summary.to_excel(writer, sheet_name="summary_sheet")
    #         df_breakdown.to_excel(writer, sheet_name="tooth_breakdown_sheet", index_label="Condition")