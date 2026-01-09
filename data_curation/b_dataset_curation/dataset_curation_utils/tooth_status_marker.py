import pandas as pd

from data_curation.b_dataset_curation.dataset_curation_utils.base_analysis import BaseAnalysis
from utils.constants import WISDOM_TEETH
from utils.file_functions import load_csv_dataset, save_csv_dataset
from utils.paths import combined_folder_path


class ToothStatusMarker(BaseAnalysis):
    """
    Marks variable columns for wisdom teeth and missing teeth appropriately.
    Processes each research_id, exam by exam, tooth by tooth.
    """

    def __init__(self, curated_dataset):
        super().__init__(curated_dataset)
        self.variable_types = [
            'bleeding', 'furcation', 'mag', 'mobility', 'pocket', 'recession', 'suppuration',
            'fillings', 'D_contact', 'M_contact', 'D_drifted', 'M_drifted',
            'tilted_counterclockwise', 'rotated_counterclockwise', 'malaligned'
        ]

    def mark_all_teeth(self):
        """
        Main function to process all research_ids and mark teeth appropriately.
        """
        print(f"Processing {self.curated_dataset['research_id'].nunique()} research_ids...")

        for idx, (research_id, group) in enumerate(
                self.curated_dataset.groupby('research_id', sort=True), 1
        ):
            print(f" - Processing research_id {research_id} ({idx}/{self.curated_dataset['research_id'].nunique()})")
            self.mark_research_id_teeth(research_id)

        return self.curated_dataset

    def mark_research_id_teeth(self, research_id):
        """
        Process all exams for a single research_id.
        """
        # Get all rows for this research_id
        research_id_mask = self.curated_dataset['research_id'] == research_id
        research_id_indices = self.curated_dataset[research_id_mask].index

        # Process each exam (row) for this research_id
        for exam_idx in research_id_indices:
            self.mark_exam_teeth(exam_idx)

    def mark_exam_teeth(self, exam_idx):
        """
        Process all teeth for a single exam (single row).

        Args:
            exam_idx: Index of the exam row in curated_dataset
        """
        # Process each tooth
        for tooth_id in self.tooth_order:
            # Check if tooth is wisdom tooth
            if self.is_wisdom_tooth(tooth_id):
                self.mark_tooth_variables(exam_idx, tooth_id, "wisdom_tooth")

            # Check if tooth is missing
            elif self.is_tooth_missing(exam_idx, tooth_id):
                self.mark_tooth_variables(exam_idx, tooth_id, "missing_tooth")

    @staticmethod
    def is_wisdom_tooth(tooth_id):
        """
        Check if the tooth is a wisdom tooth.
        """
        return tooth_id in WISDOM_TEETH

    def is_tooth_missing(self, exam_idx, tooth_id):
        """
        Determine if a tooth is missing at this exam.
        A tooth is missing if:
        - t{tooth_id}_missing_status == 'missing'
        - t{tooth_id}_tooth_status == pd.NA
        - t{tooth_id}_restore_status == pd.NA
        """
        missing_status_col = f"t{tooth_id}_missing_status"
        tooth_status_col = f"t{tooth_id}_tooth_status"
        restore_status_col = f"t{tooth_id}_restore_status"

        # Get values for this exam
        missing_status = self.curated_dataset.loc[exam_idx, missing_status_col]
        tooth_status = self.curated_dataset.loc[exam_idx, tooth_status_col]
        restore_status = self.curated_dataset.loc[exam_idx, restore_status_col]

        # Check all conditions
        is_missing = (
                missing_status == 'missing' and
                pd.isna(tooth_status) and
                pd.isna(restore_status)
        )

        return is_missing

    def mark_tooth_variables(self, exam_idx, tooth_id, marker_value):
        """
        Mark all variable columns for a tooth with the specified value.
        """
        # Get all variable columns for this tooth
        variable_cols = [
            col for col in self.curated_dataset.columns
            if f"t{tooth_id}" in col and
               any(var_type in col for var_type in self.variable_types)
        ]

        # Set all variable columns to the marker value
        for col in variable_cols:
            self.curated_dataset.loc[exam_idx, col] = marker_value

        self.curated_dataset.loc[exam_idx, f"t{tooth_id}_tooth_status"] = marker_value
        self.curated_dataset.loc[exam_idx, f"t{tooth_id}_restore_status"] = marker_value