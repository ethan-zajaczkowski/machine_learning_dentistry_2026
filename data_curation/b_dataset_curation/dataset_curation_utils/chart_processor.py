import pandas as pd
import numpy as np

from data_curation.b_dataset_curation.dataset_curation_utils.base_analysis import BaseAnalysis

class ChartProcessor(BaseAnalysis):
    """
    Class to process chart_endo, chart_general, chart_restore.
    """
    def __init__(self, curated_dataset):
        super().__init__(curated_dataset)

    def process_chart_datasets(self):
        """
        Main function to process all chart datasets.
        """
        # Part 1: Combine all note columns
        self.combine_note_columns()

        # Part 2: Combine all sequence columns
        self.create_status_and_restore_columns()

        return self.curated_dataset

    ### ----- Part 1: Combining Restore Columns ----- ###

    def combine_note_columns(self):
        """
        Combine the notes columns.
        """
        print(f"\n - Combining note columns ")

        # Part 1: Main processing block
        for tooth in self.tooth_order:

            # Part 2: Find columns for this tooth
            general_note_col = next((col for col in self.general_note_cols if f"t{tooth}_" in col), None)
            restore_note_col = next((col for col in self.restore_note_cols if f"t{tooth}_" in col), None)
            endo_note_col = next((col for col in self.endo_note_cols if f"t{tooth}_" in col), None)

            # Part 3: Combine all notes into one column
            all_notes_col = f"t{tooth}_all_notes"

            def combine_notes(row):
                notes = []

                # Collect non-null, non-empty values
                for col in [general_note_col, restore_note_col, endo_note_col]:
                    if col is not None and pd.notna(row[col]) and row[col] != "":
                        notes.append(str(row[col]))

                # Remove duplicates while preserving order
                seen = set()
                unique_notes = []
                for note in notes:
                    if note not in seen:
                        seen.add(note)
                        unique_notes.append(note)

                # Join with comma separator, or return NA if empty
                return ', '.join(unique_notes) if unique_notes else pd.NA

            self.curated_dataset[all_notes_col] = self.curated_dataset.apply(combine_notes, axis=1)
            self.curated_dataset.drop(columns=[general_note_col, restore_note_col, endo_note_col], inplace=True)

        return self.curated_dataset

    ### ----- Part 2: Combining Restore Columns ----- ###

    def create_status_and_restore_columns(self):
        """
        Combine the sequence columns.
        """
        print(f"\n - Creating tooth_status and tooth_restore columns ")

        # Part 1: Main processing block
        for tooth in self.tooth_order:

            # Part 2: Find columns for this tooth
            general_sequence_col = next((col for col in self.general_sequence_cols if f"t{tooth}_" in col), None)
            restore_sequence_col = next((col for col in self.restore_sequence_cols if f"t{tooth}_" in col), None)
            restore_work_col = next((col for col in self.restorative_work_cols if f"t{tooth}_" in col), None)
            endo_col = next((col for col in self.chart_endo_cols if f"t{tooth}_" in col), None)

            # Part 3a: Move defective root canal into restore_sequence
            self.curated_dataset[endo_col] = self.curated_dataset[endo_col].apply(lambda x: x.lower() if isinstance(x, str) else x)
            defective_root_canal_mask = self.curated_dataset[endo_col] == "defective root canal"
            existing_content_mask = defective_root_canal_mask & self.curated_dataset[restore_sequence_col].notna() & (self.curated_dataset[restore_sequence_col] != "")
            empty_content_mask = defective_root_canal_mask & (~existing_content_mask)

            # Part 3b: Add with comma separator if content exists
            self.curated_dataset.loc[existing_content_mask, restore_sequence_col] = (self.curated_dataset.loc[existing_content_mask, restore_sequence_col] + ", defective_root_canal")
            self.curated_dataset.loc[empty_content_mask, restore_sequence_col] = "defective_root_canal"

            # Part 3c: Remove from original column
            self.curated_dataset.loc[defective_root_canal_mask, endo_col] = pd.NA

            # Part 4: Create tooth_status_col by combining general_sequence and restore_sequence
            tooth_status_col = f"t{tooth}_tooth_status"

            # Combine general_sequence and restore_sequence
            general_has_value = self.curated_dataset[general_sequence_col].notna()
            restore_has_value = self.curated_dataset[restore_sequence_col].notna()

            self.curated_dataset[tooth_status_col] = np.where(
                general_has_value & restore_has_value,
                self.curated_dataset[general_sequence_col].astype(str) + ', ' + self.curated_dataset[restore_sequence_col].astype(str),
                np.where(general_has_value & ~restore_has_value, self.curated_dataset[general_sequence_col],
                np.where(~general_has_value & restore_has_value, self.curated_dataset[restore_sequence_col], pd.NA
            )))

            # Part 5: Combined restore_work and endo columns
            restore_status_col = f"t{tooth}_restore_status"

            # Part 5a: Helper function
            def is_zero_like(series):
                """
                Helper function to check if value is zero-like
                """
                return (series.isna()) | (series == '') | (series == '0') | (series == 0) | (series == '0.0') | (series == 0.0) | (pd.to_numeric(series, errors='coerce') == 0)

            # Part 5b: Combining columns
            restore_is_zero = is_zero_like(self.curated_dataset[restore_work_col])
            endo_is_zero = is_zero_like(self.curated_dataset[endo_col])

            self.curated_dataset[restore_status_col] = np.where(
                ~restore_is_zero & ~endo_is_zero,
                self.curated_dataset[restore_work_col].astype(str) + ', ' + self.curated_dataset[endo_col].astype(str),
                np.where(~restore_is_zero & endo_is_zero, self.curated_dataset[restore_work_col].astype(str),
                np.where(restore_is_zero & ~endo_is_zero, self.curated_dataset[endo_col].astype(str), pd.NA
            )))

            # Drop original columns including general_sequence
            self.curated_dataset.drop(columns=[general_sequence_col, restore_sequence_col, restore_work_col, endo_col], inplace=True)

        return self.curated_dataset