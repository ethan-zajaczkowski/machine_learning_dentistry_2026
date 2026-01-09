import numpy as np
import pandas as pd

import warnings

from utils.file_functions import save_csv_dataset
from utils.paths import combined_folder_path

warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

from data_curation.a_raw_variable_processing.raw_dataset_combiner.base_dataset_combiner import BaseDatasetCombiner
from utils.constants import EXAM_COLUMNS_WITH_CHART_TITLE


class ChartGeneralDatasetCombiner(BaseDatasetCombiner):
    """
    Child class of BaseDatasetCombiner for chart_general specifically.
    """

    def __init__(self, variable, raw_variable_datasets_list):
        super().__init__(variable, raw_variable_datasets_list)

        ## ----- Settings ----- ##
        self.curated_df = None

    ### ----- Modify each chart_general sheet ----- ###

    def modify_chart_general_sheets(self):
        """
        On each chart_general sheet, make required modifications to unify dataset styles.
        """

        new_list = []
        for i in range(len(self.raw_variable_datasets_list_or_dict)):
            print(f"===== Dataframe #{i + 1} =====")
            df_cleaned_titles = self.clean_column_name(self.raw_variable_datasets_list_or_dict[i])
            df_merged_columns = self.merge_code_and_condition(df_cleaned_titles)
            df_removed_materials = self.remove_material(df_merged_columns)
            new_list.append(df_removed_materials)
            print("\n")

        self.raw_variable_datasets_list_or_dict = new_list
        return new_list

    @staticmethod
    def clean_column_name(df):
        """
        Helper function for unique_columns. In columns with tooth specific info, remove information on tooth.
        i.e. 'T16 SURFACES' -> 'SURFACES'
        """
        df = df.copy()

        for column in df.columns:
            if column.endswith("s") or column.endswith("S"):
                new_name = column[:-1]  # Remove last character
                df.rename(columns={column: new_name}, inplace=True)

        return df

    @staticmethod
    def merge_code_and_condition(df):
        """
        Merge columns with 'Code' into columns with 'CONDITION' per tooth.
        """

        df = df.copy()
        column_names = df.columns.tolist()
        code_columns = [col for col in column_names if 'Code' in col]

        # Case 1: In a df, no "Code" columns exist
        if len(code_columns) == 0:
            print(f"This dataframe does not contain a tooth with CODE and CONDITION.")
            return df

        for col_name in code_columns:
            prefix = col_name.replace(' Code', '')
            condition_name = prefix + " CONDITION"

            if condition_name not in df.columns:
                # Case 2: Code column exists but no CONDITION column - rename Code to CONDITION
                df.rename(columns={col_name: condition_name}, inplace=True)
                print(f"Renamed {col_name} to {condition_name}")

            else:
                # Case 3: Both Code and CONDITION columns exist - merge them
                code_data = df[col_name].notna()
                condition_data = df[condition_name].notna()

                # Case 3a: Both have data - combine with separator
                both_mask = code_data & condition_data
                if both_mask.any():
                    df.loc[both_mask, condition_name] = (
                            df.loc[both_mask, col_name].astype(str) + " | " +
                            df.loc[both_mask, condition_name].astype(str)
                    )

                # Case 3b: Only code has data - use code value
                code_only_mask = code_data & ~condition_data
                if code_only_mask.any():
                    df.loc[code_only_mask, condition_name] = df.loc[code_only_mask, col_name]

                # Drop the code column after merging
                df.drop(columns=[col_name], inplace=True)
                print(f"Merged {col_name} into {condition_name}")

            return df

    @staticmethod
    def remove_material(df):
        """
        Remove material column from chart_general datasets.
        """

        materials_columns = [col for col in df.columns if "MATERIAL" in col]
        if len(materials_columns) == 0:
            print(f"This dataframe does not contain 'MATERIAL' columns.")
            return df
        else:
            for col_name in materials_columns:
                df.drop(columns=[col_name], inplace=True)
            print(f"Removed {len(materials_columns)} 'MATERIAL' columns from this dataframe.")
            return df

    ### ----- Process chart_general entirely ----- ###

    def process_chart_general(self):
        """
        Transforms raw chart_general dataset to a ready interim dataset.
        """
        # Step 1: CONDITIONS, SURFACE, VALUE Column Modifications
        self.string_and_lowercase_columns(self.raw_variable_datasets_merged, ["CONDITION", "SURFACE", "VALUE"])

        # Step 2: Collapse rows of the same exam into one cell (per column)
        self.collapse_rows()

        # Step 3: Add missing_status to the dataframe
        self.add_missing_status()

        # Step 4: Add tooth condition columns
        self.add_new_columns()

        # Step 5: Column Removal
        self.remove_value_and_treatment_columns()

        # Step 6: Reorder columns
        self.reorder_columns()

        # Step 7: NaN Filling
        self.fill_empty_cells()

        # Step 8: Final Modifications
        final_df = self.rename_and_retype_exam_level_columns(self.curated_df)

        self.raw_variable_datasets_final = final_df
        return final_df

    ### ----- Step 1 ----- ###

    def string_and_lowercase_columns(self, df, columns):
        """
        Take a df and on the desired columns, make all the characters lowercase.
        """
        for col_name in columns:
            names = [col for col in df.columns if col_name in col]
            for name in names:
                mask = df[name].isna()
                df[name] = df[name].astype(str).str.lower()
                df[name] = df[name].replace('nan', pd.NA)
                df.loc[mask, name] = pd.NA

        self.curated_df = df
        return df

    ### ----- Step 2 ----- ###

    def collapse_rows(self):
        """
        Collapsing all rows for one exam, for one column, into one single cell.
        """
        agg_dict = {}
        collapse_cols = ["CONDITION", "NOTE"]
        for tooth in self.tooth_order:
            print(f' - Collapsing columns on tooth {tooth}')

            for col_suffix in collapse_cols:
                col_name = f'T{tooth} {col_suffix}'
                if col_name in self.curated_df.columns:
                    agg_dict[col_name] = self.join_unique_values

        collapsed = self.curated_df.groupby(EXAM_COLUMNS_WITH_CHART_TITLE).agg(agg_dict).reset_index()

        self.curated_df = collapsed
        return collapsed

    ### ----- Step 3 ----- ###

    def add_missing_status(self):
        """
        Function to add missing_status of a tooth.
        """
        # Part 1: Main processing block
        for tooth in self.tooth_order:
            print(f' - Adding missing_status column on tooth {tooth}')

            # Part 2: Get condition columns and create missing_status columns
            condition_col = f"T{tooth} CONDITION"
            missing_status_col = f"t{tooth}_missing_status"

            # Part 3: Fill missing_status with 'missing' if its in the condition columns
            self.curated_df[missing_status_col] = np.where(self.curated_df[condition_col].str.contains('missing', na=False), 'missing', pd.NA)

        return self.curated_df

    ### ----- Step 4 ----- ###

    def add_new_columns(self):
        """
        Function to add the condition of a tooth (probably the most import function, as this will act as the supervised label):

        1. Find all columns with "condition" and "surface" in their column substring
        2. Make a new temp column called "tXX_state" where XX is the tooth number. That aggregates the cell from condition and surfaces as "<condition>, <surface>". If there is nothing in surface, then just return "<condition>" but never return just "<surface>".
        3. Drop the original "condition" and "surface" columns.
        """
        # Part 1: Main processing block
        for tooth in self.tooth_order:
            print(f' - Adding condition and note columns on tooth {tooth}')

            # Part 2a: Get columns
            condition_col = f"T{tooth} CONDITION"

            # Part 2b: Extract values

            ## ----- Part 2b.1: Spatial related ----- ##

            # ----- Contact (open contact <--/-->, loose contact  <--/-->) ----- #
            if tooth in self.q1_teeth or tooth in self.q4_teeth:
                # Q1 and Q4 teeth: <-- = Distal, --> = Mesial
                self.curated_df[f"t{tooth}_D_contact"] = np.where(self.curated_df[condition_col].str.contains('open contact <--', na=False), 2,
                    np.where(self.curated_df[condition_col].str.contains('loose contact <--', na=False), 1, 0))
                self.curated_df[f"t{tooth}_M_contact"] = np.where(self.curated_df[condition_col].str.contains('open contact -->', na=False), 2,
                    np.where(self.curated_df[condition_col].str.contains('loose contact -->', na=False), 1, 0))

            elif tooth in self.q2_teeth or tooth in self.q3_teeth:
                # Q2 and Q3 teeth: <-- = Mesial, --> = Distal
                self.curated_df[f"t{tooth}_M_contact"] = np.where(self.curated_df[condition_col].str.contains('open contact <--', na=False), 2,
                    np.where(self.curated_df[condition_col].str.contains('loose contact <--', na=False), 1, 0))
                self.curated_df[f"t{tooth}_D_contact"] = np.where(self.curated_df[condition_col].str.contains('open contact -->', na=False), 2,
                    np.where(self.curated_df[condition_col].str.contains('loose contact -->', na=False), 1, 0))

            # ----- Drifted (drifted <--/-->) ----- #
            if tooth in self.q1_teeth or tooth in self.q4_teeth:
                # Q1 and Q4 teeth: <-- = Distal, --> = Mesial
                self.curated_df[f"t{tooth}_D_drifted"] = np.where(self.curated_df[condition_col].str.contains('drifted <--', na=False), 1, 0)
                self.curated_df[f"t{tooth}_M_drifted"] = np.where(self.curated_df[condition_col].str.contains('drifted -->', na=False), 1, 0)

            elif tooth in self.q2_teeth or tooth in self.q3_teeth:
                # Q2 and Q3 teeth: <-- = Mesial, --> = Distal
                self.curated_df[f"t{tooth}_M_drifted"] = np.where(self.curated_df[condition_col].str.contains('drifted <--', na=False), 1, 0)
                self.curated_df[f"t{tooth}_D_drifted"] = np.where(self.curated_df[condition_col].str.contains('drifted -->', na=False), 1, 0)

            ## ----- Part 2b.2: Rotation related ----- ##

            # ----- Tilted (tilted right/left), assuming we are looking directly at the person (the face is the axis of rotation) ----- #
            if tooth in self.maxillary_teeth:
                # Maxillary teeth
                self.curated_df[f"t{tooth}_tilted_clockwise"] = np.where(self.curated_df[condition_col].str.contains('tilted left', na=False), 1, 0)
                self.curated_df[f"t{tooth}_tilted_counterclockwise"] = np.where(self.curated_df[condition_col].str.contains('tilted right', na=False), 1, 0)

            elif tooth in self.mandibular_teeth:
                # Mandibular teeth
                self.curated_df[f"t{tooth}_tilted_clockwise"] = np.where(self.curated_df[condition_col].str.contains('tilted right', na=False), 1, 0)
                self.curated_df[f"t{tooth}_tilted_counterclockwise"] = np.where(self.curated_df[condition_col].str.contains('tilted left', na=False), 1, 0)

            # ----- Rotated (rotated <--/-->), assuming the gum is the axis of rotation ----- #
            if tooth in self.maxillary_teeth:
                # Maxillary teeth
                self.curated_df[f"t{tooth}_rotated_counterclockwise"] = np.where(self.curated_df[condition_col].str.contains('rotated <--', na=False), 1, 0)
                self.curated_df[f"t{tooth}_rotated_clockwise"] = np.where(self.curated_df[condition_col].str.contains('rotated -->', na=False), 1, 0)

            elif tooth in self.mandibular_teeth:
                # Mandibular teeth
                self.curated_df[f"t{tooth}_rotated_clockwise"] = np.where(self.curated_df[condition_col].str.contains('rotated <--', na=False), 1, 0)
                self.curated_df[f"t{tooth}_rotated_counterclockwise"] = np.where(self.curated_df[condition_col].str.contains('rotated -->', na=False), 1, 0)

            ## ----- Part 2b.3: Descriptions ----- ##

            # ----- Malaligned (malalignment) ----- #
            self.curated_df[f"t{tooth}_malaligned"] = np.where(self.curated_df[condition_col].str.contains('malalignment', na=False), 1, 0)

            # ----- Sequence ----- #
            def combine_conditions(row):
                """Combine multiple condition values with comma separator"""
                conditions = []

                if pd.notna(row[condition_col]):
                    condition_str = row[condition_col]

                    if 'residual root' in condition_str:
                        conditions.append('residual root')
                    if 'super numerary' in condition_str:
                        conditions.append('super numerary')

                return ', '.join(conditions) if conditions else pd.NA

            self.curated_df[f"t{tooth}_general_sequence"] = self.curated_df.apply(combine_conditions, axis=1)

            # Part 2c: Add a new general_notes column
            general_notes_col = f"T{tooth} NOTE"
            self.curated_df[f"t{tooth}_general_notes"] = self.curated_df[general_notes_col]

            # Part 2d: Drop the original columns
            self.curated_df.drop(columns=[condition_col, general_notes_col], inplace=True)

        return self.curated_df

    ### ----- Step 5 ----- ###

    def remove_value_and_treatment_columns(self):
        """
        Remove "VALUE" and "TREATMENT". Value is an internal code of representation, Treatment is always empty.
        """
        print(" - Dropping SURFACE, VALUE and TREATMENT columns")
        keywords = ["SURFACE", "VALUE", "TREATMENT"]
        columns = [col for col in self.curated_df.columns if any(keyword in col for keyword in keywords)]
        curated_df = self.curated_df.drop(columns=columns)

        self.curated_df = curated_df
        return curated_df

    ### ----- Step 6 ----- ###

    def reorder_columns(self):
        """
        Reorder columns.
        """
        print(" - Reordering all columns")

        # Part 1: Get the columns
        missing_status_cols = []
        general_sequence_cols = []
        general_notes_cols = []
        contact_cols = []
        drifted_cols = []
        malaligned_cols = []
        tilted_cols = []
        rotated_cols = []

        for tooth in self.tooth_order:

            # Part 1a: Tooth level variables
            missing_status_cols.append(f"t{tooth}_missing_status")
            general_sequence_cols.append(f"t{tooth}_general_sequence")
            general_notes_cols.append(f"t{tooth}_general_notes")

            # Part 1b: Surface level variables
            if (tooth in self.q1_teeth) or (tooth in self.q4_teeth):
                contact_cols.append(f"t{tooth}_D_contact")
                contact_cols.append(f"t{tooth}_M_contact")
                drifted_cols.append(f"t{tooth}_D_drifted")
                drifted_cols.append(f"t{tooth}_M_drifted")
            elif (tooth in self.q2_teeth) or (tooth in self.q3_teeth):
                contact_cols.append(f"t{tooth}_M_contact")
                contact_cols.append(f"t{tooth}_D_contact")
                drifted_cols.append(f"t{tooth}_M_drifted")
                drifted_cols.append(f"t{tooth}_D_drifted")

            malaligned_cols.append(f"t{tooth}_malaligned")

            if tooth in self.maxillary_teeth:
                tilted_cols.append(f"t{tooth}_tilted_counterclockwise")
                tilted_cols.append(f"t{tooth}_tilted_clockwise")
                rotated_cols.append(f"t{tooth}_rotated_clockwise")
                rotated_cols.append(f"t{tooth}_rotated_counterclockwise")
            elif tooth in self.mandibular_teeth:
                tilted_cols.append(f"t{tooth}_tilted_clockwise")
                tilted_cols.append(f"t{tooth}_tilted_counterclockwise")
                rotated_cols.append(f"t{tooth}_rotated_counterclockwise")
                rotated_cols.append(f"t{tooth}_rotated_clockwise")

        # Part 2: Define order
        column_order = EXAM_COLUMNS_WITH_CHART_TITLE + missing_status_cols + general_sequence_cols + general_notes_cols + contact_cols + drifted_cols + malaligned_cols + tilted_cols + rotated_cols
        self.curated_df = self.curated_df[column_order]
        return self.curated_df

    ### ----- Step 7 ----- ###

    def fill_empty_cells(self):
        """
        Fill empty cells (various forms) with pd.NA.
        """
        print(" - Final modifications")
        df = self.curated_df.copy()

        # Replace various forms of "empty" with pd.NA
        empty_indicators = ['', ' ', 'nan', 'NaN', 'null', 'NULL', 'None', "<na>", "<Na>", "<NA>"]

        for indicator in empty_indicators:
            df = df.replace(indicator, pd.NA)

        self.curated_df = df
        return df

    @staticmethod
    def join_unique_values(x):
        """
        Join unique non-null values.
        """
        unique_vals = x.dropna().drop_duplicates()
        if len(unique_vals) == 0:
            return pd.NA
        return ' || '.join(unique_vals.astype(str))