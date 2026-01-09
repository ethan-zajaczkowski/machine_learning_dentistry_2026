import numpy as np
import pandas as pd

from data_curation.b_dataset_curation.dataset_curation_utils.base_analysis import BaseAnalysis
from utils.constants import EXAM_IDENTIFIERS

class IndexProcessor(BaseAnalysis):
    """
    Class to for index columns (pcnt_bleeding, pcnt_plaque, etc.).

    :param curated_dataset: dataset we are editing
    :param index_dataset: the interim index dataset
    :param variable_list: the list of variables
    :param mode: either "from_source" or "calculate". "from_source" uses index values from the dataset source. "calculate" recalculates index columns based on numbers in the dataset.
    """
    def __init__(self, curated_dataset, index_dataset, variable_list, mode, include_exam_level_aggregate_values, exam_columns_wo_exam_type):
        super().__init__(curated_dataset)
        self.index_dataset = index_dataset
        self.variable_list = variable_list
        self.mode = mode
        self.include_exam_level_aggregate_values = include_exam_level_aggregate_values
        self.exam_columns_wo_exam_type = exam_columns_wo_exam_type

    def get_index_columns(self):
        """
        Main function to get index columns.
        """
        # Part 1: Get default index columns
        self.get_dataset_index_columns()

        # Part 2: Do a check on the numbers (need this because after analysis, for some reason index numbers don't match to what is in dataset)
        self.update_index_columns()

        # Part 3: Fill in gaps for 'missing_teeth' column
        self.fill_gaps_in_columns()

        self.curated_dataset['research_id'] = pd.to_numeric(self.curated_dataset['research_id'])
        self.curated_dataset = self.curated_dataset.sort_values(by=['research_id', 'exam_date'])

        return self.curated_dataset

    def get_dataset_index_columns(self):
        """
        Function to merge index columns from interim_index.csv. We use these as "base numbers" and will check their accuracy later.
        """
        # Part 1: Ensure all necessary columns are of the right type before merging
        print(" - Loading dataset's index columns")

        # Part 1a: Main dataset - convert exam_id properly, handling NaN
        self.curated_dataset['exam_id'] = self.curated_dataset['exam_id'].apply(
            lambda x: str(int(float(x))) if pd.notna(x) and '||' not in str(x) else x
        )
        self.curated_dataset['exam_date'] = pd.to_datetime(self.curated_dataset['exam_date']).dt.strftime('%Y-%m-%d')
        self.curated_dataset['research_id'] = self.curated_dataset['research_id'].astype(str)

        # Part 1b: Index dataset - convert exam_id properly, handling NaN
        self.index_dataset['exam_id'] = self.index_dataset['exam_id'].apply(lambda x: str(int(x)) if pd.notna(x) else x)
        self.index_dataset['exam_date'] = pd.to_datetime(self.index_dataset['exam_date']).dt.strftime('%Y-%m-%d')
        self.index_dataset['research_id'] = self.index_dataset['research_id'].astype(str)

        # Drop exam_type from index_dataset before merging to avoid duplicates
        self.index_dataset = self.index_dataset.drop(columns=['exam_type'])

        # Part 2: Merge
        merge_df = pd.merge(self.curated_dataset, self.index_dataset, how="outer", on=self.exam_columns_wo_exam_type)

        # Part 3: Reorder
        index_cols = [col for col in self.index_dataset.columns if col not in EXAM_IDENTIFIERS]
        insert_pos = merge_df.columns.get_loc("exam_type") + 1
        cols = list(merge_df.columns)
        remaining = [col for col in cols if col not in index_cols]
        new_order = remaining[:insert_pos] + index_cols + remaining[insert_pos:]
        new_df = merge_df[new_order]

        # Part 4: Round the appropriate columns
        for col in index_cols:
            if col in new_df.columns and pd.api.types.is_numeric_dtype(new_df[col]):
                if col.startswith('pcnt_of_'):
                    new_df[col] = new_df[col].apply(lambda x: round(x) if pd.notna(x) else x)
                else:
                    new_df[col] = new_df[col].apply(lambda x: round(x, 2) if pd.notna(x) else x).astype('float')

        self.curated_dataset = new_df

    def update_index_columns(self):
        """
        Function to check if dataset index columns match and also to impute other variables.
        """
        print(" - Checking if index values match dataset values")

        # Part 1: Bleeding
        if "bleeding" in self.variable_list:
            self.process_variable_imputation('bleeding')

        # Part 2: Suppuration
        if "suppuration" in self.variable_list:
            self.process_variable_imputation('suppuration')

        return self.curated_dataset

    def process_variable_imputation(self, variable_name):
        """
        Generalized function to process and impute variable columns.
        """
        print(f" - Imputing {variable_name}")

        # DEBUG: Check for duplicate columns at the start
        duplicates = self.curated_dataset.columns[self.curated_dataset.columns.duplicated()].tolist()
        if duplicates:
            print(f"WARNING: Found duplicate columns in curated_dataset: {set(duplicates)}")
            print(
                f"Total columns: {len(self.curated_dataset.columns)}, Unique: {len(self.curated_dataset.columns.unique())}")
            # Remove duplicates - keeps first occurrence
            self.curated_dataset = self.curated_dataset.loc[:, ~self.curated_dataset.columns.duplicated()]
            print(f"After removing duplicates: {len(self.curated_dataset.columns)} columns")

        df_subset = self.curated_dataset[self.curated_dataset[f"{variable_name}_index"].notna() | self.curated_dataset[f"pcnt_of_{variable_name}_surfaces"].notna()].copy()

        # Part 1a: Get columns for this variable
        variable_columns = [col for col in self.curated_dataset.columns if variable_name in col and "index" not in col and "pcnt" not in col and "test" not in col]

        # Part 1b: Calculate {variable}_index and pcnt_of_{variable}_surfaces according to the dataset
        denominator = 6 * (32 - df_subset['missing_teeth'])
        test_sum = self.count_variable_surfaces(variable_columns)
        test_pcnt = (test_sum / denominator) * 100

        # Part 1c: Ensure proper number representation and type conversion, and place these test columns
        test_sum = test_sum.apply(lambda x: round(x, 2) if pd.notna(x) else x).astype(float)
        test_pcnt = test_pcnt.apply(lambda x: round(x, 2) if pd.notna(x) else x).astype(float)
        df_subset[f"{variable_name}_index"] = df_subset[f"{variable_name}_index"].astype(float)
        df_subset[f"pcnt_of_{variable_name}_surfaces"] = df_subset[f"pcnt_of_{variable_name}_surfaces"].astype(float)

        index_bleeding_surfaces_loc = df_subset.columns.get_loc(f'pcnt_of_{variable_name}_surfaces')
        df_subset.insert(index_bleeding_surfaces_loc + 1, f"test_{variable_name}_index", test_pcnt)
        df_subset.insert(index_bleeding_surfaces_loc + 2, f"test_pcnt_of_{variable_name}_surfaces", test_sum)

        # Part 1d: Compare values and mark where the test values == the reported index values
        index_match = np.isclose(df_subset[f"{variable_name}_index"], df_subset[f"test_{variable_name}_index"], equal_nan=True)
        pcnt_match = np.isclose(df_subset[f"pcnt_of_{variable_name}_surfaces"], df_subset[f"test_pcnt_of_{variable_name}_surfaces"],equal_nan=True)

        index_mismatch = (~index_match).astype(int)
        pcnt_mismatch = (~pcnt_match).astype(int)

        test_pcnt_loc = df_subset.columns.get_loc(f"test_pcnt_of_{variable_name}_surfaces")
        df_subset.insert(test_pcnt_loc + 1, f"mismatch_{variable_name}_index", index_mismatch)
        df_subset.insert(test_pcnt_loc + 2, f"mismatch_pcnt_of_{variable_name}_surfaces", pcnt_mismatch)

        # Part 1e: Compare and impute
        if variable_name == 'bleeding':
            variables_to_impute = ['suppuration']
        else:
            variables_to_impute = []

        # Case 1: Matched. Impute Suppuration and Plaque on these rows
        matched_index_column = df_subset[(df_subset[f"mismatch_{variable_name}_index"] == 0) & (df_subset[f"mismatch_pcnt_of_{variable_name}_surfaces"] == 0)]
        for variable in variables_to_impute:
            df_subset = self.impute_variable_zeros(df_subset, matched_index_column, variable)

        # Case 2: Impute the variable columns with 0
        matched_with_zero_index = matched_index_column[matched_index_column[f"{variable_name}_index"] == 0]
        df_subset = self.impute_variable_zeros(df_subset, matched_with_zero_index, variable_name)

        # Case 3: Mismatch on "pcnt_of_bleeding_surfaces"
        missing_index_column = df_subset[(df_subset[f"mismatch_{variable_name}_index"] == 0) & (df_subset[f"mismatch_pcnt_of_{variable_name}_surfaces"] == 1)]

        # Case 4: Mismatch on "bleeding_index"
        missing_surfaces_column = df_subset[(df_subset[f"mismatch_{variable_name}_index"] == 1) & (df_subset[f"mismatch_pcnt_of_{variable_name}_surfaces"] == 0)]
        df_subset.loc[missing_surfaces_column.index, f"{variable_name}_index"] = df_subset.loc[missing_surfaces_column.index, f"test_{variable_name}_index"]

        # Case 5: Completely mismatch rows. Split into further cases
        totally_missing_rows = df_subset[(df_subset[f"mismatch_{variable_name}_index"] == 1) & (df_subset[f"mismatch_pcnt_of_{variable_name}_surfaces"] == 1)]

        # Case 5A: Both test columns are 0, but original columns are not 0. Use index df. Impute
        test_zero_original_nonzero = totally_missing_rows[
            (totally_missing_rows[f"test_{variable_name}_index"] == 0) &
            (totally_missing_rows[f"test_pcnt_of_{variable_name}_surfaces"] == 0) &
            (totally_missing_rows[f"{variable_name}_index"] != 0) &
            (totally_missing_rows[f"pcnt_of_{variable_name}_surfaces"] != 0)
            ]
        for variable in variables_to_impute:
            df_subset = self.impute_variable_zeros(df_subset, test_zero_original_nonzero, variable)

        # Case 5B: Both test columns are 0, but original columns are not 0. Use index df. Impute
        original_zero_test_nonzero = totally_missing_rows[
            (totally_missing_rows[f"{variable_name}_index"] == 0) &
            (totally_missing_rows[f"pcnt_of_{variable_name}_surfaces"] == 0) &
            (totally_missing_rows[f"test_{variable_name}_index"] != 0) &
            (totally_missing_rows[f"test_pcnt_of_{variable_name}_surfaces"] != 0)
            ]
        df_subset.loc[original_zero_test_nonzero.index, f"pcnt_of_{variable_name}_surfaces"] = df_subset.loc[original_zero_test_nonzero.index, f"pcnt_of_{variable_name}_surfaces"]
        df_subset.loc[original_zero_test_nonzero.index, f"{variable_name}_index"] = df_subset.loc[original_zero_test_nonzero.index, f"test_{variable_name}_index"]
        for variable in variables_to_impute:
            df_subset = self.impute_variable_zeros(df_subset, original_zero_test_nonzero, variable)

        # Dataset 5C: The remaining rows (everything else)
        mask_dataset1 = totally_missing_rows.index.isin(test_zero_original_nonzero.index)
        mask_dataset2 = totally_missing_rows.index.isin(original_zero_test_nonzero.index)
        remaining = totally_missing_rows[~(mask_dataset1 | mask_dataset2)]
        df_subset.loc[remaining.index, f"pcnt_of_{variable_name}_surfaces"] = df_subset.loc[remaining.index, f"pcnt_of_{variable_name}_surfaces"]
        df_subset.loc[remaining.index, f"{variable_name}_index"] = df_subset.loc[remaining.index, f"test_{variable_name}_index"]
        for variable in variables_to_impute:
            df_subset = self.impute_variable_zeros(df_subset, remaining, variable)

        df_subset.drop(columns=[f'test_{variable_name}_index', f'test_pcnt_of_{variable_name}_surfaces', f'mismatch_{variable_name}_index', f'mismatch_pcnt_of_{variable_name}_surfaces'], inplace=True)

        self.curated_dataset.update(df_subset)
        return self.curated_dataset

    def count_variable_surfaces(self, variable_columns):
        """
        Count total number of surfaces with a specific variable condition.
        """
        df_numeric = self.curated_dataset[variable_columns].apply(pd.to_numeric, errors='coerce')
        surface_count = ((df_numeric.notna()) & (df_numeric > 0)).sum(axis=1)

        return surface_count

    def impute_variable_zeros(self, df_subset, matched_rows, variable_name):
        """
        For matched rows where variable_index and pcnt are 0, fill all variable columns with 0
        if they are all NA or 0. Warns about problematic rows.

        Assumes: All rows in matched_rows already have variable_index=0 and pcnt_of_variable_surfaces=0
        """
        # Part 1: If the variable is not in the variable_list, skip it
        if variable_name not in self.variable_list:
            return df_subset

        # Part 2: Get variable columns (excluding index and pcnt)
        variable_cols = [col for col in df_subset.columns if variable_name in col and "index" not in col and "pcnt" not in col and "test" not in col and "mismatch" not in col]

        # Part 3: Get column names
        index_col = f"{variable_name}_index"
        surface_col = f"pcnt_of_{variable_name}_surfaces"

        # Part 4: Filter matched_rows to only include rows where index_col and surface_col are 0.0
        zero_mask = ((df_subset.loc[matched_rows.index, index_col] == 0.0) & (df_subset.loc[matched_rows.index, surface_col] == 0.0))
        rows_with_zero = matched_rows[zero_mask]

        if len(rows_with_zero) == 0:
            return df_subset

        # Part 5: Convert variable columns to numeric
        variable_numeric = df_subset.loc[rows_with_zero.index, variable_cols].apply(pd.to_numeric, errors='coerce')

        # Part 6: Check if all values in variable columns are NA or 0
        is_na = variable_numeric.isna()
        is_zero = (variable_numeric.fillna(0) == 0)
        all_na_or_zero = (is_na | is_zero).all(axis=1)

        # Part 7: Find problematic rows (not all NA or 0)
        problematic_rows = rows_with_zero[~all_na_or_zero]
        if len(problematic_rows) > 0:
            print(f"Warning: {len(problematic_rows)} rows have {variable_name}_index=0 but non-zero/non-NA values:")
            print(problematic_rows[['research_id', 'exam_date'] + variable_cols])

        # Part 8: Fill variable columns with 0 for valid rows (not problematic)
        valid_rows = rows_with_zero[all_na_or_zero]
        df_subset.loc[valid_rows.index, variable_cols] = 0
        self.curated_dataset.loc[valid_rows.index, variable_cols] = 0

        print(f" - Filled {len(valid_rows)} rows with 0 for {variable_name} columns")

        return df_subset

    ### ----- Imputing Values ----- ###

    def fill_gaps_in_columns(self):
        """
        Fill in the gaps for: 'missing_teeth', 't18_missing_status', ... , 't38_missing_status'
        """
        # Part 1: Missing teeth
        self.fill_gaps_in_series("missing_teeth")

    def fill_gaps_in_series(self, column_name):
        """
        Fill the gaps in a series, i.e. [NaN, 5, NaN, 5, 6, NaN] -> [NaN, 5, 5, 5, 6, NaN]
        """
        print(f"\n ===== Imputing Gaps In Series For '{column_name}' ===== \n")
        # Part 1: Get Dataset
        df = self.curated_dataset

        # Part 2: Wrapper Function
        def fill_group(group):

            # Part 2a: Get the column and it's series
            series = group[column_name].copy()

            # Part 2b: Get non-NaN values and their positions
            non_nan_mask = series.notna()
            non_nan_positions = series.index[non_nan_mask].tolist()
            non_nan_values = series[non_nan_mask].tolist()

            # Part 2c: If theres only 1 value, then skip cause an interval is not possible
            if len(non_nan_values) < 2:
                return group

            # Part 2d: For each unique value, find all its occurrences in the series
            unique_values = list(set(non_nan_values))

            for value in unique_values:
                # Part 2d.1: Find all positions where this value occurs
                value_positions = [pos for pos, val in zip(non_nan_positions, non_nan_values) if val == value]

                if len(value_positions) >= 2:  # Part 2d.2: Fill between first and last occurrence of this value
                    start_pos = min(value_positions)
                    end_pos = max(value_positions)

                    for pos in range(start_pos, end_pos + 1):  # Part 2d.3: Fill all NaN values between start and end positions
                        if pos in series.index and pd.isna(series.loc[pos]):
                            series.loc[pos] = value

            # Part 3: Final update
            group[column_name] = series
            return group

        # Part 4: Apply the function to each group
        df_final = df.groupby("research_id").apply(fill_group).reset_index(drop=True)

        self.curated_dataset = df_final
        return df_final