from typing import Union
import pandas as pd

from data_curation.b_dataset_curation.dataset_curation_utils.base_analysis import BaseAnalysis

class RowRemover(BaseAnalysis):
    """
    A class to remove unneeded rows.
    """
    def __init__(self, curated_dataset):
        super().__init__(curated_dataset)

    def remove_unneeded_rows(self):
        """
        Function to remove the following type of rows:

        - Rows that are completely empty
        - Rows that only have fillings information (so an exam where the dentist only did fillings)
        - Rows that only have condition column information, and those are all 0 (mainly enrollment columns)
        - ResearchIDs that have no variable information
        """
        # Part 1: Cumulative Sum On Fillings
        self.forward_fill_variable("fillings")

        # # Part 2: Add "sum_" columns to the dataframe so easier analysis
        # self.add_sum_columns()
        #
        # # Part 3: Analyze and remove rows on a case by case basis
        # self.analyze_and_remove_rows()

        # Part 4: Forward fill missing status
        self.forward_fill_missing_status()

        # # Part 5: Remove sum columns
        # self.remove_sum_columns()

        return self.curated_dataset

    ### ----- Cumulative Sum ----- ###

    def forward_fill_variable(self, variable):
        """
        Forward fill for a variable across all research_ids
        """
        df = self.curated_dataset.copy()

        # Part 1: Get all columns containing the variable name
        all_cols = [col for col in df.columns if str(variable) in col]

        # Part 2: Find all research_ids that have at least 1 cell that is not 0.0 or pd.NA
        df_numeric = df[all_cols].apply(pd.to_numeric, errors='coerce')
        has_data_mask = (df_numeric.notna()) & (df_numeric > 0)
        has_data_per_row = has_data_mask.any(axis=1)
        research_ids_with_data = df.loc[has_data_per_row, 'research_id'].unique()

        # Part 3: Get subset with only these research_ids
        mask = df['research_id'].isin(research_ids_with_data)

        # Part 4: Forward fill for each column, grouped by research_id
        for col in all_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

            # Part 4a: Apply forward fill only to rows matching the mask
            if mask.any():
                filled_values = df.loc[mask].groupby('research_id')[col].ffill()
                df.loc[mask, col] = filled_values.values

        self.curated_dataset = df
        return df

    ### ----- Analyze And Remove Rows On A Case By Case Basis ----- ###

    def analyze_and_remove_rows(self):
        """
        Find rows with certain conditions and remove them. These cases are:

        - Case 1: Row is completely empty (sum_variables=0, sum_fillings=0, sum_restore=0, sum_missing=0, sum_condition_greater_than_one=0, sum_condition_any=0)
        - Case 2: Rows that only have fillings (sum_variables=0, sum_fillings>0, sum_restore=0, sum_missing=0, sum_condition_greater_than_one=0, sum_condition_any=0)
        - Case 3: ResearchIDs that have no variable information
        - Case 4: Rows that only have condition information, but they are all 0 (so no new information)

        """
        initial_dataset_length = len(self.curated_dataset)

        # Case 1: Row is completely empty
        self.analyze_completely_empty_rows()

        # Case 2: Row only has filling information
        self.analyze_filling_only_rows()

        # Case 3: ResearchID has no record of recorded variables
        self.analyze_research_ids_with_no_variables()

        # Case 4: Rows only has condition information but they are all 0
        self.analyze_enrollment_and_only_zero_condition_rows()

        print(f' - Number of rows removed: {initial_dataset_length - len(self.curated_dataset)} rows')
        print(f' - Number of current rows: {len(self.curated_dataset)} rows')

    ## ----- Case 1 ----- ##

    def analyze_completely_empty_rows(self):
        """
        Find rows with sum_variables=0, sum_fillings=0, sum_restore=0, sum_missing=0, sum_condition_greater_than_one=0, sum_condition_any=0.
        This signals rows have absolutely no information.
        """
        df_subset = self.curated_dataset[self.curated_dataset["exam_date"].notna()]

        # Part 1: Get subset where rows have no information and remove them
        df_subset_no_info_rows = self.mask_dataframe(df_subset, 0, 0, 0, 0, 0, 0)
        self.curated_dataset = self.curated_dataset[~self.curated_dataset.index.isin(df_subset_no_info_rows.index)].reset_index(drop=True)

        # Part 2: Report
        print(f" - Removed {len(df_subset_no_info_rows)} completely empty rows (everything in the row is Na)")
        return self.curated_dataset

    ## ----- Case 2 ----- ##

    def analyze_filling_only_rows(self):
        """
        Find rows with sum_variables=0, sum_fillings>0, sum_restore=0, sum_missing=0, sum_condition_greater_than_one=0, sum_condition_any=0.
        This signals rows that only has fillings.
        """
        df_subset = self.curated_dataset[self.curated_dataset["exam_date"].notna()]

        # Part 1: Get subset where rows have no information except for fillings
        df_subset_only_fillings_rows = self.mask_dataframe(df_subset, 0, '>0', 0, 0, 0, 0)
        self.curated_dataset = self.curated_dataset[~self.curated_dataset.index.isin(df_subset_only_fillings_rows.index)].reset_index(drop=True)

        # Part 2: Report
        print(f" - Removed {len(df_subset_only_fillings_rows)} filling only rows (all columns except for fillings are Na)")
        return self.curated_dataset

    ## ----- Case 3 ----- ##

    def analyze_research_ids_with_no_variables(self):
        """
        Find research_ids where for every row of theirs, sum_variables=0. This signals research_ids that have no variables.
        """
        df_subset = self.curated_dataset[self.curated_dataset["exam_date"].notna()]

        # Part 1: Group by research_id and check if ALL rows have sum_variables == 0
        research_ids_no_variables = df_subset.groupby('research_id')['sum_variables'].apply(lambda x: (x == 0).all())
        research_ids_no_variables = research_ids_no_variables[research_ids_no_variables].index.tolist()
        self.curated_dataset = self.curated_dataset[~self.curated_dataset['research_id'].isin(research_ids_no_variables)].reset_index(drop=True)

        # Part 2: Report
        df_no_variables_subset = df_subset[df_subset['research_id'].isin(research_ids_no_variables)]
        print(f" - Removed {len(df_no_variables_subset)} total rows. This removed {len(research_ids_no_variables)} research_ids")
        return self.curated_dataset

    ## ----- Case 4 ----- ##

    def analyze_enrollment_and_only_zero_condition_rows(self):
        """
        Find rows with sum_variables=0, sum_fillings=0, sum_restore=0, sum_missing=0, sum_condition_greater_than_one=0, sum_condition_any=224.
        Find rows with no information and reported that all condition columns are 0 (basically a no information row)

        - The ones that are first in a patient's record are enrollment
        """
        df_subset = self.curated_dataset[self.curated_dataset["exam_date"].notna()]

        # Part 1: Subset rows matching the criteria
        df_subset_no_variables_subset = self.mask_dataframe(df_subset, 0, 0, 0, 0, 0, 224)

        # Part 2: Find first exam for each research_id
        first_exam_rows = self.curated_dataset.sort_values(['research_id', 'exam_date']).groupby('research_id').head(1)
        first_exam_row_indices = first_exam_rows.index

        # Part 3: Filter out rows that are first exams
        rows_to_remove = df_subset_no_variables_subset[~df_subset_no_variables_subset.index.isin(first_exam_row_indices)]
        rows_kept_first_exams = df_subset_no_variables_subset[df_subset_no_variables_subset.index.isin(first_exam_row_indices)]

        # Part 4: Remove both enrollment rows (non-first exams) and first-exam enrollment rows
        all_rows_to_remove = pd.concat([rows_to_remove, rows_kept_first_exams])
        self.curated_dataset = self.curated_dataset[~self.curated_dataset.index.isin(all_rows_to_remove.index)].reset_index(drop=True)

        # Part 5: Report
        print(f" - Removed {len(rows_to_remove)} with no information and all conditional/position columns are 0")
        print(f" - Removed {len(rows_kept_first_exams)} enrollment rows (first exams)")

        return self.curated_dataset

    ### ----- Forward Fill 'missing_status' Columns ----- ###

    def forward_fill_missing_status(self):
        """
        Forward fill missing_status columns within each research_id group
        """
        # Part 1: Get all missing_status columns
        missing_status_cols = [col for col in self.curated_dataset.columns if "missing_status" in col]
        self.curated_dataset = self.curated_dataset.sort_values(['research_id', 'exam_date'])

        # Part 2: Forward fill each missing_status column grouped by research_id
        for col in missing_status_cols:
            self.curated_dataset[col] = self.curated_dataset.groupby('research_id')[col].ffill()

        # Part 3: Update the sum_missing columns
        self.add_sum_missing_col()

        return self.curated_dataset

    @staticmethod
    def mask_dataframe(df,
                       sum_variables: Union[str, int, None] = '>0',
                       sum_fillings: Union[str, int, None] = '>0',
                       sum_restore: Union[str, int, None] = '>0',
                       sum_missing: Union[str, int, None] = '>0',
                       sum_condition_greater_than_one: Union[str, int, None] = '>0',
                       sum_condition_any: Union[str, int, None] = '>0'):
        """
        Helper function to return the filtered dataframe based on provided conditions.
        Parameters can be: '>0' (greater than 0, default), 0 (equals 0), or a specific value
        Pass None to ignore a column entirely
        """
        mask = pd.Series(True, index=df.index)

        conditions = {
            'sum_variables': sum_variables,
            'sum_fillings': sum_fillings,
            'sum_restore': sum_restore,
            'sum_missing': sum_missing,
            'sum_condition_greater_than_one': sum_condition_greater_than_one,
            'sum_condition_any': sum_condition_any
        }

        for col_name, condition in conditions.items():
            if condition is None:
                continue
            elif condition == '>0':
                mask &= (df[col_name] > 0)
            else:
                mask &= (df[col_name] == condition)

        return df[mask]
