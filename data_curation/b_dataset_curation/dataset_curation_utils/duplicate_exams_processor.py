import re
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

from utils.constants import EXAM_IDENTIFIERS

warnings.filterwarnings('ignore', category=FutureWarning)

class DuplicateExamsProcessor:
    """
    Vectorized class for checking duplicate exams in dataset.
    """

    def __init__(self, dataset):
        """
        Initialize with a dataset
        """
        self.dataset = dataset.copy()
        self.dataset_original_length = len(self.dataset)
        self.duplicate_dict = self.get_duplicate_exams()

        self.summary = {
            "merged_duplicated_exam_ids_rows": 0,
            "merged_duplicated_exam_ids": 0,
            "merged_potential_duplicate_exams_rows": 0,
            "merged_potential_duplicate_exams": 0
        }

    ### ----- Record which rows have duplicates ----- ###

    def get_duplicate_exams(self):
        """
        Vectorized duplicate detection using groupby operations.
        """
        print(f" - Number of rows in dataset before merging: {self.dataset_original_length}")

        duplicates_dict = {"duplicate_exams": None, "potential_duplicate_exams": None}

        # Part 1: Vectorized duplicate exam_ids detection
        exam_id_counts = self.dataset['exam_id'].value_counts()
        duplicate_exam_ids = exam_id_counts[exam_id_counts > 1].index
        mask = self.dataset['exam_id'].isin(duplicate_exam_ids)
        duplicates_dict["duplicate_exams"] = self.dataset[mask]

        # Part 2: Vectorized research_id + exam_date duplicates
        research_date_counts = self.dataset.groupby(['research_id', 'exam_date']).size()
        duplicate_pairs = research_date_counts[research_date_counts > 1].index
        multi_mask = pd.MultiIndex.from_tuples(duplicate_pairs)
        dataset_index = pd.MultiIndex.from_arrays([self.dataset['research_id'], self.dataset['exam_date']])
        mask = dataset_index.isin(multi_mask)
        duplicates_dict["potential_duplicate_exams"] = self.dataset[mask]

        return duplicates_dict

    ### ----- VECTORIZED: Merge Exams ----- ###

    def merge_duplicate_exams(self):
        """
        Vectorized function to merge exams using groupby operations.
        """
        if self.duplicate_dict["duplicate_exams"] is not None:
            print("\n ===== Merging On Duplicate Exams ===== \n")
            self.merge_duplicated_exam_ids()

        if self.duplicate_dict["potential_duplicate_exams"] is not None:
            print("\n ===== Merging On Potential Duplicate Exams ===== \n")
            self.merge_potential_duplicated_exam_ids()

        self.dataset = self.dataset.sort_values(['research_id', 'exam_date']).reset_index(drop=True)
        self.dataset["exam_date"] = pd.to_datetime(self.dataset["exam_date"], errors="coerce")

        self.print_summary()
        return self.dataset

    def merge_duplicated_exam_ids(self):
        """
        Merging rows with duplicate exam_ids.
        """
        # Part 1: Get all the duplicate exams and group
        duplicate_df = self.duplicate_dict["duplicate_exams"]
        grouped = duplicate_df.groupby('exam_id')

        # Part 2: Date consistency check
        date_consistency = grouped['exam_date'].nunique()
        single_date_exam_ids = date_consistency[date_consistency == 1].index

        # Part 3a: Process all single-date duplicates at once
        single_date_mask = duplicate_df['exam_id'].isin(single_date_exam_ids)
        single_date_duplicates = duplicate_df[single_date_mask]

        # Part 3b: Vectorized merging
        merged_rows = self.merge_by_group(single_date_duplicates,['exam_id'])

        # Part 3c: Batch update dataset
        exam_ids_to_remove = single_date_duplicates['exam_id'].unique()
        mask_to_remove = self.dataset['exam_id'].isin(exam_ids_to_remove)
        self.dataset = pd.concat([self.dataset[~mask_to_remove], merged_rows], ignore_index=True)

        # Part 4: Update summary
        self.summary["merged_duplicated_exam_ids_rows"] += len(single_date_duplicates)
        self.summary["merged_duplicated_exam_ids"] += len(single_date_exam_ids)

        print(f"Merged {len(single_date_exam_ids)} duplicate exam_ids")

    def merge_potential_duplicated_exam_ids(self):
        """
        Merging rows with the same reserach_id and exam_date but different exam_id.
        """
        # Part 1: Get all potential duplicate exams and merge by group
        potential_df = self.duplicate_dict["potential_duplicate_exams"]
        merged_rows = self.merge_by_group(potential_df,['research_id', 'exam_date'])

        # Part 2: Create mask for rows to remove
        pairs_to_remove = potential_df[['research_id', 'exam_date']].drop_duplicates()

        # Part 3:
        dataset_with_flag = self.dataset.merge(pairs_to_remove.assign(_to_remove=True), on=['research_id', 'exam_date'], how='left')
        self.dataset = pd.concat([dataset_with_flag[dataset_with_flag['_to_remove'].isna()].drop('_to_remove', axis=1), merged_rows], ignore_index=True)

        # Update summary
        num_groups = len(pairs_to_remove)
        self.summary["merged_potential_duplicate_exams_rows"] += len(potential_df)
        self.summary["merged_potential_duplicate_exams"] += num_groups

        print(f"Merged {num_groups} potential duplicate exam groups")

    def merge_by_group(self, df, group_cols):
        """
        Merging of rows grouped by specified columns.
        """
        grouped = df.groupby(group_cols, dropna=False)
        merged_rows = []

        for group_key, group_data in grouped:
            merged_row = self.merge_group_vectorized(group_data)
            merged_rows.append(merged_row)

        return pd.DataFrame(merged_rows)

    def merge_group_vectorized(self, group_data):
        """
        Merging of a single group of duplicate rows.
        """
        # Part 1: Clean NA values once for the entire group
        clean_group = self._clean_na_values_vectorized(group_data)
        result_row = pd.Series(index=clean_group.columns, dtype=object)

        # Part 2: Process EXAM_IDENTIFIERS columns
        for col in EXAM_IDENTIFIERS:
            if col in clean_group.columns:
                result_row[col] = self.process_exam_identifier_vectorized(clean_group[col])

        # Part 3: Process chart_restore columns vectorized
        result_row = self.process_chart_restore_vectorized(result_row, clean_group)
        processed_cols = set(EXAM_IDENTIFIERS) | {col for col in clean_group.columns if col.startswith(('has_', 'worked_on_'))}
        remaining_cols = set(clean_group.columns) - processed_cols

        for col in remaining_cols:
            if col in clean_group.columns:
                if any(keyword in col.lower() for keyword in ["recession", "pocket"]):
                    result_row[col] = self.process_recession_vectorized(clean_group[col])
                else:
                    result_row[col] = self.process_regular_column_vectorized(clean_group[col])

        return result_row

    def process_exam_identifier_vectorized(self, series):
        """
        Vectorized processing of exam identifier columns.
        """
        unique_vals = series.dropna().unique()
        if len(unique_vals) == 0:
            return pd.NA
        elif len(unique_vals) == 1:
            return unique_vals[0]

        # Try numeric conversion vectorized
        numeric_vals = pd.to_numeric(unique_vals, errors='coerce')
        if not pd.isna(numeric_vals).any():  # Fix: use pd.isna() instead of .isna()
            return ' || '.join(str(int(x)) for x in sorted(numeric_vals))
        else:
            return ' || '.join(str(x) for x in unique_vals)

    def process_regular_column_vectorized(self, series):
        """
        Processing of regular columns.
        """
        non_na = series.dropna()
        unique_vals = non_na.unique()

        if len(unique_vals) <= 1:
            return unique_vals[0] if len(unique_vals) > 0 else pd.NA

        # Try numeric processing
        numeric_vals = pd.to_numeric(non_na, errors='coerce')
        numeric_vals_clean = numeric_vals[~pd.isna(numeric_vals)]  # Fix: use pd.isna()

        if len(numeric_vals_clean) > 0:
            return str(numeric_vals_clean.max())
        else:
            # Filter and combine non-numeric values
            filtered_vals = [v for v in unique_vals if str(v).strip() not in
                             {'<NA>', 'NaN', 'nan', 'None', 'null', ''} and not pd.isna(v)]
            return ' || '.join(str(v) for v in filtered_vals)

    def process_recession_vectorized(self, series):
        """
        Vectorized processing of recession/pocket columns.
        """
        non_na = series.dropna()

        # Check for "missing" values
        is_missing = non_na.astype(str).str.lower().str.contains('missing', na=False)
        if is_missing.all() and len(non_na) > 0:
            return "missing"

        non_missing = non_na[~is_missing]
        unique_vals = non_missing.unique()

        if len(unique_vals) <= 1:
            return unique_vals[0] if len(unique_vals) > 0 else pd.NA

        # Vectorized numeric processing
        numeric_vals = pd.to_numeric(non_missing, errors='coerce')
        numeric_clean = numeric_vals[~pd.isna(numeric_vals)]

        if len(numeric_clean) > 0:
            # Vectorized positive/negative logic
            pos_vals = numeric_clean[numeric_clean > 0]
            neg_vals = numeric_clean[numeric_clean < 0]

            if len(pos_vals) > 0 and len(neg_vals) == 0:
                return str(pos_vals.max())
            elif len(neg_vals) > 0 and len(pos_vals) == 0:
                return str(neg_vals.min())
            else:
                # Take value with highest absolute value
                abs_vals = np.abs(numeric_clean.values)  # Use .values to get numpy array
                max_abs_idx = np.argmax(abs_vals)
                return str(numeric_clean.iloc[max_abs_idx])  # Use .iloc for positional indexing
        else:
            return ' || '.join(str(v) for v in unique_vals)

    def process_chart_restore_vectorized(self, result_row, clean_group):
        """
        Processing of chart restore columns using pandas operations.
        """
        # Get all has_ and worked_on_ columns at once
        has_cols = [col for col in clean_group.columns if col.startswith('has_')]
        worked_on_cols = [col for col in clean_group.columns if col.startswith('worked_on_')]

        # Vectorized base name extraction
        has_groups = defaultdict(list)
        worked_on_groups = defaultdict(list)

        for col in has_cols:
            base_name = re.sub(r'_\d+$', '', col)
            has_groups[base_name].append(col)

        for col in worked_on_cols:
            base_name = re.sub(r'_\d+$', '', col)
            worked_on_groups[base_name].append(col)

        # Sort columns numerically within each group
        for base_name in has_groups:
            has_groups[base_name].sort(key=lambda x: int(re.search(r'_(\d+)$', x).group(1)))

        for base_name in worked_on_groups:
            worked_on_groups[base_name].sort(key=lambda x: int(re.search(r'_(\d+)$', x).group(1)))

        # Vectorized number collection for worked_on columns
        worked_on_numbers = {}
        for base_name, columns in worked_on_groups.items():
            all_numbers = set()

            # Process all columns at once using pandas operations
            group_subset = clean_group[columns]

            # Flatten all non-null values and convert to numeric
            all_values = group_subset.values.flatten()  # Fix: use .values.flatten()
            all_values = all_values[~pd.isna(all_values)]  # Remove NAs
            numeric_values = pd.to_numeric(all_values, errors='coerce')
            numeric_values = numeric_values[~pd.isna(numeric_values)]  # Remove failed conversions

            all_numbers.update(numeric_values.tolist())
            worked_on_numbers[base_name] = all_numbers

        # Vectorized assignment to result_row
        for base_name, numbers in worked_on_numbers.items():
            if base_name in worked_on_groups:
                columns = worked_on_groups[base_name]
                sorted_numbers = sorted(list(numbers))

                # Assign numbers to columns
                for i, col in enumerate(columns):
                    if i < len(sorted_numbers):
                        result_row[col] = sorted_numbers[i]
                    else:
                        result_row[col] = pd.NA

        # Match worked_on numbers with has_ columns
        for worked_on_base, numbers in worked_on_numbers.items():
            has_base = worked_on_base.replace('worked_on_', 'has_')

            if has_base in has_groups:
                has_columns = has_groups[has_base]

                # Get existing values
                existing_values = set()
                for col in has_columns:
                    if col in result_row.index and not pd.isna(result_row[col]):
                        try:
                            existing_values.add(float(result_row[col]))
                        except:
                            pass

                values_to_add = numbers - existing_values

                # Find available columns and assign values
                for i, col in enumerate(has_columns):
                    if col not in result_row.index or pd.isna(result_row[col]):
                        if i < len(values_to_add):
                            result_row[col] = sorted(list(values_to_add))[i]

        return result_row

    @staticmethod
    def _clean_na_values_vectorized(df):
        """
        Vectorized NA cleaning using pandas string operations.
        """
        df_clean = df.copy()

        # Remove duplicate columns vectorized
        if df_clean.columns.duplicated().any():
            df_clean = df_clean.loc[:, ~df_clean.columns.duplicated()]

        # Vectorized NA pattern matching
        na_patterns = {'nan', 'na', '<na>', 'none', 'null', '', '<NA>', 'NAN', 'NaN'}

        for col in df_clean.columns:
            # Vectorized string comparison
            string_col = df_clean[col].astype(str).str.strip().str.lower()
            is_string_na = string_col.isin(na_patterns)
            is_actual_na = df_clean[col].isna()

            mask = is_actual_na | is_string_na
            df_clean.loc[mask, col] = pd.NA

        return df_clean

    @staticmethod
    def filter_substring_values(values):
        """
        Vectorized substring filtering using pandas operations.
        """
        if len(values) <= 1:
            return values

        # Convert to pandas Series for vectorized operations
        values_series = pd.Series([str(v) for v in values])

        # Vectorized substring checking
        is_substring = pd.Series([False] * len(values))

        for i, val in enumerate(values_series):
            # Check if current value is substring of any other value
            other_values = values_series.drop(i)
            is_substring.iloc[i] = other_values.str.contains(re.escape(val), na=False).any() and not other_values.eq(
                val).any()

        # Return values that are not substrings
        return [values[i] for i in range(len(values)) if not is_substring.iloc[i]]

    ### ----- Summary ----- ###

    def print_summary(self):
        """
        Print a summary of the merge.
        """
        print("\n===== Summary Of Merge =====")

        print("\n --- Summary Of Duplicate Rows --- \n")
        print(f"Merged {self.summary['merged_duplicated_exam_ids_rows']} duplicate rows.")
        print(f"Merged {self.summary['merged_duplicated_exam_ids']} duplicate exam_ids.")

        print("\n --- Summary Of Potential Duplicate Rows --- \n")
        print(f"Merged {self.summary['merged_potential_duplicate_exams_rows']} potential duplicate rows.")
        print(f"Merged {self.summary['merged_potential_duplicate_exams']} exams.")

        print("\n --- Complete Summary --- \n")
        total_rows = (self.summary['merged_duplicated_exam_ids_rows'] +
                      self.summary['merged_potential_duplicate_exams_rows'])
        total_exams = (self.summary['merged_duplicated_exam_ids'] +
                       self.summary['merged_potential_duplicate_exams'])

        print(f"Merged {total_rows} total duplicate rows.")
        print(f"Merged {total_exams} total duplicate exams.")
        print(f"Original Rows: {self.dataset_original_length} -> After Merge: {len(self.dataset)}.")
        print("\n")