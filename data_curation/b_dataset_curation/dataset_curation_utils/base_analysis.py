import pandas as pd

from utils.tooth_ordering_logic import generate_teeth_order


class BaseAnalysis:
    """
    A class to help with the analysis of the raw dataset (removal of rows, checking conditions, etc.)
    """
    def __init__(self, curated_dataset):

        ## ----- Class Settings ----- ##
        self.curated_dataset = curated_dataset

        ## ----- Tooth Order ----- ##
        tooth_order = generate_teeth_order()
        self.q1_teeth = tooth_order['upper_right']
        self.q2_teeth = tooth_order['upper_left']
        self.q3_teeth = tooth_order['lower_right']
        self.q4_teeth = tooth_order['lower_left']
        self.maxillary_teeth = tooth_order['maxillary']
        self.mandibular_teeth = tooth_order['mandibular']
        self.tooth_order = tooth_order['complete']

        ## ----- Chart General Columns ----- ##
        self.missing_status_cols = [col for col in self.curated_dataset.columns if "missing_status" in col]
        self.general_sequence_cols = [col for col in self.curated_dataset.columns if "general_sequence" in col]
        self.tooth_status_cols = [col for col in self.curated_dataset.columns if "tooth_status" in col]
        self.restore_status_cols = [col for col in self.curated_dataset.columns if "restore_status" in col]
        self.position_cols = [col for col in self.curated_dataset.columns if any(term in col for term in ['D_contact', 'M_contact', 'D_drifted', 'M_drifted', 'tilted_counterclockwise', 'rotated_counterclockwise', 'malaligned', 'primary_tooth', 'unerupted', 'partial_erupted', 'submerged'])]

        ## ----- Chart Restore & Endo Columns ----- ##
        self.restore_sequence_cols = [col for col in self.curated_dataset.columns if "restore_sequence" in col]
        self.filling_cols = [col for col in self.curated_dataset.columns if "filling" in col]
        self.restorative_work_cols = [col for col in self.curated_dataset.columns if "restorative_work" in col]
        self.chart_endo_cols = [col for col in self.curated_dataset.columns if "chart_endo" in col]

        ## ----- Tooth Variable Columns ----- ##
        self.bleeding_cols = [col for col in self.curated_dataset.columns if "bleeding" in col and col not in ['pcnt_of_bleeding_surfaces', 'bleeding_index']]  # 0 or 1
        self.furcation_cols = [col for col in self.curated_dataset.columns if "furcation" in col]  # 'not_available', 0, 1, 2, 3
        self.mag_cols = [col for col in self.curated_dataset.columns if "mag" in col]  # 0 or 1
        self.mobility_cols = [col for col in self.curated_dataset.columns if "mobility" in col]  # 0, 0.5, 1, 1.5, 2, 2.5, 3
        self.plaque_cols = [col for col in self.curated_dataset.columns if "plaque" in col and col not in ['pcnt_of_plaque_surfaces', 'plaque_index']]  # pd.NA or not pd.NA
        self.pockets_cols = [col for col in self.curated_dataset.columns if "pocket" in col]  # 'missing', 0, 1, ..., 15
        self.recessions_cols = [col for col in self.curated_dataset.columns if "recession" in col]  # 'missing', -6, -5, ..., 13, 15,
        self.suppuration_cols = [col for col in self.curated_dataset.columns if "suppuration" in col and col not in ['pcnt_of_suppuration_surfaces', 'suppuration_index']]  # 0 or 1

        ## ----- Tooth Note Columns ----- ##
        self.general_note_cols = [col for col in self.curated_dataset.columns if "general_notes" in col] # pd.NA or not pd.NA
        self.restore_note_cols = [col for col in self.curated_dataset.columns if "restore_notes" in col] # pd.NA or not pd.NA
        self.endo_note_cols = [col for col in self.curated_dataset.columns if "endodontic_notes" in col] # pd.NA or not pd.NA
        self.notes_cols = [col for col in self.curated_dataset.columns if "all_notes" in col]  # pd.NA or not pd.NA

    ### ----- Summation Columns ----- ###

    def add_sum_columns(self, tooth_number=None):
        """
        The method is to place four new columns called:
        - sum_variables (tells you how many cells in this row have some value on variable columns recorded)
        - sum_restore (tells you how many cells in this row have some value on restore columns recorded)
        - sum_tooth_missing (tells you how many cells in this row have 'missing' in the "missing_status" columns)
        - sum_conditions (tells you how many cells in this row have a condition i.e. tilted, rotated, etc.)

        Args: tooth_number: Optional int or str. If provided, only count columns for that tooth.
        """
        # Part 1: Sum of variables
        self.add_sum_variable_col(tooth_number)

        # Part 2: Sum of restore
        self.add_sum_restore_col(tooth_number)

        # Part 3: Add tooth missing sums
        self.add_sum_missing_col(tooth_number)

        # Part 4: Add tooth condition sums
        self.add_sum_condition_col(tooth_number)

    def add_sum_variable_col(self, tooth_number=None):
        """
        Add a 'sum' column that counts variables columns.
        """
        df = self.curated_dataset.copy()

        # Part 1: Organizing Variables Types
        zero_or_one_cols = self.bleeding_cols + self.mag_cols + self.suppuration_cols
        greater_than_zero_cols = self.furcation_cols + self.mobility_cols + self.pockets_cols + self.plaque_cols
        non_na_cols_and_not_zero = self.recessions_cols

        # Part 1a: Filter columns by tooth number if specified
        if tooth_number is not None:
            tooth_prefix = f't{tooth_number}_'
            zero_or_one_cols = [col for col in zero_or_one_cols if col.startswith(tooth_prefix)]
            greater_than_zero_cols = [col for col in greater_than_zero_cols if col.startswith(tooth_prefix)]
            non_na_cols_and_not_zero = [col for col in non_na_cols_and_not_zero if col.startswith(tooth_prefix)]

        # Part 2: Initialize vector
        sum_values = 0

        # Part 3a: Count columns that equal 1
        filtered_df = df[zero_or_one_cols].replace(['missing', 'not_available'], pd.NA)
        numeric_df = filtered_df.apply(pd.to_numeric, errors='coerce')
        sum_values += (numeric_df == 1).sum(axis=1)

        # Part 3b: Count columns that are greater than 0
        filtered_df = df[greater_than_zero_cols].replace(['missing', 'not_available'], pd.NA)
        numeric_df = filtered_df.apply(pd.to_numeric, errors='coerce')
        sum_values += (numeric_df > 0).sum(axis=1)

        # Part 3c: Count non-null recession values
        non_na_cols_and_not_zero_mask = df[non_na_cols_and_not_zero].notna()
        non_na_cols_and_not_zero_mask = non_na_cols_and_not_zero_mask & (df[non_na_cols_and_not_zero] != 'missing')
        non_na_cols_and_not_zero_mask = non_na_cols_and_not_zero_mask & (df[non_na_cols_and_not_zero] != 0)
        non_na_cols_and_not_zero_mask = non_na_cols_and_not_zero_mask & (df[non_na_cols_and_not_zero] != '0')
        sum_values += non_na_cols_and_not_zero_mask.sum(axis=1)

        # Part 4: Place this sum value
        col_name = f'sum_variables_t{tooth_number}' if tooth_number else 'sum_variables'
        index_to_place = df.columns.get_loc('t18_missing_status')
        df.insert(index_to_place, col_name, sum_values)
        df[col_name] = df[col_name].astype('Int64')

        self.curated_dataset = df
        return df

    def add_sum_restore_col(self, tooth_number=None):
        """
        Add a 'sum' column that counts various chart_restore columns.
        """
        df = self.curated_dataset.copy()
        filling_cols = self.filling_cols
        tooth_status_and_restore_cols = self.tooth_status_cols + self.restore_status_cols

        # Part 1: Filter columns by tooth number if specified
        if tooth_number is not None:
            tooth_prefix = f't{tooth_number}_'
            filling_cols = [col for col in filling_cols if col.startswith(tooth_prefix)]
            tooth_status_and_restore_cols = [col for col in tooth_status_and_restore_cols if col.startswith(tooth_prefix)]

        # Part 2: Handle filling columns - convert to numeric and check > 0
        df_filling_numeric = df[filling_cols].apply(pd.to_numeric, errors='coerce')
        filling_mask = (df_filling_numeric.notna()) & (df_filling_numeric > 0)
        sum_fillings = filling_mask.sum(axis=1)

        # Part 3: Handle sequence and restorative_work columns - just check notna
        restorative_work_mask = df[tooth_status_and_restore_cols].notna()
        sum_restore = restorative_work_mask.sum(axis=1)

        # Part 4: Insert both columns
        fillings_col_name = f'sum_fillings_t{tooth_number}' if tooth_number else 'sum_fillings'
        restore_col_name = f'sum_restore_t{tooth_number}' if tooth_number else 'sum_restore'

        index_to_place = df.columns.get_loc('t18_missing_status')

        df.insert(index_to_place, fillings_col_name, sum_fillings)
        df.insert(index_to_place + 1, restore_col_name, sum_restore)

        df[fillings_col_name] = df[fillings_col_name].astype('Int64')
        df[restore_col_name] = df[restore_col_name].astype('Int64')

        self.curated_dataset = df
        return df

    def add_sum_missing_col(self, tooth_number=None):
        """
        Add a 'sum_missing' column that counts missing_status columns.
        """
        df = self.curated_dataset.copy()
        missing_status_cols = self.missing_status_cols

        # Part 1: Filter columns by tooth number if specified
        if tooth_number is not None:
            tooth_prefix = f't{tooth_number}_'
            missing_status_cols = [col for col in missing_status_cols if col.startswith(tooth_prefix)]

        # Part 2: Count missing per row
        missing_cols_mask = df[missing_status_cols].notna()
        sum_missing_values = missing_cols_mask.sum(axis=1)

        # Part 3: Insert both columns
        missing__col_name = f'sum_missing_t{tooth_number}' if tooth_number else 'sum_missing'

        if "missing_teeth" in df.columns and tooth_number is None:
            if missing__col_name in df.columns:
                df[missing__col_name] = sum_missing_values
            else:
                index_to_place = df.columns.get_loc('missing_teeth')
                df.insert(index_to_place, missing__col_name, sum_missing_values)
        else:
            if missing__col_name in df.columns:
                df[missing__col_name] = sum_missing_values
            else:
                index_to_place = df.columns.get_loc('t18_missing_status')
                df.insert(index_to_place, missing__col_name, sum_missing_values)

        df[missing__col_name] = df[missing__col_name].astype('Int64')

        self.curated_dataset = df
        return df

    def add_sum_condition_col(self, tooth_number=None):
        """
        Add 'sum_condition_any' and 'sum_condition_greater_than_one' columns.
        """
        df = self.curated_dataset.copy()
        position_cols = self.position_cols

        # Filter columns by tooth number if specified
        if tooth_number is not None:
            tooth_prefix = f't{tooth_number}_'
            position_cols = [col for col in position_cols if col.startswith(tooth_prefix)]

        # Part 2: Convert to numeric and calculate sums
        df_numeric = df[position_cols].apply(pd.to_numeric, errors='coerce')
        sum_condition_values_any = (df_numeric.notna()).sum(axis=1)
        sum_condition_values_sum = ((df_numeric.notna()) & (df_numeric > 0)).sum(axis=1)

        # Part 3: Insert columns after sum_missing
        any_col_name = f'sum_condition_any_t{tooth_number}' if tooth_number else 'sum_condition_any'
        greater_col_name = f'sum_condition_greater_than_one_t{tooth_number}' if tooth_number else 'sum_condition_greater_than_one'

        index_to_place = df.columns.get_loc('t18_missing_status')

        df.insert(index_to_place, any_col_name, sum_condition_values_any)
        df.insert(index_to_place + 1, greater_col_name, sum_condition_values_sum)

        df[any_col_name] = df[any_col_name].astype('Int64')
        df[greater_col_name] = df[greater_col_name].astype('Int64')

        self.curated_dataset = df
        return df

    def remove_sum_columns(self):
        """
        Remove all columns containing 'sum' in their name
        """
        cols_to_remove = [col for col in self.curated_dataset.columns if "sum" in col]
        self.curated_dataset = self.curated_dataset.drop(columns=cols_to_remove)
        return self.curated_dataset

    def move_sum_columns_to_front(self):
        """
        Move sum columns to position after exam_id column.
        """
        df = self.curated_dataset.copy()

        # Part 1: Move sum_missing
        missing_teeth_index = df.columns.get_loc('missing_teeth') + 1

        sum_missing_col = df['sum_missing']
        df = df.drop(columns=['sum_missing'])
        df.insert(missing_teeth_index, 'sum_missing', sum_missing_col)

        # Part 2: Other sum columns
        sum_columns = ['sum_variables', 'sum_fillings', 'sum_restore', 'sum_condition_any', 'sum_condition_greater_than_one']
        exam_id_index = df.columns.get_loc('exam_id') + 1

        remaining_cols = [col for col in df.columns if col not in sum_columns]
        new_column_order = list(remaining_cols[:exam_id_index]) + sum_columns + list(remaining_cols[exam_id_index:])

        df = df[new_column_order]

        self.curated_dataset = df
        return df

    ### ----- Others ----- ###

    def find_decreasing_missing_pattern(self, variable):
        """
        Find research_ids where sum_missing shows a decreasing pattern (e.g., 1, 3, 3, 0, 0)
        """
        df_subset = self.curated_dataset[self.curated_dataset["exam_date"].notna()]

        # Sort by research_id and exam_date to ensure correct order
        df_sorted = df_subset.sort_values(['research_id', 'exam_date'])

        # Group by research_id and check for decreasing patterns
        def has_decrease(group):
            """
            Check if there's any instance where a value decreases compared to previous value
            """
            missing_values = group[variable].values
            for i in range(1, len(missing_values)):
                if pd.notna(missing_values[i]) and pd.notna(missing_values[i - 1]):
                    if missing_values[i] < missing_values[i - 1]:
                        return True
            return False

        # Find research_ids with decreasing pattern
        research_ids_with_decrease = df_sorted.groupby('research_id').filter(has_decrease)['research_id'].unique()

        # Get subset of all rows for these research_ids
        df_decreasing_subset = df_subset[df_subset['research_id'].isin(research_ids_with_decrease)]

        print(f" - Found {len(research_ids_with_decrease)} research_ids with decreasing sum_missing pattern")
        print(f"   Total rows: {len(df_decreasing_subset)}")

        return df_decreasing_subset