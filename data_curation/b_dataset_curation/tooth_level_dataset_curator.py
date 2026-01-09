import re
import numpy as np
import pandas as pd

from data_curation.b_dataset_curation.base_level_dataset_curator import BaseLevelDatasetCurator
from utils.constants import WISDOM_TEETH, DEMOGRAPHIC_COLUMNS
from utils.file_functions import load_csv_dataset
from utils.tooth_ordering_logic import generate_teeth_order, match_quadrant, get_tooth_name, get_teeth_by_furcation


class ToothLevelDatasetCurator(BaseLevelDatasetCurator):
    """
    Class to transform combined_exam_level.csv into a long version combined_tooth_level.csv.
    """
    def __init__(self, variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_exam_level_aggregate_values, index_values, include_restoration_notes):
        super().__init__("tooth_level", variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_exam_level_aggregate_values, index_values, include_restoration_notes)

        ## ----- Datasets ----- ##
        self.combined_exam_level_dataset = self.load_combined_exam_level_dataset()

        ## ----- Shared Variables ----- ##
        self.information = self.get_information()
        self.site_combination = {
            'db': ['db'],
            'b': ['b'],
            'mb': ['mb'],
            'dp_dl': ['dp', 'dl'],
            'p_l': ['p', 'l'],
            'mp_ml': ['mp', 'ml']
        }
        self.surface_combinations = {
            'D': ['D'],
            'B': ['B'],
            'P_L': ['P', 'L'],
            'I_O': ['I', 'O'],
            'M': ['M']
        }

    def load_combined_exam_level_dataset(self):
        """
        Load combined_exam_level.csv dataset.
        """
        combined_exam_level_dataset_filepath = self.combined_folder_path / f"combined_exam_level.csv"
        combined_exam_level_dataset = load_csv_dataset(combined_exam_level_dataset_filepath)
        return combined_exam_level_dataset

    def get_information(self):
        """
        Generate information that will be shared across multiple functions.
        """
        # Part 1: Tooth Order
        tooth_order = generate_teeth_order()["complete"]
        if not self.include_wisdom_teeth:
            for tooth in WISDOM_TEETH:
                tooth_order.remove(tooth)

        # Part 2: Num Of Exams
        num_of_exams = len(self.combined_exam_level_dataset)

        # Part 3: Num Of Teeth
        num_of_teeth = len(tooth_order)

        # Part 4: Columns
        list_of_columns = self.combined_exam_level_dataset.columns.tolist()

        # Part 5: exam_id index
        exam_id_index = list_of_columns.index('exam_id')

        return {
            "tooth_order": tooth_order,
            "num_of_exams": num_of_exams,
            "num_of_teeth": num_of_teeth,
            "list_of_columns": list_of_columns,
            "exam_id_index": exam_id_index,
            "cols_processed": []
        }

    ### ----- Functions For Curation ----- ###

    def curate_tooth_level_dataset(self):
        """
        Function to begin curating the whole tooth level dataset.
        """
        print("\n ===== Begin Curating 'combined_tooth_level.csv' Dataset By Flattening 'combined_exam_level.csv' ===== \n")

        # Create numpy array that will be merged on later
        np_arrays = [self.flatten_demo_information(),  # Step 1: Flatten demographic data
                     self.flatten_exam_information(),  # Step 2: Flatten exam data
                     # self.flatten_exam_metrics_and_index_information(),  # Step 3: Flatten exam metric and index data (except worked_on)
                     self.create_tooth_skeleton(),  # Step 4: Create tooth column skeleton
                     self.flatten_status_information(),  # Step 5: Flatten chart_restore data
                     self.flatten_variable_information()]  # Step 6: Flatten variable data

        # Step 7: Merge
        np_merge = np.hstack(np_arrays)

        # Step 8: Create the df
        self.curated_dataset = pd.DataFrame(columns=self.information["cols_processed"], data=np_merge)

        # Step 9: Create cluster_id columns
        self.create_cluster_id('tooth_level')

        # Step 10: Reorder df to be a timestep dataframe
        self.create_tooth_level_timestep_df()

        # Step 11: Move column notes to the end
        self.move_notes_columns_to_end()

        # Save curated_dataset
        self.save_dataset_to_combined_folder()

        print("\n ===== Successfully Curated 'combined_tooth_level.csv' Dataset ===== \n")

    ### ----- Step 1 ----- ###

    def flatten_demo_information(self):
        """
        Create skeleton for demographic columns and fill them.
        """
        # Part 1: Base information
        list_of_columns = self.information['list_of_columns']
        num_of_teeth = self.information['num_of_teeth']

        # Part 2: Flattening demographic data
        demographic_cols = ["research_id"] + [col for col in DEMOGRAPHIC_COLUMNS if col in list_of_columns]
        demographic_data = self.combined_exam_level_dataset[demographic_cols].values
        np_demographic_data = np.repeat(demographic_data, num_of_teeth, axis=0)

        # Part 3: Record cols
        self.information["cols_processed"] += demographic_cols

        return np_demographic_data

    ### ----- Step 2 ----- ###

    def flatten_exam_information(self):
        """
        Flatten Exam information
        """
        # Part 1: Base information
        list_of_columns = self.information['list_of_columns']
        num_of_teeth = self.information['num_of_teeth']
        exam_id_index = self.information['exam_id_index']

        # Part 2: Recording columns
        exam_info_columns = ['exam_date', 'exam_type', 'age_at_exam', 'time_elapsed', 'time_from_previous_exam']
        exam_indexes = [exam_id_index]
        for col in exam_info_columns:
            exam_indexes.append(list_of_columns.index(col))

        # Part 3: Flattening exam data
        exam_indexes_data = self.combined_exam_level_dataset.iloc[:, exam_indexes].values
        np_exam_indexes_data = np.repeat(exam_indexes_data, num_of_teeth, axis=0)

        # Part 4: Record cols
        self.information["cols_processed"] += ['exam_id'] + exam_info_columns

        return np_exam_indexes_data

    ### ----- Step 3 ----- ###

    def flatten_exam_metrics_and_index_information(self):
        """
        Create skeleton for num_of columns and index related columns.
        """
        # Part 1: Base information
        list_of_columns = self.information['list_of_columns']
        num_of_teeth = self.information['num_of_teeth']

        # Part 2: Extracting columns
        index_columns = ['bleeding_index',
                         'pcnt_of_bleeding_surfaces',
                         'suppuration_index',
                         'pcnt_of_suppuration_surfaces',
                         'plaque_index',
                         'pcnt_of_plaque_surfaces',
                         'missing_teeth']

        num_of_columns = [col for col in list_of_columns if col.startswith('num_of_')]
        exam_metrics_cols = num_of_columns + index_columns

        # Part 3: Flattening exam metric and index data
        exam_level_data = self.combined_exam_level_dataset[exam_metrics_cols].values
        np_exam_level_data = np.repeat(exam_level_data, num_of_teeth, axis=0)

        # Part 4: Record cols
        self.information["cols_processed"] += exam_metrics_cols

        return np_exam_level_data

    ### ----- Step 4 ----- ###

    def create_tooth_skeleton(self):
        """
        Create a df for tooth_name and tooth_quadrant
        """
        # Part 1: Generate quadrant and names columns
        tooth_quadrant = [match_quadrant(tooth)[1] for tooth in self.information['tooth_order']]
        tooth_names = [get_tooth_name(tooth) for tooth in self.information['tooth_order']]

        # Part 2: Flattening tooth information data
        num_of_exams = self.information['num_of_exams']
        np_tooth_num_and_name = np.column_stack([tooth_quadrant, self.information['tooth_order'], tooth_names])
        np_teeth_skeleton = np.tile(np_tooth_num_and_name, (num_of_exams, 1))

        # Part 3: Record cols
        self.information["cols_processed"] += ["tooth_quadrant", "tooth_id", "tooth_name"]

        return np_teeth_skeleton

    ### ----- Step 6 ----- ###

    def flatten_status_information(self):
        """
        Function to flatten chart_restore variables
        """
        # Part 1: Create empty np array
        variable_arrays = []

        # Part 2: Main processing block
        columns = ["missing_status", "sequence", "fillings", "restorative_work",
                   "D_contact", "M_contact",
                   "D_drifted", "M_drifted", "malaligned",
                   "tilted_counterclockwise", "tilted_clockwise",
                   "rotated_clockwise", "rotated_counterclockwise"]

        for variable in columns:

            print(f" -- Processing chart_restore Variable: {variable} -- ")

            # Part 2a: If the variable is a site variable
            tooth_data = self.flatten_tooth_variable(variable)
            variable_arrays.append(tooth_data)

        np_variable_data = np.hstack(variable_arrays)
        return np_variable_data

    ### ----- Step 7 ----- ###

    def flatten_variable_information(self):
        """
        Function to flatten variables.
        """
        # Part 1: Create empty np array
        variable_arrays = []

        # Part 2: Main processing block
        variable_list = self.variables_list + ['all_notes']
        for variable in variable_list:

            print(f" -- Processing Variable: {variable} -- ")

            # Part 2a: If the variable is a site variable
            if any(tooth_var in variable for tooth_var in self.tooth_level_variables) or variable in ['all_notes']:
                tooth_data = self.flatten_tooth_variable(variable)
                variable_arrays.append(tooth_data)

            elif any(site_var in variable for site_var in self.site_level_variables):
                site_data = self.flatten_site_variable(variable)
                variable_arrays.append(site_data)

        np_variable_data = np.hstack(variable_arrays)
        return np_variable_data

    ### ----- Functions to deal with variables ----- ###

    def flatten_tooth_variable(self, variable):
        """
        Add information to tooth level variables of furcation, mag, mobility, and others.
        """
        if variable == 'furcation':
            # Part 1: Get all furcation teeth
            furcation_teeth = get_teeth_by_furcation()["furcation"]

            # Part 2: Pre-create result array with 'not_available' as default
            result_array = np.full((self.information['num_of_exams'] * self.information['num_of_teeth'], 1), 'not_available', dtype=object)

            # Part 3: Build tooth-to-column mapping
            tooth_to_col = {}
            for tooth in self.information['tooth_order']:
                col_name = f't{tooth}_{variable}'
                if col_name in self.information['list_of_columns']:
                    tooth_to_col[tooth] = col_name

            # Part 4: Fill in data for each tooth
            for tooth_idx, tooth in enumerate(self.information['tooth_order']):
                if tooth in furcation_teeth and tooth in tooth_to_col:
                    tooth_values = self.combined_exam_level_dataset[tooth_to_col[tooth]].values
                    row_indices = np.arange(self.information['num_of_exams']) * self.information['num_of_teeth'] + tooth_idx
                    result_array[row_indices, 0] = tooth_values

                elif tooth in furcation_teeth:
                    row_indices = np.arange(self.information['num_of_exams']) * self.information['num_of_teeth'] + tooth_idx
                    result_array[row_indices, 0] = 'missing'

            self.information["cols_processed"] += [variable]
            return result_array

        else:
            # Part 1: Pre-build expected column names
            expected_cols = [f't{tooth}_{variable}' for tooth in self.information['tooth_order']]
            existing_cols = [col for col in expected_cols if col in self.combined_exam_level_dataset.columns]

            # Part 2: Pre-create result array
            result_array = np.full((self.information['num_of_exams'] * self.information['num_of_teeth'], 1), np.nan, dtype=object)

            # Part 3: Extract all tooth data at once
            tooth_data = self.combined_exam_level_dataset[existing_cols].values

            # Part 4: Map existing columns back to tooth positions
            for col_idx, col_name in enumerate(existing_cols):
                tooth_number = int(col_name.split('_')[0][1:])

                if tooth_number in self.information['tooth_order']:
                    tooth_idx = self.information['tooth_order'].index(tooth_number)

                    # Calculate row indices for this tooth
                    row_indices = np.arange(self.information['num_of_exams']) * self.information['num_of_teeth'] + tooth_idx

                    # Assign data
                    result_array[row_indices, 0] = tooth_data[:, col_idx]

            if not variable == "state":
                self.information["cols_processed"] += [variable]
            else:
                self.information["cols_processed"] += ['tooth_state']

            return result_array

    def flatten_site_variable(self, variable):
        """
        Add information to site level variables of bleeding, pocket, recession, suppuration, etc.
        """

        # Part 1: Find all relevant columns at once
        relevant_cols = [col for col in self.combined_exam_level_dataset.columns
                         if variable in col and not col.startswith('num_of_') and not col.startswith('pcnt_') and not col.endswith("_index")]

        # Part 2: Extract all relevant data at once
        relevant_data = self.combined_exam_level_dataset[relevant_cols].values

        # Part 3: Generate base
        tooth_to_idx = {tooth: idx for idx, tooth in enumerate(self.information['tooth_order'])}
        result_array = np.full((self.information['num_of_exams'] * self.information['num_of_teeth'], len(self.site_combination)), np.nan, dtype=object)

        # Part 4: Process each site combination
        for combo_idx, (combo_name, sites) in enumerate(self.site_combination.items()):

            full_variable = f"{variable}_{combo_name}"
            self.information["cols_processed"] += [full_variable]

            # Find column indices for this combination
            combo_col_indices = []
            combo_tooth_indices = []

            for col_idx, col in enumerate(relevant_cols):
                tooth_number = int(col.split('_')[0][1:])
                site = col.split('_')[1]

                if tooth_number in tooth_to_idx and site in sites:
                    combo_col_indices.append(col_idx)
                    combo_tooth_indices.append(tooth_to_idx[tooth_number])

            if combo_col_indices:
                combo_data = relevant_data[:, combo_col_indices]
                unique_teeth = list(set(combo_tooth_indices))

                for tooth_idx in unique_teeth:
                    tooth_col_mask = np.array(combo_tooth_indices) == tooth_idx
                    tooth_cols = np.where(tooth_col_mask)[0]

                    if len(tooth_cols) > 0:
                        tooth_data = combo_data[:, tooth_cols]

                        if tooth_data.shape[1] > 1:
                            combined = []
                            for row in tooth_data:
                                # Filter out nan/None values
                                valid_values = [val for val in row if pd.notna(val) and val is not None]
                                if valid_values:
                                    if all(val == 'missing' for val in valid_values):
                                        combined.append('missing')
                                    else:
                                        # Filter out 'missing' and take max of remaining
                                        numeric_values = [val for val in valid_values if val != 'missing']
                                        if numeric_values:
                                            try:
                                                # Try to convert to float and take max
                                                combined.append(max(float(val) for val in numeric_values))
                                            except (ValueError, TypeError):
                                                # If conversion fails, just take the first non-missing value
                                                combined.append(numeric_values[0])
                                        else:
                                            combined.append('missing')
                                else:
                                    combined.append(np.nan)
                            combined = np.array(combined, dtype=object)
                        else:
                            combined = tooth_data.flatten()

                        # Calculate row indices
                        row_indices = np.arange(self.information['num_of_exams']) * self.information['num_of_teeth'] + tooth_idx
                        result_array[row_indices, combo_idx] = combined

        return result_array

    def flatten_surface_variable(self, variable):
        """
        Add information to surface level variables of fillings, etc.
        """

        # Part 1: Find all relevant columns at once
        relevant_cols = [col for col in self.combined_exam_level_dataset.columns if variable in col]

        # Part 2: Extract all relevant data at once
        relevant_data = self.combined_exam_level_dataset[relevant_cols].values

        # Part 3: Generate base
        tooth_to_idx = {tooth: idx for idx, tooth in enumerate(self.information['tooth_order'])}
        result_array = np.full((self.information['num_of_exams'] * self.information['num_of_teeth'], len(self.surface_combinations)), np.nan, dtype=object)

        # Part 4: Process each site combination
        for combo_idx, (combo_name, sites) in enumerate(self.surface_combinations.items()):

            full_variable = f"{variable}_{combo_name}"
            self.information["cols_processed"] += [full_variable]

            # Find column indices for this combination
            combo_col_indices = []
            combo_tooth_indices = []

            for col_idx, col in enumerate(relevant_cols):
                tooth_number = int(col.split('_')[0][1:])
                site = col.split('_')[1]

                if tooth_number in tooth_to_idx and site in sites:
                    combo_col_indices.append(col_idx)
                    combo_tooth_indices.append(tooth_to_idx[tooth_number])

            if combo_col_indices:
                combo_data = relevant_data[:, combo_col_indices]
                unique_teeth = list(set(combo_tooth_indices))

                for tooth_idx in unique_teeth:
                    tooth_col_mask = np.array(combo_tooth_indices) == tooth_idx
                    tooth_cols = np.where(tooth_col_mask)[0]

                    if len(tooth_cols) > 0:
                        tooth_data = combo_data[:, tooth_cols]

                        if tooth_data.shape[1] > 1:
                            combined = []
                            for row in tooth_data:
                                # Filter out nan/None values
                                valid_values = [val for val in row if pd.notna(val) and val is not None]
                                if valid_values:
                                    if all(val == 'missing' for val in valid_values):
                                        combined.append('missing')
                                    else:
                                        # Filter out 'missing' and take max of remaining
                                        numeric_values = [val for val in valid_values if val != 'missing']
                                        if numeric_values:
                                            try:
                                                # Try to convert to float and take max
                                                combined.append(max(float(val) for val in numeric_values))
                                            except (ValueError, TypeError):
                                                # If conversion fails, just take the first non-missing value
                                                combined.append(numeric_values[0])
                                        else:
                                            combined.append('missing')
                                else:
                                    combined.append(np.nan)
                            combined = np.array(combined, dtype=object)
                        else:
                            combined = tooth_data.flatten()

                        # Calculate row indices
                        row_indices = np.arange(self.information['num_of_exams']) * self.information['num_of_teeth'] + tooth_idx
                        result_array[row_indices, combo_idx] = combined

        return result_array

    ### ----- Step 11 ----- ###

    def create_tooth_level_timestep_df(self):
        """
        Create timestep dataframe while preserving chronological order of exams (i.e. for research_id 1 and tooth 17,
        list all the exams for tooth 17 in chronological order first, then for tooth 16, etc.)
        """
        # Part 1: Base Information
        df_copy = self.curated_dataset.copy()
        teeth_order = generate_teeth_order()['complete']
        if not self.include_wisdom_teeth:
            for tooth in WISDOM_TEETH:
                teeth_order.remove(tooth)

        # Part 2: Create a categorical column and sort this
        df_copy['tooth_id'] = df_copy['tooth_id'].astype(int)
        df_copy['tooth_id_ordered'] = pd.Categorical(df_copy['tooth_id'], categories=teeth_order, ordered=True)
        df_copy = df_copy.sort_values(['research_id', 'tooth_id_ordered', 'exam_date'])

        # Part 3: DF modifications
        df_copy = df_copy.reset_index(drop=True)
        df_copy = df_copy.drop(columns=["tooth_id_ordered"])

        # Part 4: Reorder the columns in this order
        first_columns = ['cluster_id', 'research_id', 'tooth_id']
        remaining_columns = [col for col in df_copy.columns if col not in first_columns]
        df_copy = df_copy[first_columns + remaining_columns]

        self.curated_dataset = df_copy
        return self.curated_dataset

    def move_notes_columns_to_end(self):
        """
        Move general_notes, restore_notes, and endodontic_notes columns to the end of the DataFrame.
        """
        all_columns = self.curated_dataset.columns.tolist()

        # Find notes columns
        all_note_cols = [col for col in all_columns if "all_notes" in col]

        non_notes_cols = [col for col in all_columns if col not in all_note_cols]
        new_column_order = non_notes_cols + all_note_cols

        df_reordered = self.curated_dataset[new_column_order]
        df_reordered = df_reordered.drop(columns=['all_notes'])

        self.curated_dataset = df_reordered
        return df_reordered