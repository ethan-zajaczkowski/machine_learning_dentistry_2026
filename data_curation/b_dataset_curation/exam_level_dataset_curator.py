import pandas as pd

from data_curation.b_dataset_curation.base_level_dataset_curator import BaseLevelDatasetCurator
from data_curation.b_dataset_curation.dataset_curation_utils.chart_processor import ChartProcessor
from data_curation.b_dataset_curation.dataset_curation_utils.missingness_processor import MissingnessProcessor
from data_curation.b_dataset_curation.dataset_curation_utils.row_remover import RowRemover
from data_curation.b_dataset_curation.dataset_curation_utils.index_processor import IndexProcessor
from data_curation.b_dataset_curation.dataset_curation_utils.duplicate_exams_processor import DuplicateExamsProcessor
from data_curation.b_dataset_curation.dataset_curation_utils.pockets_dataset_curator import PocketsDatasetCurator
from data_curation.b_dataset_curation.dataset_curation_utils.tooth_status_marker import ToothStatusMarker
from utils.constants import WISDOM_TEETH, EXAM_IDENTIFIERS
from utils.file_functions import load_csv_dataset, save_csv_dataset
from utils.paths import combined_folder_path


class ExamLevelDatasetCurator(BaseLevelDatasetCurator):
    """
    Class to convert many interim variable datasets into one combined exam_level dataset.
    """
    def __init__(self, variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_exam_level_aggregate_values, index_values, include_restoration_notes):
        super().__init__("exam_level", variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_exam_level_aggregate_values, index_values, include_restoration_notes)

        ## ----- Variables and Datasets ----- ##
        self.variable_datasets = self.get_interim_variable_datasets()
        self.non_variable_datasets, self.index_dataset = self.get_interim_non_variable_datasets()

        ## ----- Logging Variables ----- ##
        self.steps = 10

    ### ----- Functions For Curation ----- ###

    def curate_exam_level_dataset(self):
        """
        Function to begin curating the whole exam level dataset.
        """
        print("\n ===== Began Curating 'combined_exam_level.csv' Dataset ===== ")

        ## ----- Main Combination Functions ----- ##

        # Step 1: Merge chart_endo, chart_general, chart_restore
        print(f"\n ===== (1/{self.steps}) Combining Chart_Endo, Chart_General, And Chart_Restore ===== ")
        self.combine_charts()

        # Step 2: Merge all variables into one dataset
        print(f"\n ===== (2/{self.steps}) Combining Interim Variable And Demographic Datasets ===== ")
        self.combine_variables()

        # Step 3: Pockets dataset curation
        print(f"\n ===== (3/{self.steps}) Subset Only On Exams With Pockets Information ===== ")
        pockets_dataset = PocketsDatasetCurator(self.curated_dataset)
        self.curated_dataset = pockets_dataset.filter_pockets_dataset()

        # Step 4: Determine if teeth that are missing are implants
        print(f"\n ===== (4/{self.steps}) Missingness Determination Of Each Tooth ===== ")
        missingness_processor = MissingnessProcessor(self.curated_dataset)
        self.curated_dataset = missingness_processor.process_missingness()

        # Step 5: Mark teeth as wisdom or missing
        print(f"\n ===== (5/{self.steps}) Mark All Teeth As Either A Wisdom Tooth Or A Missing Tooth ===== ")
        marker = ToothStatusMarker(self.curated_dataset)
        self.curated_dataset = marker.mark_all_teeth()

        # Step 6: Merge duplicate exams
        print(f'\n ===== (6/{self.steps}) Merging Duplicate Exams ===== ')
        duplicate_exams = DuplicateExamsProcessor(self.curated_dataset)
        self.curated_dataset = duplicate_exams.merge_duplicate_exams()

        # # Step 7: Process index columns
        # print(f'\n ===== (7/{self.steps}) Processing Index Columns ===== ')
        # index_processor = IndexProcessor(self.curated_dataset, self.index_dataset, self.variables_list, self.index_values, self.include_exam_level_aggregate_values, self.exam_columns_wo_exam_type)
        # self.curated_dataset = index_processor.get_index_columns()

        ## ----- For Analysis ----- ###

        # Step 7: Remove wisdom teeth (Optional)
        if not self.include_wisdom_teeth:
            self.remove_wisdom_teeth()

        ## ----- Survival Analysis Functions ----- ##

        # Step 8: Add age_at_exam
        self.add_age_at_exam()

        # Step 9: Add time_elapasd
        self.add_time_elapsed()

        # Step 10: Add time_from_previous_exam
        self.add_time_from_previous_exam()

        # Step 11: Drop note columns (Optional)
        if not self.include_restoration_notes:
            self.drop_note_columns()

        self.curated_dataset['research_id'] = pd.to_numeric(self.curated_dataset['research_id'])
        self.curated_dataset = self.curated_dataset.sort_values(by=['research_id', 'exam_date'])

        # Save curated_dataset
        self.save_dataset_to_combined_folder()

        print("\n ===== Successfully Curated 'combined_exam_level.csv' Dataset ===== \n")

        return self.curated_dataset

    ### ----- Functions On Initialization ----- ###

    def get_interim_variable_datasets(self):
        """
        Find and return each variable, and it's interim dataset as a dict.
        """
        df_dict = {}

        for variable in self.variables_list:
            variable_df = self.load_dataset_from_interim_folder(variable)
            if 'exam_date' in variable_df.columns:
                variable_df['exam_date'] = pd.to_datetime(variable_df['exam_date'], errors='coerce')
            df_dict[variable] = variable_df

        return df_dict

    def get_interim_non_variable_datasets(self):
        """
        Find and return "chart_general", "chart_restore", "demographics" interim datasets as a dict, and "index" separately.
        """
        df_dict = {}
        df_index = None

        for non_variable in ["chart_endo","chart_general", "chart_restore", "demographics", "index"]:
            non_variable_df = self.load_dataset_from_interim_folder(non_variable)
            if 'exam_date' in non_variable_df.columns:
                non_variable_df['exam_date'] = pd.to_datetime(non_variable_df['exam_date'], errors='coerce')
            if non_variable == "index":
                df_index = non_variable_df
            else:
                df_dict[non_variable] = non_variable_df

        return df_dict, df_index

    def load_dataset_from_interim_folder(self, variable):
        """
        Load variable interim folder from the b_interim folder.
        """
        file = f"interim_{variable}.csv"
        filepath = self.interim_folder_path / file
        interim_variable_dataset = load_csv_dataset(filepath)

        return interim_variable_dataset

    ### ----- Step 1 ----- ###

    def combine_charts(self):
        """
        Combine all variables related to chart_endo, chart_general and chart_restore into one dataframe
        """
        # Part 1: Get all chart datasets
        dataframes_to_merge = [self.standardize_columns(df) for key, df in self.non_variable_datasets.items() if key != "demographics"]

        # Part 2: Combine all charts
        combined_df = self.merge_dataframes(dataframes_to_merge)

        # Part 3: Combine columns
        chart_processor = ChartProcessor(combined_df)
        self.curated_dataset = chart_processor.process_chart_datasets()

    ### ----- Step 2 ----- ###

    def combine_variables(self):
        """
        Combined all variables into one dataframe.
        """
        # Part 1: Merge all variable datasets
        dataframes_to_merge = [self.standardize_columns(self.variable_datasets[var]) for var in self.variables_list]
        combined_df = self.merge_dataframes(dataframes_to_merge)

        # Part 2: Merge with chart_restore/general/endo
        self.curated_dataset = pd.merge(self.curated_dataset, combined_df, on=EXAM_IDENTIFIERS, how='outer')

        # Part 3: Merge demographics
        self.non_variable_datasets["demographics"]['research_id'] = pd.to_numeric(self.non_variable_datasets["demographics"]['research_id'], errors='coerce')
        combined_df = pd.merge(self.non_variable_datasets["demographics"], self.curated_dataset, on='research_id', how='outer')

        # Part 4: Any "DNE", which signifies no information was provided, is turned into pd.NA for consistency
        combined_df = combined_df.replace('DNE', pd.NA)

        # Part 5: Reorder columns
        column_dict = self.get_columns(combined_df)

        # Part 5a: Demographic columns come first
        demographic_cols = column_dict['demographic_cols']

        # Part 5b: Exam identifier columns come second (exam_date, exam_id, exam_type)
        exam_identifiers_no_research_id = column_dict['exam_identifiers_no_research_id']

        # Part 5c: General tooth information comes after (missing_status, tooth_status, restore_cols, position, etc.)
        missing_status_cols = []
        tooth_status_cols = []
        restore_status_cols = []
        fillings_cols = []
        contact_cols = []
        drifted_cols = []
        malaligned_cols = []
        tilted_cols = []
        rotated_cols = []
        all_notes_cols = []

        for tooth in self.tooth_order:

            # Part 5c.1: Analysis level variables
            missing_status_cols.append(f"t{tooth}_missing_status")
            tooth_status_cols.append(f"t{tooth}_tooth_status")
            restore_status_cols.append(f"t{tooth}_restore_status")
            fillings_cols.append(f"t{tooth}_fillings")
            all_notes_cols.append(f"t{tooth}_all_notes")

            # Part 5c.2: Position columns
            malaligned_cols.append(f"t{tooth}_malaligned")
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

        # Part 5d: Combining Demographic + Exam Identifiers + General tooth information
        general_and_restore_cols = missing_status_cols + tooth_status_cols + restore_status_cols + fillings_cols + all_notes_cols + contact_cols + drifted_cols + malaligned_cols + tilted_cols + rotated_cols

        # Part 5e: Variable cols should exclude columns already categorized above
        all_columns = list(combined_df.columns)
        already_categorized = set(demographic_cols + exam_identifiers_no_research_id + general_and_restore_cols)
        variable_cols = [col for col in all_columns if any(chart_var in col for chart_var in self.variables_list) and col not in already_categorized]

        # Part 5f: Final order
        final_cols = demographic_cols + exam_identifiers_no_research_id + general_and_restore_cols + variable_cols
        final_df = combined_df[final_cols]

        # Part 6: Sort by research_id and exam_date
        final_df['research_id'] = final_df['research_id'].astype(int)
        final_df['exam_date'] = pd.to_datetime(final_df['exam_date'], errors='coerce')
        final_df = final_df.sort_values(by=['research_id', 'exam_date']).reset_index(drop=True)

        self.curated_dataset = final_df
        return final_df

    @staticmethod
    def standardize_columns(df):
        df['research_id'] = df['research_id'].astype(str)
        df['exam_id'] = df['exam_id'].astype(str)
        df['exam_type'] = df['exam_type'].astype(str)
        df['exam_date'] = pd.to_datetime(df['exam_date']).dt.strftime('%Y-%m-%d')
        return df

    def merge_dataframes(self, dataframes_to_merge):
        """
        Merge multiple dataframes on specified columns using outer join
        """
        combined_df = dataframes_to_merge[0]
        for df in dataframes_to_merge[1:]:
            combined_df = pd.merge(combined_df, df, on=self.exam_columns, how='outer')

        combined_df = self.sort_df(combined_df)
        return combined_df

    ### ----- Step 2 ----- ###

    def remove_wisdom_teeth(self):
        """
        Remove all variables referring to wisdom teeth (18, 28, 48, 38).
        """
        # Part 1: Get all wisdom teeth
        wisdom_teeth_columns = []
        for tooth in WISDOM_TEETH:
            pattern = f"t{tooth}_"
            wisdom_teeth_columns.extend([col for col in self.curated_dataset.columns if col.startswith(pattern)])

        # Part 2: Remove wisdom teeth
        final_df = self.curated_dataset.drop(columns=wisdom_teeth_columns)

        self.curated_dataset = final_df
        return final_df

    ### ----- Step 7 ----- ###

    def remove_empty_exams(self):
        """
        Function to remove empty rows (rows that have no variables of any kind, and so are useless to the model)
        """
        print('\n ===== Removing empty exams ===== \n')
        # Part 1: Get all relevant
        df = self.curated_dataset.copy()
        column_dict = self.get_columns(df)

        # Part 2: Convert columns to list
        index_cols = ['bleeding_index', 'pcnt_of_bleeding_surfaces', 'suppuration_index', 'pcnt_of_suppuration_surfaces', 'pcnt_of_plaque_surfaces', 'pcnt_of_plaque_surfaces', 'missing_teeth']
        exam_identifiers_no_research_id = column_dict['exam_identifiers_no_research_id']
        tooth_conditions_cols = column_dict['tooth_conditions_cols']
        restore_vars_cols = column_dict['restore_vars_cols']
        endodontic_cols = column_dict['endodontic_cols']
        general_notes_cols = column_dict['general_notes_cols']
        restore_notes_cols = column_dict['restore_notes_cols']
        endo_notes_cols = column_dict['endo_notes_cols']

        # Part 3: Columns to check
        cols_to_check = index_cols + tooth_conditions_cols + restore_vars_cols + endodontic_cols + general_notes_cols + restore_notes_cols + endo_notes_cols

        # Part 4: Temporarily remove research_ids with no exam identifiers
        no_exam_id_mask = df[exam_identifiers_no_research_id].isna().all(axis=1)
        rows_without_exam_ids = df[no_exam_id_mask].copy()
        df_with_exam_ids = df[~no_exam_id_mask].copy()

        # Part 5: Remove rows that are empty for cols_to_check (only from rows WITH exam IDs)
        data_mask = df_with_exam_ids[cols_to_check].notna().any(axis=1)
        df_with_exam_ids = df_with_exam_ids[data_mask]

        # Part 6: Combine back together
        df = pd.concat([df_with_exam_ids, rows_without_exam_ids], ignore_index=True)

        # Part 7: Print statements
        print(f" - Original number of rows: {len(self.curated_dataset)}")
        print(f" - Original number of rows: {len(df)}")

        df['research_id'] = pd.to_numeric(df['research_id'])
        df = df.sort_values(by=['research_id', 'exam_date'])
        self.curated_dataset = df

        return df

    ### ----- Step 8 ----- ###


    ### ---- Step 9 ----- ###

    def add_age_at_exam(self):
        """
        Add age_at_exam column.
        """
        print("\n ===== Adding 'age_at_exam' Column ===== \n")

        df_copy = self.curated_dataset

        # Part 1: Calculate age correctly
        exam_date_dt = pd.to_datetime(df_copy['exam_date'])
        birth_date_dt = pd.to_datetime(df_copy['date_of_birth'])
        age_at_exam = (exam_date_dt - birth_date_dt).dt.days / 365.25  # Fixed order and syntax

        # Part 2: Insert at desired position
        columns = df_copy.columns.tolist()
        date_of_birth_index = columns.index('date_of_birth')
        df_copy.insert(date_of_birth_index + 1, "age_at_exam", age_at_exam)

        self.curated_dataset = df_copy
        return df_copy

    ### ----- Step 10 ----- ###

    def add_time_elapsed(self):
        """
        Add time_elapsed column in DAYS for yyyy-mm-dd format dates.
        """
        print("\n ===== Adding 'add_time_elapsed' Column ===== \n")

        df_copy = self.curated_dataset
        df_copy['exam_date_dt'] = pd.to_datetime(df_copy['exam_date'])

        first_exam_dates = df_copy.groupby('research_id')['exam_date_dt'].transform('first')
        df_copy['time_elapsed'] = (df_copy['exam_date_dt'] - first_exam_dates).dt.days  # Removed division by 365.25

        # Insert at desired position
        columns = df_copy.columns.tolist()
        exam_date_index = columns.index('exam_date')

        # Reorder columns
        cols_without_time_elapsed = [col for col in columns if col not in ['time_elapsed', 'exam_date_dt']]
        new_columns = cols_without_time_elapsed[:exam_date_index + 1] + ['time_elapsed'] + cols_without_time_elapsed[exam_date_index + 1:]

        final_df = df_copy[new_columns]

        print(f"Added time_elapsed column")
        print(f"Time elapsed range: {final_df['time_elapsed'].min():.0f} to {final_df['time_elapsed'].max():.0f} days")

        self.curated_dataset = final_df
        return final_df

    ### ----- Step 11 ----- ###

    def add_time_from_previous_exam(self):
        """
        Add time_from_previous_exam column in DAYS for yyyy-mm-dd format dates
        """
        print("\n ===== Adding 'time_from_previous_exam' Column ===== \n")

        df_copy = self.curated_dataset
        df_copy['exam_date_dt'] = pd.to_datetime(df_copy['exam_date'])

        # Calculate time from previous exam within each patient
        df_copy['time_from_previous_exam'] = df_copy.groupby('research_id')['exam_date_dt'].diff().dt.days

        # Fill first exam with 0 (no previous exam)
        df_copy['time_from_previous_exam'] = df_copy['time_from_previous_exam'].fillna(0)

        # Insert at desired position (after exam_date)
        columns = df_copy.columns.tolist()
        exam_date_index = columns.index('exam_date')

        # Reorder columns
        cols_without_time_from_prev = [col for col in columns if col not in ['time_from_previous_exam', 'exam_date_dt']]
        new_columns = cols_without_time_from_prev[:exam_date_index + + 2] + [
            'time_from_previous_exam'] + cols_without_time_from_prev[exam_date_index + 2:]

        final_df = df_copy[new_columns]

        print(f"Added time_from_previous_exam column")
        print(f"Time from previous exam range: {final_df['time_from_previous_exam'].min():.0f} to {final_df['time_from_previous_exam'].max():.0f} days")

        # Show distribution of inter-exam intervals
        intervals = final_df[final_df['time_from_previous_exam'] > 0]['time_from_previous_exam']
        if len(intervals) > 0:
            print(f"Inter-exam intervals - Mean: {intervals.mean():.1f} days, Median: {intervals.median():.1f} days")

        self.curated_dataset = final_df
        return final_df





    ### ----- Step 7 ----- ###

    def propagate_chart_restore_and_endodontic_variables_forward(self):
        """
        Function for propagating chart_restore variables forward.
        """
        print("\n ===== Propagating Data In 'chart_restore' and 'endodontic' Columns Forward ===== \n")

        # Part 1: Copy the curated_dataset df
        df_copy = self.curated_dataset.copy()
        columns = self.chart_restore_variables + ["endodontic"]
        chart_restore_columns = [col for col in df_copy.columns if any(var in col for var in columns) and not col.endswith('_restore_notes')]

        # Part 2: Create mask for valid exam_id rows
        valid_exam_mask = df_copy['exam_id'].notna()

        # Part 3: Custom forward fill with combination for each column
        def apply_smart_fill(series):
            return self.smart_forward_fill(series, valid_exam_mask)

        for col in chart_restore_columns:
            df_copy[col] = df_copy.groupby('research_id')[col].transform(apply_smart_fill)

        self.curated_dataset = df_copy
        return df_copy

    @staticmethod
    def smart_forward_fill(series, valid_exam_mask):
        """
        Helper function for propagate_chart_restore_variables_forward
        """
        result = series.copy()
        last_value = None

        for idx in series.index:
            if valid_exam_mask.loc[idx]:  # Only process valid exam rows
                current_value = series.loc[idx]

                if pd.notna(current_value) and str(current_value).strip():
                    if last_value and pd.notna(last_value) and str(last_value).strip():
                        # Case 1: There there's a value, combine with previous value using ||
                        combined_values = [str(last_value).strip(), str(current_value).strip()]
                        unique_values = []
                        for val in combined_values:
                            if val not in unique_values:
                                unique_values.append(val)
                        result.loc[idx] = ' || '.join(unique_values)
                        last_value = result.loc[idx]
                    else:
                        # Case 2: No previous value, just use current
                        last_value = current_value
                        result.loc[idx] = current_value
                else:
                    # Case 3: Current row is empty, forward fill from last_value
                    if last_value and pd.notna(last_value):
                        result.loc[idx] = last_value

        return result

    ### ----- Step 8 ----- ###

    def fill_chart_restore_and_endodontic_columns_with_zero(self):
        """
        For research_ids that have non pd.NA data in chart_restore columns, fill all pd.NA cells in these columns with 0.
        """
        print("\n ===== Filling 'chart_restore' And 'endodontic' Columns With 0 (Only On Patients That Had Restorative Work Done) ===== \n")

        # Part 1: Define patterns to match
        chart_restore_cols = [col for col in self.curated_dataset.columns if any((var in col for var in self.chart_restore_variables)) and not col.endswith('_restore_notes')]
        endodontic_cols = [col for col in self.curated_dataset.columns if "endodontic" in col]

        # Part 2: Identify rows that have at least one non-NA value in target columns
        chart_restore_subset_data = self.curated_dataset[chart_restore_cols]
        chart_restore_rows_with_data = chart_restore_subset_data.notna().any(axis=1)

        endodontic_subset_data = self.curated_dataset[endodontic_cols]
        endodontic_rows_with_data = endodontic_subset_data.notna().any(axis=1)

        # Part 3: Fill NA values with 0 only for rows that have at least one non-NA value
        self.curated_dataset.loc[chart_restore_rows_with_data, chart_restore_cols] = self.curated_dataset.loc[chart_restore_rows_with_data, chart_restore_cols].fillna(0)
        self.curated_dataset.loc[endodontic_rows_with_data, endodontic_cols] = self.curated_dataset.loc[endodontic_rows_with_data, endodontic_cols].fillna(0)

        return self.curated_dataset

    ### ----- Step 9 ----- ###

    def fill_columns_with_zero(self):
        """
        For columns with restoration_notes, bridged_teeth, worked_on, if the cell is pd.Na, then fill it with 0.
        """
        print("\n ===== Filling restoration_notes, bridged_teeth, worked_on Columns With 0 (Strictly Imply No Data Here) ===== \n")

        # Part 1: Define patterns to match
        specific_cols = ["restoration_notes", "bridged_teeth", "worked_on"]

        # Part 2: Get columns matching any pattern or in specific list
        noted_issues_cols = [col for col in self.curated_dataset.columns if any(substring in col for substring in specific_cols)]

        # Part 3: Create mask for rows where exam_date is not NA
        valid_exam_date_mask = self.curated_dataset['exam_date'].notna()

        # Part 4: Fill NaN values with 0 only for rows with valid exam_date
        self.curated_dataset.loc[valid_exam_date_mask, noted_issues_cols] = (
            self.curated_dataset.loc[valid_exam_date_mask, noted_issues_cols].fillna(0)
        )

        return self.curated_dataset


    ### ----- Optional Functions ----- ###

    @staticmethod
    def sort_df(df):
        """
        Sort the dataframe by research_id and exam_date.
        """
        df['research_id'] = pd.to_numeric(df['research_id'])
        df = df.sort_values(by=['research_id', 'exam_date'])
        df = df.sort_values(by=['research_id', 'exam_date'])

        return df

    @staticmethod
    def modifications_exam_level(df):
        """
        Final modifications for exam-level data.
        """
        df_modified = df.copy()
        df_modified['exam_id'] = df_modified['exam_id'].astype(str).replace(['<NA>', 'NA', 'nan', 'NaN', ''], pd.NA)

        missing_status_cols = [col for col in df_modified.columns.tolist() if 'missing_status' in col]
        for col in missing_status_cols:
            missing_status_mask = (df_modified[col].isna()) | (df_modified[col] == '')
            df_modified.loc[missing_status_mask, col] = "unknown_value"

        return df_modified

    def drop_note_columns(self):
        """
        Drop restoration_notes.
        """
        print("\n ===== Dropping '_all_notes' Columns ===== \n")

        # Find all columns with '_all_notes' in the name
        notes_cols = [col for col in self.curated_dataset.columns if '_all_notes' in col]

        print(f"Dropping {len(notes_cols)} columns: {notes_cols}")

        # Drop these columns
        final_df = self.curated_dataset.drop(notes_cols, axis=1)
        self.curated_dataset = final_df

        return final_df

    ### ----- Helper Functions ----- ###

    def get_columns(self, df):
        """
        Helper function to get columns.
        """
        all_columns = df.columns.tolist()
        demographic_cols = self.non_variable_datasets["demographics"].columns.tolist()
        exam_identifiers_no_research_id = list(set(EXAM_IDENTIFIERS) - {'research_id'})
        tooth_conditions_cols = [col for col in all_columns if ("missing_status" in col) or ("condition" in col)]
        restore_vars_cols = [col for col in all_columns if any(chart_var in col for chart_var in self.chart_restore_variables) and ("restore_note" not in col)]
        endodontic_cols = [col for col in all_columns if ("endodontic" in col) and not ("endodontic_notes" in col)]
        general_notes_cols = [col for col in all_columns if "general_notes" in col]
        restore_notes_cols = [col for col in all_columns if "restore_note" in col]
        endo_notes_cols = [col for col in all_columns if "endodontic_notes" in col]

        return {
            'all_columns': all_columns,
            'demographic_cols': demographic_cols,
            'exam_identifiers_no_research_id': exam_identifiers_no_research_id,
            'tooth_conditions_cols': tooth_conditions_cols,
            'restore_vars_cols': restore_vars_cols,
            'endodontic_cols': endodontic_cols,
            'general_notes_cols': general_notes_cols,
            'restore_notes_cols': restore_notes_cols,
            'endo_notes_cols': endo_notes_cols
        }