from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from data_curation.data_curation_utils.address_processor import AddressProcessor
from data_curation.data_curation_utils.text_processing.text_processor import TextProcessor
from utils.constants import ADDRESS_COLUMNS, MAPBOX_API_KEY
from utils.file_functions import load_csv_dataset, save_csv_dataset
from utils.paths import combined_folder_path, final_folder_path, teeth_related_folder
from sklearn.preprocessing import LabelEncoder

from utils.tooth_ordering_logic import generate_teeth_order


class BaseFinalizer:
    """
    Base class to convert combined dataset into integer ready dataset for the model.

    :param level: state whether it's "exam_level", "tooth_level", or "site_level"
    :param variable_list: list of variables (all of them in alphabetical order)
    :param tooth_level_variables: list of tooth level variables
    :param site_level_variables: list of site level variables
    :param include_wisdom_teeth: for 18, 28, 48, 38, if True => Keep these teeth, if False => Remove these teeth
    :param include_long_lat_coords: False => only removes address columns, and does not add longitude and latitude columns.
           'preload' => load lat/long from csv, 'update' => update new lat/long, 'recalculate' => find new lat/longs from scratch
    :param include_exam_type_bow: if True => include a BOWs for the exam_tye, if False => Do not include
    """
    def __init__(self, level, variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_long_lat_coords, include_exam_type_bow):

        if include_long_lat_coords not in [False, "preload", "update", "recalculate"]:
            raise ValueError("fill_long_lat_coords must be either False 'preload', 'update', or 'recalculate'.")

        ## ----- Settings ----- ##
        self.dataset_level = level
        self.include_wisdom_teeth = include_wisdom_teeth
        self.include_long_lat_coords = include_long_lat_coords
        self.include_exam_type_bow = include_exam_type_bow

        self.variables_list = variable_list
        self.tooth_level_variables = tooth_level_variables
        self.site_level_variables = site_level_variables

        ## ----- Paths ----- ##
        self.combined_folder_path = combined_folder_path
        self.final_folder_path = final_folder_path
        self.combined_dataset_path = self.get_combined_dataset_path()

        ## ----- Combined Dataset ----- ##
        self.combined_dataset = self.get_combined_dataset()

        ## ----- Final Dataset ----- ##
        self.final_dataset = None

    def get_combined_dataset_path(self):
        """
        Get the path of the combined dataset file.
        """
        filename = f"combined_{self.dataset_level}.csv"
        return self.combined_folder_path / filename

    def get_combined_dataset(self):
        """
        Get the combined dataset file.
        """
        return load_csv_dataset(self.combined_dataset_path)

    ### ----- Main Function To Finalize Data ----- ###

    def finalize_dataset(self):
        """
        Finalize the dataset
        """
        # Part 1: Transform demographic columns
        self.transform_demographic_columns()

        # Part 2: Transform exam_level columns
        self.transform_exam_columns()

        # Part 3: Transform teeth_level columns
        self.transform_teeth_columns()

        # Part 4: Moving and creating survival analysis columns
        self.move_and_create_survival_analysis_columns()

    def transform_demographic_columns(self):
        """
        Function for transforming the demographics columns in the dataset.
        """
        self.transform_address_columns() # Part 1: Transform address columns (city, postal code, state, country -> latitude, longitude)
        self.transform_binary_columns() # Part 2: Binary encoding (gender, active, tobacco_user, past_periodontal_treatment)
        self.transform_hierarchical_columns() # Part 3: Hierarchy encoding (education_level, periodontal_disease_risk)
        self.transform_label_encoding() # Part 4: Label encoding (occupation)
        self.transform_dates_to_unix('date_of_birth') # Part 5: Transform date column to unix (date_of_birth)

    def transform_exam_columns(self):
        """
        Function for taking the exam information and preparing it for the final dataset.
        """

        # Part 1: Transform date column to unix (exam_date)
        self.transform_dates_to_unix('exam_date')

        # Part 2: Turn exam_type column into bag of words if stated
        if self.include_exam_type_bow:
            self.apply_bag_of_words("exam_type", "at_end")
        self.remove_exam_type_column()

        # Step 3: Fill Missing Values For has_, worked_on, and pcnt_on columns
        has_columns = [col for col in self.combined_dataset.columns if 'has_' in col]
        self.combined_dataset[has_columns] = self.combined_dataset[has_columns].fillna(pd.NA)

        worked_on_columns = [col for col in self.combined_dataset.columns if 'worked_on' in col]
        self.combined_dataset[worked_on_columns] = self.combined_dataset[worked_on_columns].fillna(pd.NA)

        num_of_columns = [col for col in self.combined_dataset.columns if 'num_of' in col]
        self.combined_dataset[num_of_columns] = self.combined_dataset[num_of_columns].fillna(pd.NA)

        pcnt_of_cols = [col for col in self.combined_dataset.columns if 'pcnt_of' in col]
        self.combined_dataset[pcnt_of_cols] = self.combined_dataset[pcnt_of_cols].fillna(pd.NA)

    def transform_teeth_columns(self):
        """
        Function for taking the teeth information and preparing it for the final dataset.
        """
        variable_columns = [col for col in self.combined_dataset.columns if any(substring in col for substring in self.tooth_level_variables)]
        site_columns = [col for col in self.combined_dataset.columns if any(substring in col for substring in self.site_level_variables)]

        # Process tooth columns
        for col in variable_columns:
            self.combined_dataset[col] = self.combined_dataset[col].fillna(pd.NA)
            if 'furcation' in col.lower():
                self.combined_dataset[col] = self.combined_dataset[col].replace('not_available', 0)

        # Process site columns
        for col in site_columns:
            self.combined_dataset[col] = self.combined_dataset[col].replace('missing', pd.NA).fillna(pd.NA)

        self.combined_dataset = self.combined_dataset.fillna(pd.NA)

    def move_and_create_survival_analysis_columns(self):
        """
        Function for moving research_id, time_elapsed, and time_from_previous_exam cols to beginning, and adding new time_interval_start and time_interval_end columns.
        """
        self.move_survival_analysis_cols()
        self.move_missing_status_columns()

    ### ----- Demographic Transformations ----- ##

    def transform_address_columns(self):
        """
        Function to remove ADDRESS_COLUMNS and insert latitude and longitudnal coordinates
        """
        df = self.combined_dataset.copy()

        # Part 1: Load the latitude and longitude object
        if self.include_long_lat_coords == "preload":
            transform_address = AddressProcessor(df, 'load_from_csv')
        else:
            transform_address = AddressProcessor(df, 'fetch_from_api', MAPBOX_API_KEY, self.include_long_lat_coords)

        # Part 2: Placing Latitude/Longitude columns
        if self.include_long_lat_coords in ['update', 'preload']:
            print(f" - Adding 'latitude' and 'longitude' columns | Removing 'city', 'postal_code', 'state', 'country'.")
            df_lat_long = transform_address.get_coordinates_from_api()
        else:
            print(f" - Removing 'city', 'postal_code', 'state', 'country' (skipping latitude/longitude).")
            df_lat_long = transform_address.get_pre_compiled_lat_and_long()

        # Part 3: Insert latitude and longitude columns after 'country'
        index_country = df.columns.get_loc('country')
        df.insert(index_country + 1, 'latitude', None)
        df.insert(index_country + 2, 'longitude', None)

        # Part 4: Directly update latitude and longitude columns using research_id
        df = df.set_index('research_id')
        df.update(
            df_lat_long.set_index('research_id')[['latitude', 'longitude']]
        )
        df = df.reset_index()

        # Part 5: Remove ADDRESS_COLUMNS
        final_df = df.drop(columns=ADDRESS_COLUMNS)

        self.combined_dataset = final_df
        return final_df

    def transform_binary_columns(self):
        """
        Function to transform BINARY_COLUMNS to only 0 or 1
        """
        # Step 1: Encode 'gender', M -> 0, F -> 1
        self.combined_dataset['gender'] = self.combined_dataset['gender'].map({'M': 0, 'F': 1}).fillna(pd.NA)

        # Step 2: Encode 'active', True -> 0, False -> 1
        self.combined_dataset['active'] = self.combined_dataset['active'].map({True: 0, False: 1}).fillna(pd.NA)

        # Step 3: Encode 'tobacco_user', No -> 0, Yes -> 1
        self.combined_dataset['tobacco_user'] = self.combined_dataset['tobacco_user'].map({"No": 0, "Yes": 1}).fillna(pd.NA)

        # Step 4: Encode 'past_periodontal_treatment', No -> 0, Yes -> 1
        self.combined_dataset['past_periodontal_treatment'] = self.combined_dataset['past_periodontal_treatment'].map({"No": 0, "Yes": 1}).fillna(pd.NA)

        return self.combined_dataset

    def transform_hierarchical_columns(self):
        """
        Function to transform 'education_level' and 'periodontal_disease_risk' to hierarchical encoding.
        """

        # Part 1: Encode 'education_level' by level
        education_mapping = {
            'Less Than HS Graduate': 0,
            'HS Graduate or Equivalent': 1,
            'Some College': 2,
            'Technical School': 3,
            '2-Year College Degree': 4,
            "Bachelor's Level Degree": 5,
            'Some Graduate School': 6,
            "Master's Level Degree": 7,
            'Doctorate (Academic)': 8,
            'Doctorate (Professional)': 9,
            'Not Indicated': pd.NA
        }

        self.combined_dataset['education_level'] = self.combined_dataset['education_level'].map(education_mapping).astype('Int64')


        # Part 2: Encode 'periodontal_disease_risk' by level
        periodontal_risk_mapping = {
            'Low': 1,
            'Moderate': 2,
            'High': 3
        }

        # Clean the data first - convert empty strings to pd.NA
        self.combined_dataset['periodontal_disease_risk'] = self.combined_dataset['periodontal_disease_risk'].replace('', pd.NA)
        self.combined_dataset['periodontal_disease_risk'] = self.combined_dataset['periodontal_disease_risk'].map(periodontal_risk_mapping).astype('Int64')

        # Fix the binary columns - convert to nullable integers
        self.combined_dataset['past_periodontal_treatment'] = self.combined_dataset['past_periodontal_treatment'].astype('Int64')
        self.combined_dataset['tobacco_user'] = self.combined_dataset['tobacco_user'].astype('Int64')

        return self.combined_dataset

    def transform_label_encoding(self):
        """
        Label Encoding of 'occupation'
        """

        # Part 1: Put a mask to see which cells are NA and which are not
        missing_mask = self.combined_dataset['occupation'].isna()
        temp_occupation = self.combined_dataset['occupation'].fillna("Unknown")

        # Part 2: Fit and transform
        label_encoder = LabelEncoder()
        encoded_values = label_encoder.fit_transform(temp_occupation)

        # Part 3: Convert to nullable integer and restore missing values
        self.combined_dataset['occupation'] = pd.Series(encoded_values, dtype='Int64')
        self.combined_dataset.loc[missing_mask, 'occupation'] = pd.NA

        return self.combined_dataset

    def transform_dates_to_unix(self, column):
        """
        Transform date columns to unix style
        """
        self.combined_dataset[column] = (pd.to_datetime(self.combined_dataset[column]).astype('int64') // 10 ** 9)
        return self.combined_dataset

    ### ----- Removal Functions ----- ###

    def remove_restoration_notes_column(self):
        """
        Drop restoration_notes column.
        """
        cols_to_drop = [col for col in self.combined_dataset.columns if 'note' in col.lower()]
        self.combined_dataset = self.combined_dataset.drop(columns=cols_to_drop)
        return self.combined_dataset

    def remove_exam_type_column(self):
        """
        Drop the exam_type column.
        """
        if 'exam_type' in self.combined_dataset.columns:
            self.combined_dataset = self.combined_dataset.drop(columns=['exam_type'])
        return self.combined_dataset

    ### ----- Save Functions ----- ###

    def export_dataset(self):
        """
        Save self.curated_dataset to the combined folder.
        """
        self.final_dataset = self.combined_dataset

    def save_dataset_to_combined_folder(self):
        """
        Save self.curated_dataset to the combined folder.
        """
        filename = f"final_{self.dataset_level}.csv"
        save_csv_dataset(self.final_folder_path, self.combined_dataset, filename)

    ### ----- Bag Of Words ----- ###

    def apply_bag_of_words(self, col, position, **vectorizer_kwargs):
        """
        Apply bag of words to a specified column and return BoW DataFrame

        :param col: column of interest
        :param position: "in_place", "at_end"
        """
        if position not in ["in_place", "at_end"]:
            raise ValueError("position must be 'in_place' or 'at_end'")

        if col not in self.combined_dataset.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame")

        # Create bag of words
        vectorizer = CountVectorizer(**vectorizer_kwargs)
        text_data = self.combined_dataset[col].fillna('').astype(str)
        bow_matrix = vectorizer.fit_transform(text_data)

        # Convert to DataFrame
        bow_columns = [f'{col}_{word}' for word in vectorizer.get_feature_names_out()]
        bow_df = pd.DataFrame(bow_matrix.toarray(), columns=bow_columns, index=self.combined_dataset.index)

        # Remove original column
        df_without_col = self.combined_dataset.drop(columns=[col])

        if position == "in_place":
            # Get the position where the original column was
            column_index = self.combined_dataset.columns.get_loc(col)

            # Split the dataframe at the original column position
            cols_before = df_without_col.columns[:column_index].tolist()
            cols_after = df_without_col.columns[column_index:].tolist()

            # Rebuild with proper column order
            df_result = pd.concat([
                df_without_col[cols_before] if cols_before else pd.DataFrame(index=self.combined_dataset.index),
                bow_df,
                df_without_col[cols_after] if cols_after else pd.DataFrame(index=self.combined_dataset.index)
            ], axis=1)

        elif position == "at_end":
            # Simply concatenate at the end
            df_result = pd.concat([df_without_col, bow_df], axis=1)

        self.combined_dataset = df_result
        return self.combined_dataset

    ### ----- Moving and Creating Survival Analysis Columns ----- ###

    def move_survival_analysis_cols(self):
        """
        Function to move survival analysis specific columns.
        """
        survival_analysis_columns = ['research_id', 'time_elapsed', 'time_from_previous_exam']
        other_cols = [col for col in self.combined_dataset.columns if col not in survival_analysis_columns]

        new_column_order = survival_analysis_columns + other_cols
        final_df = self.combined_dataset[new_column_order]

        self.combined_dataset = final_df
        return final_df

    def move_missing_status_columns(self):
        """
        Function to move all the _missing_status columns to the front of the df (to easily see where the target variables are).
        """
        # Part 1: Find the position of time_from_previous_exam
        insert_index = self.combined_dataset.columns.get_loc("time_from_previous_exam") + 1

        # Part 2: Get missing_status columns and other columns
        missing_cols = [col for col in self.combined_dataset.columns if "missing_status" in col]
        other_cols = [col for col in self.combined_dataset.columns if "missing_status" not in col]

        # Part 3: Insert missing_status columns right before time_from_previous_exam
        new_column_order = (
                other_cols[:insert_index] + missing_cols + other_cols[insert_index:]
        )

        final_df = self.combined_dataset[new_column_order]

        # Part 4: Convert missing_status columns to 1/0
        for col in missing_cols:
            final_df[col] = (final_df[col] == "missing").astype(int)

        self.combined_dataset = final_df
        return final_df

    ### ----- Specific Functions ----- ###

    def remove_non_exam_research_ids(self):
        """
        Removing research_ids that don't have exams.
        """
        self.combined_dataset = self.combined_dataset[self.combined_dataset['exam_date'].notna()]