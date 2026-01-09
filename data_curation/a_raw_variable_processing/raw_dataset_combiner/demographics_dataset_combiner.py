import pandas as pd
from data_curation.a_raw_variable_processing.raw_dataset_combiner.base_dataset_combiner import BaseDatasetCombiner


class DemographicsDatasetCombiner(BaseDatasetCombiner):
    """
    Child class of BaseDatasetCombiner for demographics data specifically.
    """

    def __init__(self, variable, raw_variable_datasets_list):
        super().__init__(variable, raw_variable_datasets_list)

    def modify_demographics_sheets(self):
        """
        On each demographics sheet, make required modifications to unify dataset styles.
        """
        new_list = []
        for i in range(len(self.raw_variable_datasets_list_or_dict)):
            new_list.append([2022 + i, self.raw_variable_datasets_list_or_dict[i]])

        self.raw_variable_datasets_list_or_dict = new_list
        return new_list

    def merge_demographic_sheets(self):
        """
        Take the list of demographic datasets and merge them.
        """
        main_df = self.raw_variable_datasets_list_or_dict[0][1].copy()

        for i in range(len(self.raw_variable_datasets_list_or_dict) - 1):
            base_year = self.raw_variable_datasets_list_or_dict[i][0]
            next_year = self.raw_variable_datasets_list_or_dict[i + 1][0]
            next_df = self.raw_variable_datasets_list_or_dict[i + 1][1]

            columns = [col for col in main_df.columns if col != 'ResearchID']

            # Perform merge
            main_df = main_df.merge(next_df, on='ResearchID', how='outer', suffixes=(f'_{base_year}', f'_{next_year}'))

            # Process each column
            for col in columns:
                base_col = f"{col}_{base_year}"
                next_col = f"{col}_{next_year}"

                if base_col in main_df.columns and next_col in main_df.columns:
                    # Step 1: Fill missing base values with next values
                    main_df[col] = main_df[base_col].combine_first(main_df[next_col])

                    # Step 2: Update using the COMBINED result, not the base
                    main_df[col] = main_df.apply(lambda row: self.update_value(row, col, next_col), axis=1)

                elif base_col in main_df.columns:
                    main_df[col] = main_df[base_col]
                elif next_col in main_df.columns:  # Add this case
                    main_df[col] = main_df[next_col]

            # Clean up temporary columns
            temp_columns = [col for col in main_df.columns if col.endswith((f'_{base_year}', f'_{next_year}'))]
            main_df = main_df.drop(columns=temp_columns)

        final_df = self.rename_and_retype_exam_level_columns(main_df)
        self.raw_variable_datasets_merged = final_df
        return main_df

    def process_demographics(self):
        """Final transformation for demographics data."""

        col_map = {
            "ResearchID": "research_id",
            "Gender": "gender",
            "DateOfBirth": "date_of_birth",
            "City": "city",
            "PostalCode": "postal_code",
            "State": "state",
            "Country": "country",
            "Education Level": "education_level",
            "Occupation": "occupation",
            "Active": 'active',
            "TobaccoUser": "tobacco_user",
            "Periodontal disease risk": "periodontal_disease_risk",
            "Past Periodontal Treatmen": "past_periodontal_treatment"
        }

        df = self.raw_variable_datasets_merged.rename(columns=col_map)
        desired_order = [
            "research_id",
            "gender",
            "date_of_birth",
            "city",
            "postal_code",
            "state",
            "country",
            "education_level",
            "occupation",
            "active",
            "tobacco_user",
            "past_periodontal_treatment",
            "periodontal_disease_risk"
        ]

        final_columns = [col for col in desired_order if col in df.columns]
        final_df = df[final_columns]

        self.raw_variable_datasets_final = final_df
        return final_df

    @staticmethod
    def update_value(row, col, next_col):
        """
        Helper for merge_demographic_datasets. If next_col has a value and it's different from current combined value, use next_col.
        """

        if pd.notna(row[next_col]) and row[col] != row[next_col]:
            return row[next_col]
        return row[col]