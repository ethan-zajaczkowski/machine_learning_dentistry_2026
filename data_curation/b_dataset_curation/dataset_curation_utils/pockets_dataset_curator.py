import pandas as pd

from data_curation.b_dataset_curation.dataset_curation_utils.base_analysis import BaseAnalysis

class PocketsDatasetCurator(BaseAnalysis):
    """
    Class that allows for modifications based on pockets columns.
    """
    def __init__(self, curated_dataset):
        super().__init__(curated_dataset)

    def filter_pockets_dataset(self):
        """
        Main function to cut down the dataset only to those with pockets exam level data
        """
        # Part 1: Filter on exams with pockets data only
        self.get_pockets_only_subset()

        # Part 2: Final modifications
        self.curated_dataset['research_id'] = pd.to_numeric(self.curated_dataset['research_id'])
        self.curated_dataset = self.curated_dataset.sort_values(by=['research_id', 'exam_date'])

        return self.curated_dataset

    def get_pockets_only_subset(self):
        """
        Function to filter only on exams with some pockets data
        """
        # Part 1: Remove exams without pockets data
        df_subset = self.curated_dataset[self.curated_dataset[self.pockets_cols].notna().any(axis=1)]
        print(f' - Rows after removing exams without pockets data: {len(df_subset)}')

        # Part 2: Remove rows where all pocket columns are the string 'missing'
        all_missing_string = (df_subset[self.pockets_cols] == 'missing').all(axis=1)
        df_subset = df_subset[~all_missing_string]
        print(f' - Rows after removing exams with only "missing" in pocket rows: {len(df_subset)}')

        print(f'Rows after filtering: {len(df_subset)}')
        print(f'Rows removed: {len(self.curated_dataset) - len(df_subset)}')

        self.curated_dataset = df_subset
        return df_subset

    def final_pockets_modifications(self):
        """

        """
        pass


    def get_3mm_4mm_pockets_exams(self):
        """
        Split dataset into 3mm/4mm exams and non-3mm/4mm exams
        """
        # Rows that contain '3mm' or '4mm'
        mask = self.curated_dataset['exam_type'].str.contains('3mm|4mm', na=False)

        df_3mm_4mm = self.curated_dataset[mask]
        df_complement = self.curated_dataset[~mask]

        return df_3mm_4mm, df_complement