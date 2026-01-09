from data_curation.a_raw_variable_processing.variable_curation.base_curator import BaseCurator
from utils.paths import raw_recessions_folder_path


class RecessionCurator(BaseCurator):
    """
    A class for combining all recessions related datasets into one dataset ready for exploratory_data_analysis.
    """

    def __init__(self):
        super().__init__("recession", raw_recessions_folder_path)

    def process_recession_datasets(self):
        print(f"\n ===== Combining {self.variable} datasets ===== \n")
        self.raw_variable_datasets_curator.extract_maxillary_and_mandibular_sheets()
        self.raw_variable_datasets_curator.merge_maxillary_and_mandibular_sheets()
        self.raw_variable_datasets_curator.merged_maxillary_and_mandibular_df_to_interim_df()
        self.save_dataset_to_interim_folder()