from data_curation.a_raw_variable_processing.variable_curation.base_curator import BaseCurator
from utils.paths import raw_mobility_furcation_index_mag_folder_path


class MagCurator(BaseCurator):
    """
    A class for combining all mag related datasets into one dataset ready for exploratory_data_analysis.
    """

    def __init__(self):
        super().__init__("mag", raw_mobility_furcation_index_mag_folder_path)

    def process_mag_datasets(self):
        print(f"\n ===== Combining {self.variable} datasets ===== \n")
        self.raw_variable_datasets_curator.extract_variable_sheets()
        self.raw_variable_datasets_curator.merge_all_sheets()
        self.raw_variable_datasets_curator.save_pre_processed_merged_or_concatenated_variable()
        self.raw_variable_datasets_curator.process_mag()
        self.save_dataset_to_interim_folder()