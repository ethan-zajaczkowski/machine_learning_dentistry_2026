from data_curation.a_raw_variable_processing.variable_curation.base_curator import BaseCurator
from utils.paths import raw_mobility_furcation_index_mag_folder_path


class IndexCurator(BaseCurator):
    """
    A class for combining all index related datasets into one dataset ready for exploratory_data_analysis.
    """

    def __init__(self):
        super().__init__("index", raw_mobility_furcation_index_mag_folder_path)

    def process_index_datasets(self):
        print(f"\n ===== Combining {self.variable} datasets ===== \n")
        self.raw_variable_datasets_curator.extract_variable_sheets()
        self.raw_variable_datasets_curator.merge_all_sheets()
        self.raw_variable_datasets_curator.save_pre_processed_merged_or_concatenated_variable()
        self.raw_variable_datasets_curator.process_index()
        self.save_dataset_to_interim_folder()