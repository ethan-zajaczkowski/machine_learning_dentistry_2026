from data_curation.a_raw_variable_processing.variable_curation.base_curator import BaseCurator
from utils.paths import raw_demographics_folder_path


class DemographicsCurator(BaseCurator):
    """
    A class for combining all demographics related datasets into one dataset ready for exploratory_data_analysis.
    """

    def __init__(self):
        super().__init__("demographics", raw_demographics_folder_path)

    def process_demographics_datasets(self):
        print(f"\n ===== Combining {self.variable} datasets ===== \n")
        self.raw_variable_datasets_curator.extract_all_sheets()
        self.raw_variable_datasets_curator.modify_demographics_sheets()
        self.raw_variable_datasets_curator.merge_demographic_sheets()
        self.raw_variable_datasets_curator.process_demographics()
        self.save_dataset_to_interim_folder()