from data_curation.a_raw_variable_processing.variable_curation.base_curator import BaseCurator
from utils.paths import raw_bleeding_folder_path

class BleedingCurator(BaseCurator):
    """
    A class for combining all bleeding related datasets into one dataset ready for exploratory_data_analysis.
    """

    def __init__(self):
        super().__init__("bleeding", raw_bleeding_folder_path)

    def process_bleeding_datasets(self):
        """
        Main function to process bleeding.
        """
        print(f"\n ===== Combining {self.variable} datasets ===== \n")
        self.raw_variable_datasets_curator.extract_maxillary_and_mandibular_sheets()
        self.raw_variable_datasets_curator.concatenate_maxillary_and_mandibular_sheets()
        self.raw_variable_datasets_curator.concatenated_maxillary_and_mandibular_df_to_interim_df()
        self.save_dataset_to_interim_folder()
