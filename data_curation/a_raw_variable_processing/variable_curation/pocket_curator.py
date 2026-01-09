from data_curation.a_raw_variable_processing.variable_curation.base_curator import BaseCurator
from utils.paths import raw_pockets_folder_path


class PocketCurator(BaseCurator):
    """
    A class for combining all pockets related datasets into one dataset ready for exploratory_data_analysis.
    """

    def __init__(self):
        super().__init__("pocket", raw_pockets_folder_path)

    def process_pocket_datasets(self):
        print(f"\n ===== Combining {self.variable} datasets ===== \n")
        self.raw_variable_datasets_curator.extract_maxillary_and_mandibular_sheets()
        self.raw_variable_datasets_curator.merge_maxillary_and_mandibular_sheets()
        self.raw_variable_datasets_curator.merged_maxillary_and_mandibular_df_to_interim_df()
        self.save_dataset_to_interim_folder()