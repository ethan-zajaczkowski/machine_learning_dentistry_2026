import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

from data_curation.a_raw_variable_processing.variable_curation.base_curator import BaseCurator
from utils.constants import EXAM_COLUMNS_WITH_CHART_TITLE, EXAM_IDENTIFIERS_WITHOUT_EXAM_TYPE
from utils.file_functions import load_csv_dataset
from utils.paths import raw_suppuration_folder_path, interim_folder_path
from utils.tooth_ordering_logic import generate_tooth_site_surface_column_names


class SuppurationCurator(BaseCurator):
    """
    A class for combining all suppuration related datasets into one dataset ready for exploratory_data_analysis.
    """

    def __init__(self):
        super().__init__("suppuration", raw_suppuration_folder_path)

    def process_suppuration_datasets(self):
        print(f"\n ===== Combining {self.variable} datasets ===== \n")
        self.raw_variable_datasets_curator.extract_maxillary_and_mandibular_sheets()
        self.raw_variable_datasets_curator.concatenate_maxillary_and_mandibular_sheets()
        self.raw_variable_datasets_curator.concatenated_maxillary_and_mandibular_df_to_interim_df()
        self.save_dataset_to_interim_folder()