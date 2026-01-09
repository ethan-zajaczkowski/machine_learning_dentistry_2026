import os
import time

import numpy as np
import pandas as pd

from functools import wraps

from data_curation.a_raw_variable_processing.raw_dataset_combiner.chart_general_dataset_combiner import ChartGeneralDatasetCombiner
from data_curation.a_raw_variable_processing.raw_dataset_combiner.base_dataset_combiner import BaseDatasetCombiner
from data_curation.a_raw_variable_processing.raw_dataset_combiner.demographics_dataset_combiner import DemographicsDatasetCombiner
from data_curation.a_raw_variable_processing.raw_dataset_combiner.site_var_dataset_combiner import SiteVarDatasetCombiner
from data_curation.a_raw_variable_processing.raw_dataset_combiner.tooth_var_dataset_combiner import ToothVarDatasetCombiner
from utils.constants import SITE_VARIABLES, TOOTH_VARIABLES, EXAM_IDENTIFIERS_WITHOUT_EXAM_TYPE
from utils.file_functions import save_csv_dataset, load_csv_dataset
from utils.paths import interim_folder_path


class BaseCurator:
    """
    Parent class for all raw variable curator classes.
    """

    def __init__(self, variable, raw_variable_folder):
        self.variable = variable
        self.raw_variable_folder_path = raw_variable_folder
        self.raw_variable_datasets_curator = self.determine_dataset_combiner()
        self.interim_folder_path = interim_folder_path
        self.interim_variable_dataset = None

    def determine_dataset_combiner(self):
        """
        Determine if self.raw_variable_datasets_curator uses SiteVarDatasetCombiner or ToothVarDatasetCombiner
        """
        if self.variable in SITE_VARIABLES:
            return SiteVarDatasetCombiner(self.variable, self.load_all_files())
        elif self.variable in TOOTH_VARIABLES + ["index"]:
            return ToothVarDatasetCombiner(self.variable, self.load_all_files())
        elif self.variable == "chart_general":
            return ChartGeneralDatasetCombiner(self.variable, self.load_all_files())
        elif self.variable == "demographics":
            return DemographicsDatasetCombiner(self.variable, self.load_all_files())
        else:
            return BaseDatasetCombiner(self.variable, self.load_all_files())

    def load_all_files(self):
        """
        Load all files from the folder as a pd ExcelFile and store in self.raw_variable_files_list.
        """

        files = []
        for filename in os.listdir(self.raw_variable_folder_path):
            file_path = os.path.join(self.raw_variable_folder_path, filename)
            try:
                file = pd.ExcelFile(file_path, engine="openpyxl")
                files.append(file)
            except Exception as e:
                continue

        return files

    def save_dataset_to_interim_folder(self):
        """
        Save self.raw_variable_interim_dataset to the interim folder.
        """
        filename = f"interim_{self.variable}.csv"
        save_csv_dataset(self.interim_folder_path, self.raw_variable_datasets_curator.get_raw_variable_datasets_final(), filename)
        print(f"\n ===== Finished combining datasets for {self.variable} ===== \n")

    def load_dataset_from_interim_folder(self):
        """
        Load variable interim folder from the b_interim folder.
        """
        file = f"interim_{self.variable}.csv"
        filepath = self.interim_folder_path / file
        interim_variable_dataset = load_csv_dataset(filepath)

        self.interim_variable_dataset = interim_variable_dataset
        return interim_variable_dataset