from data_curation.a_raw_variable_processing.variable_curation.base_curator import BaseCurator
from utils.paths import raw_chart_perio_path

class PlaqueCurator(BaseCurator):
    """
    A class for combining all plaque related datasets into one dataset ready for exploratory_data_analysis.
    - It is retrieved from the chart_perio dataset.
    """

    def __init__(self):
        super().__init__("plaque", raw_chart_perio_path)

    def process_plaque_datasets(self):
        """
        Main function to process plaque.
        """
        self.raw_variable_datasets_curator.extract_all_sheets()
        self.raw_variable_datasets_curator.merge_chart_variables()
        self.raw_variable_datasets_curator.process_plaque()
        self.save_dataset_to_interim_folder()