from data_curation.a_raw_variable_processing.raw_dataset_combiner.tooth_var_dataset_combiner import ToothVarDatasetCombiner
from data_curation.a_raw_variable_processing.variable_curation.base_curator import BaseCurator
from utils.paths import raw_chart_endo_path


class ChartEndoCurator(BaseCurator):
    """
    A class for combining all endodontic related datasets into one dataset ready for exploratory_data_analysis.
    - It is retrieved from the chart_endo dataset.
    """

    def __init__(self):
        super().__init__("chart_endo", raw_chart_endo_path)
        self.raw_variable_datasets_curator = ToothVarDatasetCombiner(self.variable, self.load_all_files())

    def process_endodontics_datasets(self):
        """
        Main function to process endodontics.
        """
        self.raw_variable_datasets_curator.extract_all_sheets()
        self.raw_variable_datasets_curator.merge_chart_variables()
        self.raw_variable_datasets_curator.process_endodontics()
        self.save_dataset_to_interim_folder()