from data_curation.a_raw_variable_processing.raw_dataset_combiner.chart_restore_dataset_combiner import ChartRestoreDatasetCombiner
from data_curation.a_raw_variable_processing.variable_curation.base_curator import BaseCurator
from utils.paths import raw_chart_restore_folder_path


class ChartRestoreCurator(BaseCurator):
    """
    A class for combining all chart_restore related datasets into one dataset ready for exploratory_data_analysis.
    """

    def __init__(self, compress_restore):
        super().__init__("chart_restore", raw_chart_restore_folder_path)
        self.raw_variable_datasets_curator = ChartRestoreDatasetCombiner(self.variable, self.load_all_files(), compress_restore)

    def process_chart_restore_datasets(self):
        """
        Main function to process chart_restore
        """
        print(f"\n ===== Combining {self.variable} datasets ===== \n")
        self.raw_variable_datasets_curator.extract_all_sheets()
        self.raw_variable_datasets_curator.merge_chart_variables()
        self.raw_variable_datasets_curator.process_chart_restore()
        self.save_dataset_to_interim_folder()