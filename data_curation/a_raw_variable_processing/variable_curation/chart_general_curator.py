from data_curation.a_raw_variable_processing.raw_dataset_combiner.chart_general_dataset_combiner import ChartGeneralDatasetCombiner
from data_curation.a_raw_variable_processing.variable_curation.base_curator import BaseCurator
from utils.paths import raw_chart_general_missing_folder_path

class ChartGeneralCurator(BaseCurator):
    """
    A class for combining all chart_general related datasets into one dataset ready for exploratory_data_analysis.
    """

    def __init__(self):
        super().__init__("chart_general", raw_chart_general_missing_folder_path)
        self.raw_variable_datasets_curator = ChartGeneralDatasetCombiner(self.variable, self.load_all_files())

    def process_chart_general_datasets(self):
        """
        Main function to process chart_general.
        """
        print(f"\n ===== Combining {self.variable} datasets ===== \n")
        self.raw_variable_datasets_curator.extract_all_sheets()
        self.raw_variable_datasets_curator.modify_chart_general_sheets()
        self.raw_variable_datasets_curator.merge_chart_variables()
        self.raw_variable_datasets_curator.process_chart_general()
        self.save_dataset_to_interim_folder()

if __name__ == "__main__":
    x = ChartGeneralCurator()
    x.process_chart_general_datasets()