from data_curation.a_raw_variable_processing.variable_curation.bleeding_curator import BleedingCurator
from data_curation.a_raw_variable_processing.variable_curation.chart_endo_curator import ChartEndoCurator
from data_curation.a_raw_variable_processing.variable_curation.chart_general_curator import ChartGeneralCurator
from data_curation.a_raw_variable_processing.variable_curation.chart_restore_curator import ChartRestoreCurator
from data_curation.a_raw_variable_processing.variable_curation.demographics_curator import DemographicsCurator
from data_curation.a_raw_variable_processing.variable_curation.furcation_curator import FurcationCurator
from data_curation.a_raw_variable_processing.variable_curation.index_curator import IndexCurator
from data_curation.a_raw_variable_processing.variable_curation.mag_curator import MagCurator
from data_curation.a_raw_variable_processing.variable_curation.mobility_curator import MobilityCurator
from data_curation.a_raw_variable_processing.variable_curation.plaque_curator import PlaqueCurator
from data_curation.a_raw_variable_processing.variable_curation.pocket_curator import PocketCurator
from data_curation.a_raw_variable_processing.variable_curation.recession_curator import RecessionCurator
from data_curation.a_raw_variable_processing.variable_curation.suppuration_curator import SuppurationCurator

class RawVariableCurationPipeline:

    def __init__(self, compress_restore):
        """
        Initialize a raw variable pipeline class to begin curating variables.
        """
        ## ----- Settings ----- ##
        self.compress_restore = compress_restore

        ## ----- Variables To Curate ----- ##
        self.bleeding_curator = BleedingCurator()
        self.chart_endo_curator = ChartEndoCurator()
        self.chart_general_curator = ChartGeneralCurator()
        self.chart_restore_curator = ChartRestoreCurator(self.compress_restore)
        self.demographics_curator = DemographicsCurator()
        self.furcation_curator = FurcationCurator()
        self.index_curator = IndexCurator()
        self.mag_curator = MagCurator()
        self.mobility_curator = MobilityCurator()
        self.pockets_curator = PocketCurator()
        self.recessions_curator = RecessionCurator()
        self.suppuration_curator = SuppurationCurator()

    def start_curation(self):
        """
        Take downloaded datasets for each variable and combine them into their respective variable datasets.

        Precondition: All required raw datasets are in data/a_data_curation_pipeline/a_raw/...
        """
        self.bleeding_curator.process_bleeding_datasets()
        self.chart_endo_curator.process_endodontics_datasets()
        self.chart_general_curator.process_chart_general_datasets()
        self.chart_restore_curator.process_chart_restore_datasets()
        self.demographics_curator.process_demographics_datasets()
        self.furcation_curator.process_furcation_datasets()
        self.index_curator.process_index_datasets()
        self.mag_curator.process_mag_datasets()
        self.mobility_curator.process_mobility_datasets()
        self.pockets_curator.process_pocket_datasets()
        self.recessions_curator.process_recession_datasets()
        self.suppuration_curator.process_suppuration_datasets()