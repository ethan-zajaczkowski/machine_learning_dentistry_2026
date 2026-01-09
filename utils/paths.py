from pathlib import Path

# Project Root
project_root_path = Path(__file__).parents[1]

# Data Folder Path
data_folder_path = project_root_path / "data"

# Data Curation Folder Path
a_data_curation_pipeline_folder_path = data_folder_path / "a_data_curation_pipeline"
b_analysis_datasets = data_folder_path / "b_analysis_datasets"
c_imputed_datasets_folder_path = data_folder_path / "c_imputed_datasets"

### ----- a_data_curation_pipeline ----- ###

# Sub Data Paths
raw_folder_path = a_data_curation_pipeline_folder_path / "a_raw"
interim_folder_path = a_data_curation_pipeline_folder_path / "b_interim"
combined_folder_path = a_data_curation_pipeline_folder_path / "c_combined"
final_folder_path = a_data_curation_pipeline_folder_path / "d_final"
other_folder_path = a_data_curation_pipeline_folder_path / "other"

# Raw Datasets Paths
raw_bleeding_folder_path = raw_folder_path / "bleeding"
raw_chart_endo_path = raw_folder_path / "chart_endo"
raw_chart_general_missing_folder_path = raw_folder_path / "chart_general_missing"
raw_chart_perio_path = raw_folder_path / "chart_perio"
raw_chart_restore_folder_path = raw_folder_path / "chart_restore"
raw_demographics_folder_path = raw_folder_path / "demographics"
raw_mobility_furcation_index_mag_folder_path = raw_folder_path / "mobility_furcation_index_mag"
raw_pockets_folder_path = raw_folder_path / "pocket"
raw_recessions_folder_path = raw_folder_path / "recession"
raw_suppuration_folder_path = raw_folder_path / "suppuration"

# Other Paths
addresses_as_lat_and_long_csv = other_folder_path / "addresses_as_lat_and_long.csv"

### ----- b_analysis_datasets ----- ###

# Sub Data Paths
teeth_related_folder = b_analysis_datasets / "teeth_related"

# Sub Data Paths
pre_processed_variable_datasets_folder = b_analysis_datasets / "pre_processed_variable_datasets"
missing_state_analysis_folder = b_analysis_datasets / "missing_state_analysis"

### ----- c_imputed_datasets ----- ###

research_id_imputation_folder_path = c_imputed_datasets_folder_path / "a_research_id_imputation"
complete_imputation_folder_path = c_imputed_datasets_folder_path / "b_complete_imputation"