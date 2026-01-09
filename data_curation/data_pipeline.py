### ----- Libraries ----- ###
import time

from data_curation.a_raw_variable_processing.raw_variable_curation_pipeline import RawVariableCurationPipeline
from data_curation.a_raw_variable_processing.variable_curation.chart_restore_curator import ChartRestoreCurator
from data_curation.b_dataset_curation.exam_level_dataset_curator import ExamLevelDatasetCurator
from data_curation.b_dataset_curation.tooth_level_dataset_curator import ToothLevelDatasetCurator
from data_curation.c_dataset_finalization.exam_level_finalizer import ExamLevelFinalizer
from data_curation.c_dataset_finalization.tooth_level_finalizer import ToothLevelFinalizer

### ----- Variables ----- ###
# - Include all the variables you want in your dataset. Ensure you divide them by tooth level variables (i.e. mobility) and site level variables (i.e. pockets)

tooth_level_variables = ['furcation', 'mag', 'mobility']
site_level_variables = ['bleeding', 'pocket', 'recession', 'suppuration']
variable_list = sorted(tooth_level_variables + site_level_variables)

### ----- Dataset Settings ----- ###
# - All the options and settings you want to include in the dataframe.
#
# 1. include_wisdom_teeth:
#    - Determine whether to include the wisdom teeth (18, 28, 48, 38) in the dataset
#      --> True includes them
#      --> False will remove them
#
# 2. include_exam_level_aggregate_values:
#    - Determine whether to include aggregate values in the dataset. These are values like number of teeth in the exam
#      (num_of_teeth), number of sites in the exam (num_of_sites), number of teeth that have bleeding (num_of_bleeding_teeth),
#      number of sites that have recessions (num_of_recession_sites), etc.
#    - Please note that the "missing" columns are a bit buggy based on new research into the definition of "missing" for
#      a tooth, in particular, if tXX_status has "missing" (where XX is the tooth number), then it will add 1 to the
#      variable "num_of_missing_teeth". However, we now know that the defintion of "missing" does not strictly imply
#      the tooth was missing, especially because BlueCross defines "missing" as a tooth that is coverable by insurance,
#      which includes cases where the tooth is decayed.
#      --> True includes them
#      --> False will remove them
#
# 3. index_values:
#    - Determine how you want to add index columns (pcnt_of_bleeding_teeth, pct_of_plaque, etc.)
#      --> None will completely omit them
#      --> "from_source" will report the index as stated from the dataset source
#      --> "calculate" will recalculate them using the include_exam_level_aggregate_values. This requires include_exam_level_aggregate_values to be true.
#
# 4. include_long_lat_coords:
#    - Determine how you want to deal with the longitude and latitude values of patients. The system will take address
#      columns ('city', 'postal_code', 'state', 'country'), and turn them into longitude and latitude coordinates using
#      the MapBox API. Since this requires tokens for every use, I have already curated longitude and latitude
#      coordinates for each patient at up to 2024, and they are saved in a csv located at: data/a_data_curation_pipeline/other/addresses_as_lat_and_long.csv.
#      However, if you want to add more patients to the dataset in the future, the system has the ability to retrieve
#      their new longitude and latitude coordinates as well. You will need to provide your own MapBox API Key (put this
#      in the file text_processing/constants.py, and provide your own MapBox API key as a string). The longitude and lattitude keys
#      are used in the patient level imputation, specifically to find the median income of the patient's sign-up address.
#      --> False will just remove all the address columns and won't add latitude and longitude columns
#      --> 'preload' will add latitude and longitude from csv (doesn't require API key since it's already in csv)
#      --> 'update' will use latitude and longitude from csv but for every new patient, it will find their latitude and
#                    longitude from the MapBox API and save it back to the csv (if there is a new patient, i.e. you are
#                    adding a new year's worth of information, then it will require a MapBox API key)
#      --> 'recalculate' will find the latitude and longitude coordinates of every patient from scratch (requires key)
#
# 5. include_restoration_notes:
#    - For the column include_restoration_notes, determine whether to keep this column or remove it
#      --> True includes this column
#      --> False will remove this column
#
# 6. include_exam_type_bow:
#    - For the column exam_type, turn the column into a bag of words, removing the original column and replacing it
#      with a sparse matrix instead
#      --> True includes BOWs
#      --> False will not include BOWs but will still remove exam_type column

compress_restore_columns = True

include_wisdom_teeth = False
include_exam_level_aggregate_values = False
index_values = "from_source"
include_long_lat_coords = False
include_restoration_notes = True
include_exam_type_bow = False

start_time = time.time()

# Part 1: Take original datasets and for each variable, combine them into their respective dataframes.
raw_variable_pipeline = RawVariableCurationPipeline(compress_restore_columns)
raw_variable_pipeline.start_curation()

# Part 2: Take the seperated variable datasets and combine them into exam, tooth, and site level dataframes.
exam_level_dataset_curator = ExamLevelDatasetCurator(variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_exam_level_aggregate_values, index_values, include_restoration_notes)
exam_level_dataset_curator.curate_exam_level_dataset()

tooth_level_dataset_curator = ToothLevelDatasetCurator(variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_exam_level_aggregate_values, index_values, include_restoration_notes)
tooth_level_dataset_curator.curate_tooth_level_dataset()

# Part 3: Take the combined datasets for  exam, tooth, and site level and transform them into final dataframes ready for exploratory_data_analysis.
exam_level_finalizer = ExamLevelFinalizer(variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_long_lat_coords, include_exam_type_bow)
exam_level_finalizer.finalize_exam_level_dataset()

tooth_level_finalizer = ToothLevelFinalizer(variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_long_lat_coords, include_exam_type_bow)
tooth_level_finalizer.finalize_tooth_level_dataset()

end_time = time.time()
execution_time = end_time - start_time
print(f"Execution time: {execution_time / 60:.4f} minutes")