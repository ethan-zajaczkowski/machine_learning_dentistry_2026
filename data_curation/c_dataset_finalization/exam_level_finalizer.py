from data_curation.c_dataset_finalization.base_finalizer import BaseFinalizer


class ExamLevelFinalizer(BaseFinalizer):
    """
    Base class to convert combined exam_level dataset into integer ready dataset.
    """
    def __init__(self, variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_long_lat_coords, include_exam_type_bow):
        super().__init__("exam_level",  variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_long_lat_coords, include_exam_type_bow)

    def finalize_exam_level_dataset(self):
        """
        Finalize the exam_level dataset.
        """
        print("\n ===== Begin Curating 'final_exam_level.csv' Dataset By Transforming Columns To Int ===== \n")

        # Step 1: Finalize dataset
        self.finalize_dataset()

        # Step 2: Ready for export
        self.export_dataset()

        # Part 3: Save dataframe
        self.save_dataset_to_combined_folder()

        print("\n ===== Successfully Curated 'final_exam_level.csv' Dataset ===== \n")