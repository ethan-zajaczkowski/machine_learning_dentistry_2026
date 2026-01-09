from data_curation.c_dataset_finalization.base_finalizer import BaseFinalizer


class ToothLevelFinalizer(BaseFinalizer):
    """

    """
    def __init__(self, variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_long_lat_coords, include_exam_type_bow):
        super().__init__("tooth_level", variable_list, tooth_level_variables, site_level_variables, include_wisdom_teeth, include_long_lat_coords, include_exam_type_bow)

    def finalize_tooth_level_dataset(self):
        """
        Finalize the tooth_level dataset
        """
        print("\n ===== Begin Curating 'final_tooth_level' Dataset By Transforming Columns To Int ===== \n")

        # Part 1: Finalize the dataset
        self.finalize_dataset()

        # Part 2: Apply BOWs on tooth_name
        self.apply_bag_of_words("tooth_name", "in_place")

        # Step 3: Ready for export
        self.export_dataset()

        # Part 4: Save dataframe
        self.save_dataset_to_combined_folder()

        print("\n ===== Successfully Curated 'final_tooth_level.csv' Dataset ===== \n")