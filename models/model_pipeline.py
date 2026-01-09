from imputation.imputation_interface import ImputationInterface

mice_single_imputation = ImputationInterface("exam_level", "local", "mice_single_imputation")
mice_single_imputation.impute_dataset()
print("hi")