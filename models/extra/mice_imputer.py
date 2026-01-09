from rpy2.robjects import pandas2ri, r, globalenv
from rpy2.robjects.packages import importr
from contextlib import contextmanager

from utils.tooth_ordering_logic import generate_tooth_site_surface_column_names


class MiceImputation:
    """

    """
    def __init__(self, non_imputed_dataset, dataset_level, imputation_type, random_state):
        """
        :param non_imputed_dataset: the dataset being imputed
        :param dataset_level: exam, tooth or site
        :param imputation_type: single (1 dataset) or multiple (10 datasets)
        :param random_state: seed
        """
        self.non_imputed_dataset = non_imputed_dataset
        self.dataset_level = dataset_level
        self.imputation_type = imputation_type
        self.random_state = random_state
        self.survival_analysis_cols = ['time_elapsed', 'time_from_previous_exam', 'time_interval_start', 'time_interval_end']
        self.missing_cols = self.get_missing_columns()
        self.patient_level_cols = ["gender", "occupation", "active", "tobacco_user", "past_periodontal_treatment"]
        self.tooth_level_cols = self.get_tooth_level_cols()
        self.imputed_dataset = None

    def get_missing_columns(self):
        """
        Return the columns with missing_status in them.
        """
        return [col for col in self.non_imputed_dataset.columns if 'missing_status' in col]

    def get_tooth_level_cols(self):
        """
        Return the tooth level columns that need imputation.
        """
        tooth_cols = generate_tooth_site_surface_column_names("tooth_level")
        dataset_cols = self.non_imputed_dataset.columns.tolist()

        tooth_level_cols = ["pct_of_plaque_sites"] + [
            dataset_col for tooth_col in tooth_cols
            for dataset_col in dataset_cols
            if tooth_col in dataset_col and "_missing_status" not in dataset_col
        ]

        return tooth_level_cols

    def impute_dataset(self):
        """
        Main function to impute the dataset.
        """
        self.hierarchical_jomo_imputation()

    from contextlib import contextmanager
    from rpy2.robjects import pandas2ri, r, globalenv
    from rpy2.robjects.packages import importr

    from contextlib import contextmanager
    from rpy2.robjects import pandas2ri, r, globalenv
    from rpy2.robjects.packages import importr

    def hierarchical_jomo_imputation(self):
        """
        Use R's jomo for hierarchical imputation with support for categorical variables
        """
        print("Starting hierarchical JOMO imputation...")
        print(f"Dataset level: {self.dataset_level}")
        print(f"Imputation type: {self.imputation_type}")
        print(f"Random state: {self.random_state}")

        # Check unique values of patient-level columns to confirm data types
        excluded_columns = self.survival_analysis_cols[1:] + self.missing_cols
        columns_for_imputation = [col for col in self.non_imputed_dataset.columns if col not in excluded_columns]
        imputation_data = self.non_imputed_dataset[columns_for_imputation].copy()
        available_patient_cols = [col for col in self.patient_level_cols if col in imputation_data.columns]
        for col in available_patient_cols:
            print(f"Unique values in {col}: {imputation_data[col].unique()}")

        # Define a context manager for pandas2ri conversion
        @contextmanager
        def pandas2ri_context():
            with pandas2ri.converter.context():
                yield

        try:
            # Import R packages
            jomo = importr('jomo')
            base = importr('base')
        except Exception as e:
            print(f"Error importing R packages: {e}")
            return

        # Use the pandas2ri conversion context
        with pandas2ri_context():
            try:
                # Convert Pandas DataFrame to R data frame explicitly
                r_data = pandas2ri.py2rpy(imputation_data)
                globalenv['full_data'] = r_data

                # Ensure patient and tooth columns exist in the imputation data
                available_tooth_cols = [col for col in self.tooth_level_cols if col in imputation_data.columns]

                print(f"Available patient-level columns ({len(available_patient_cols)}): {available_patient_cols}")
                print(f"Available tooth-level columns ({len(available_tooth_cols)}): {available_tooth_cols[:10]}...")

                # Format columns for R script
                patient_cols_r = ", ".join([f"'{col}'" for col in available_patient_cols])
                tooth_cols_r = ", ".join([f"'{col}'" for col in available_tooth_cols])

                # Use nimp = 2 for multiple imputation
                nimp = 2

                print(f"Number of imputations (nimp): {nimp}")
                print("Preparing R script for JOMO...")

                # Create R script with jomo for mixed continuous and categorical variables
                r_script = f"""
                library(jomo)
                set.seed({self.random_state})

                cat("R: Starting JOMO imputation...\\n")
                cat("R: Dataset dimensions:", dim(full_data), "\\n")
                cat("R: jomo package version:", packageVersion('jomo'), "\\n")

                # Create sequential cluster numbers
                research_ids <- unique(full_data$research_id)
                full_data$cluster_num <- match(full_data$research_id, research_ids)

                # Patient-level aggregation
                patient_cols <- c({patient_cols_r})
                patient_data <- aggregate(full_data[, patient_cols, drop=FALSE],
                                         by=list(research_id=full_data$research_id),
                                         FUN=function(x) {{
                                             non_na = x[!is.na(x)]
                                             if(length(non_na) > 0) non_na[1] else NA
                                         }})

                # Sort to match cluster order
                patient_data <- patient_data[match(research_ids, patient_data$research_id), ]

                cat("R: Patient data aggregated, dimensions:", dim(patient_data), "\\n")
                cat("R: Number of unique research_ids in full_data:", length(unique(full_data$research_id)), "\\n")
                cat("R: Number of rows in patient_data:", nrow(patient_data), "\\n")
                if (length(unique(full_data$research_id)) != nrow(patient_data)) {{
                  stop("Mismatch between unique research_ids and patient_data rows")
                }}

                # Define columns for imputation
                tooth_cols <- c({tooth_cols_r})

                # Level-1 (tooth-level) variables (assuming continuous)
                Y.l1 = full_data[, tooth_cols, drop=FALSE]

                # Level-2 (patient-level) variables: all categorical
                Y.l2.cat = patient_data[, c('gender', 'occupation', 'active', 'tobacco_user', 'past_periodontal_treatment'), drop=FALSE]
                Y.l2.cat = as.data.frame(lapply(Y.l2.cat, as.factor))  # Convert to factors
                Y.l2.con = NULL  # No continuous patient-level variables
                Y.l2.numcat = c(2, 112, 2, 2, 2)  # Number of categories for gender, occupation, active, tobacco_user, past_periodontal_treatment

                cat("R: Missing values in Y.l2.cat:\\n")
                print(colSums(is.na(Y.l2.cat)))
                cat("R: Levels in Y.l2.cat:\\n")
                print(lapply(Y.l2.cat, levels))

                # Create minimal intercept-only predictor matrices
                X.l1 = matrix(1, nrow = nrow(Y.l1), ncol = 1)
                X.l2 = matrix(1, nrow = nrow(patient_data), ncol = 1)

                cat("R: Y.l1 dimensions:", dim(Y.l1), "\\n")
                cat("R: Y.l2.cat dimensions:", dim(Y.l2.cat), "\\n")
                cat("R: X.l1 dimensions:", dim(X.l1), "\\n")
                cat("R: X.l2 dimensions:", dim(X.l2), "\\n")
                cat("R: Unique clusters in clus:", length(unique(full_data$cluster_num)), "\\n")
                if (length(unique(full_data$cluster_num)) != nrow(patient_data)) {{
                  stop("Mismatch between unique clusters and patient_data rows")
                }}

                # Run jomo for two-level imputation
                jomo_result = jomo(Y.con = Y.l1, Y2.cat = Y.l2.cat, Y2.numcat = Y.l2.numcat,
                                   X = X.l1, X2 = X.l2, clus = full_data$cluster_num,
                                   nburn = 1000, nbetween = 500, nimp = {nimp})

                # Extract first imputation
                imputed_data = jomo_result[jomo_result$Imputation == 1, ]
                imputed_data$research_id = full_data$research_id

                cat("R: Extracted imputation 1, dimensions:", dim(imputed_data), "\\n")
                """

                print("Executing R script...")
                r(r_script)
                print("Converting R result back to Pandas...")

                # Convert R result back to Pandas
                imputed_subset = pandas2ri.rpy2py(r['imputed_data'])

                # Merge imputed data back with excluded columns
                if imputed_subset is not None and len(imputed_subset) > 0:
                    print(f"Imputed subset shape: {imputed_subset.shape}")
                    print("Merging with excluded columns...")

                    excluded_data = self.non_imputed_dataset[excluded_columns]
                    result = imputed_subset.merge(excluded_data, on='research_id', how='left')

                    print("Imputation completed successfully!")
                    print(f"Original shape: {self.non_imputed_dataset.shape}")
                    print(f"Final imputed shape: {result.shape}")
                    print(f"Excluded columns: {excluded_columns}")

                    missing_before = self.non_imputed_dataset.isna().sum().sum()
                    missing_after = result.isna().sum().sum()
                    print(f"Missing values before: {missing_before}")
                    print(f"Missing values after: {missing_after}")
                    print(f"Missing values reduced by: {missing_before - missing_after}")

                    self.imputed_dataset = result
                else:
                    print("Imputation returned empty result, using original data")
                    self.imputed_dataset = self.non_imputed_dataset

            except Exception as e:
                print(f"Error running R script or conversion: {e}")
                print(f"Error type: {type(e).__name__}")
                print(f"\nAvailable patient columns: {available_patient_cols}")
                print(f"Available tooth columns: {len(available_tooth_cols)} total")
                print("\nFalling back to original dataset without imputation")
                self.imputed_dataset = self.non_imputed_dataset
                import traceback
                traceback.print_exc()

    def get_imputation_summary(self):
        """
        Get summary statistics about the imputation
        """
        if self.imputed_dataset is None:
            return "No imputation performed yet"

        original_missing = self.non_imputed_dataset.isna().sum().sum()
        imputed_missing = self.imputed_dataset.isna().sum().sum()

        summary = {
            'original_shape': self.non_imputed_dataset.shape,
            'imputed_shape': self.imputed_dataset.shape,
            'original_missing': original_missing,
            'imputed_missing': imputed_missing,
            'missing_reduced': original_missing - imputed_missing,
            'dataset_level': self.dataset_level,
            'imputation_type': self.imputation_type,
            'random_state': self.random_state
        }

        return summary