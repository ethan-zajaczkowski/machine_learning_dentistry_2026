import pandas as pd

from utils.file_functions import save_csv_dataset
from utils.paths import pre_processed_variable_datasets_folder
from utils.constants import EXAM_COLUMNS_WITH_CHART_TITLE, EXAM_COLUMNS
from utils.tooth_ordering_logic import generate_teeth_order, generate_tooth_site_surface_column_names, \
    process_plaque_value


class BaseDatasetCombiner:
    """
    Class that takes all individual datasets for a raw variable and merges them into one dataset ready for exploratory_data_analysis
    """

    def __init__(self, variable, raw_variable_datasets_list):

        ## ----- Variables ----- ##
        self.variable = variable
        self.raw_variable_datasets_list = raw_variable_datasets_list

        ## ----- Tooth Mapping Related ----- ##
        tooth_order = generate_teeth_order()
        self.q1_teeth = tooth_order['upper_right']
        self.q2_teeth = tooth_order['upper_left']
        self.q3_teeth = tooth_order['lower_right']
        self.q4_teeth = tooth_order['lower_left']
        self.maxillary_teeth = tooth_order['maxillary']
        self.mandibular_teeth = tooth_order['mandibular']
        self.tooth_order = tooth_order['complete']

        ## ----- Datasets ----- ##
        self.raw_variable_datasets_list_or_dict = None
        self.raw_variable_datasets_merged = None
        self.raw_variable_datasets_final = None

    ### ----- Init Functions ----- ###

    @staticmethod
    def get_teeth_order():
        """
        Get the maxillary and mandibular teeth as lists.
        """
        return generate_teeth_order()

    ### ----- Getters ----- ###

    def get_raw_variable_datasets_final(self):
        """
        Return self.raw_variable_datasets_final (the final combined interim dataset).
        """
        return self.raw_variable_datasets_final

    ### ----- Function For Extracting Sheets From Excel Workbooks (Most General) ----- ###

    def extract_all_sheets(self):
        """
        From self.raw_data_list, extract and return all sheets in self.raw_variable_datasets_list_or_dict.
        """
        df_list = []

        for file in self.raw_variable_datasets_list:
            for sheet in file.sheet_names:
                sheet_df = pd.read_excel(file, sheet_name=sheet)
                sheet_df = self.process_dataframe_empty_values(sheet_df)
                sheet_df = self.final_dataframe_modifications(sheet_df, sheet)
                df_list.append(sheet_df)

        self.raw_variable_datasets_list_or_dict = df_list
        return df_list

    ### ----- Functions For Merging Multiple Dataframes Into One Dataframe ----- ###

    def merge_all_sheets(self):
        """
        Merges dfs from self.raw_variable_datasets_list_or_dict into one dataframe.

        Returns:
            One merged dataset ready for further processing by BaseDatasetCombiner class
        """
        # Part 1: Concatonate all the datasets into one dataset
        df_complete = pd.concat(self.raw_variable_datasets_list_or_dict, axis=0, ignore_index=True)

        # Part 2: Datetime modifications + Sort by research_id, then by exam_date within each research_id
        df_grouped = df_complete.groupby(EXAM_COLUMNS_WITH_CHART_TITLE, as_index=False).first()
        df_grouped = self.order_by_research_id_and_chart_date(df_grouped)
        df_grouped.reset_index(drop=True, inplace=True)

        self.raw_variable_datasets_merged = df_grouped
        return df_grouped

    def merge_chart_variables(self):
        """
        Specific function to merge chart_<variable> sheets.
        """
        self.raw_variable_datasets_merged = pd.concat(self.raw_variable_datasets_list_or_dict, axis=0, ignore_index=True)
        self.raw_variable_datasets_merged = self.order_by_research_id_and_chart_date(self.raw_variable_datasets_merged)

    ### ----- Functions For Checking Dataset Quality ----- ###

    def process_dataframe_empty_values(self, df):
        """
        Process a DataFrame to replace missing values or whitespace-only cells with pandas' <NA>.
        Returns the processed DataFrame.
        """
        # Part 1: Title Changes
        df.rename(columns=lambda x: x.strip(), inplace=True)

        # Part 2: Date changes
        if 'CHART DATE' in df.columns:
            df['CHART DATE'] = pd.to_datetime(df['CHART DATE'], errors='coerce')

        # Part 3: Ensure CHART TITLE and CHART ID are consistently string type
        for col in ["CHART TITLE", "CHART ID"]:
            if col in df.columns:
                df[col] = df[col].astype(str)

        # Part 4: Na Replacements except to CHART DATE
        df = self.fix_na_except_date(df, date_col="CHART DATE")

        return df

    def final_dataframe_modifications(self, df, sheet_name):
        """
        Filters a dataframe to retain only rows where the "TOOTH NBR" column is in the valid range as defined by generate_teeth_order(). Also changes on error in the dataset.
        """

        # Part 1: Check that all teeth in maxillary and mandibular sheets belong there (bleeding and suppuration only)
        if self.variable in ["bleeding", "suppuration"]:

            teeth_order_dict = generate_teeth_order()

            df["TOOTH NBR"] = pd.to_numeric(df["TOOTH NBR"], errors='coerce')
            df["TOOTH NBR"] = df["TOOTH NBR"].astype(int)

            if "maxillary" in sheet_name:
                valid_numbers = teeth_order_dict["maxillary"]
            elif "mandibular" in sheet_name:
                df.loc[df["TOOTH NBR"] == 12, "TOOTH NBR"] = 42
                valid_numbers = teeth_order_dict["mandibular"]
            else:
                valid_numbers = []

            df_checked = df[df["TOOTH NBR"].isin(valid_numbers)]
            df = df_checked

        # Part 2: Consistent formatting across all sheets
        if "CHART DATE" in df.columns:
            df['CHART DATE'] = pd.to_datetime(df['CHART DATE'], format='%Y-%m-%d', errors='coerce')

        return df

    ### ----- Functions For Naming Columns ----- ###

    @staticmethod
    def get_column_with_variable_name(level, variable):
        """
        Function to return the column names with the variable attached as a suffix.

        :params: level: can only be "tooth_level", "site_level", or "surface_level"
        :params: variable: the variable that gets attached as a suffix
        """
        # Part 1: Check
        if level not in ["tooth_level", "site_level", "surface_level"]:
            return ValueError("Level is not one of tooth_level, site_level, or surface_level.")

        # Part 2: Column where final column names will live
        final_column_names = []

        # Part 3: Column name modification
        tooth_site_surface_order = generate_tooth_site_surface_column_names(level)
        for col in tooth_site_surface_order:
            col_name = f"{col}_{variable}"
            final_column_names.append(col_name)

        return final_column_names

    ### ----- Functions For Modifying Dataset ----- ###

    @staticmethod
    def fix_na_except_date(df, date_col: str = "CHART DATE"):
        """
        Convert dtypes and replace 'Na', 'NaN', blank strings, etc. with <NA> in all columns EXCEPT for the date_col.
        """
        df = df.convert_dtypes()
        cols_to_fix = [col for col in df.columns if col != date_col]

        df[cols_to_fix] = (
            df[cols_to_fix]
            .replace(r"^\s*$", pd.NA, regex=True)  # empty string -> <NA>
            .replace("Na", pd.NA)
            .replace("NaN", pd.NA)
            .where(lambda x: x.notnull(), pd.NA)  # set null -> <NA>
            .mask(lambda x: x.isna(), pd.NA)  # ensure consistent <NA>
        )

        return df

    @staticmethod
    def order_by_research_id_and_chart_date(df):
        """
        Takes a dataframe and organizes the rows, first by ResearchID, then inside each ResearchID, by CHART DATE.
        """
        df["CHART DATE"] = pd.to_datetime(df["CHART DATE"], errors="coerce")
        final_df = df.sort_values(by=["ResearchID", "CHART DATE"])
        return final_df

    @staticmethod
    def rename_and_retype_exam_level_columns(df):
        """
        Rename exam-level columns if they exist in the DataFrame.
        """
        rename_mapping = {
            "ResearchID": "research_id",
            "CHART ID": "exam_id",
            "CHART DATE": "exam_date",
            "CHART TITLE": "exam_type"
        }

        existing_renames = {old: new for old, new in rename_mapping.items() if old in df.columns}
        df.rename(columns=existing_renames, inplace=True)

        # Set data types for renamed columns that exist in the DataFrame
        if "research_id" in df.columns:
            df["research_id"] = pd.to_numeric(df["research_id"], errors="coerce").astype("Int64")
        if "exam_id" in df.columns:
            df["exam_id"] = pd.to_numeric(df["exam_id"], errors="coerce").astype("Int64")
        if "exam_date" in df.columns:
            df["exam_date"] = pd.to_datetime(df["exam_date"], errors="coerce")
        if "exam_type" in df.columns:
            df["exam_type"] = df["exam_type"].astype("string")

        return df

    ### ----- Functions For Mapping Columns Of Interest (Vectorized) ----- ###

    def generate_template_df(self, level, exam_columns, fill_value, variable=None):
        """
        Function to generate a template_df that has:

        - all the exams from the variable dataset (in the first four columns) unique to each row
        - tooth labelled columns using FDI system, with a variable suffix (i.e. tXX_<variable>)
        - cells that are empty and ready to be populated

        :param level: 'tooth_level', 'site_level', 'surface_level'
        :param exam_columns: the exam columns that will be used as an index to match on later
        :param fill_value: the value that will be filled in every cell
        :param variable: the variable you are going to name this
        """
        base_df = self.raw_variable_datasets_merged[exam_columns].copy()
        if variable is None:
            data_df = pd.DataFrame(index=base_df.index, columns=self.get_column_with_variable_name(level, self.variable), data=fill_value)
        else:
            data_df = pd.DataFrame(index=base_df.index, columns=self.get_column_with_variable_name(level, variable), data=fill_value)
        return pd.concat([base_df, data_df], axis=1)

    @staticmethod
    def process_variable(tooth_level_df, variable_key, column_of_interest=None, value=None):
        """
        Process tooth-level treatments (crowns, implants, bridges, etc.)
        Column of interest will map the value inside column_of_interest to the cell, i.e. maps 'MATERIAL' to tXX_variable_key columns.
        If column_of_interest is None, marks the cell with 1 when encountered.
        If column_of_interest is "self", uses the provided value parameter.
        """
        # Part 1: Create base columns
        df = tooth_level_df.copy()
        df['tooth_nbr'] = df['TOOTH NBR']

        if column_of_interest is None:
            column_of_interest_name = 'value'
            df[column_of_interest_name] = 1
        elif column_of_interest == "self":
            column_of_interest_name = 'value'
            df[column_of_interest_name] = value if value is not None else 1
        else:
            column_of_interest_name = column_of_interest.lower()
            df[column_of_interest_name] = df[column_of_interest]

            if variable_key == 'plaque':
                df[column_of_interest_name] = df[column_of_interest].apply(process_plaque_value)

        # Part 2: Create column names directly (no surface mapping needed)
        df['column_name'] = 't' + df['TOOTH NBR'].astype(str) + '_' + variable_key

        # Part 3: Return processed data
        return df[EXAM_COLUMNS + ['column_name', column_of_interest_name, 'tooth_nbr']]

    def merge_pivot_table_to_template_df(self, template_df, pivot_df):
        """
        Takes a pivot_df, a template_df, and merges the pivot to the template_df
        """
        # Part 1: Handle duplicates in pivot_df first
        # Consolidate duplicate rows by combining values with ' || '
        pivot_df_consolidated = pivot_df.groupby(EXAM_COLUMNS).agg(
            lambda x: ' || '.join([str(val) for val in x.dropna().unique() if str(val).strip() and str(val) != 'nan'])
            if x.dropna().nunique() > 0 else None
        ).reset_index()

        # Part 2: Update template df
        template_df_first = template_df.groupby(EXAM_COLUMNS).first().reset_index()
        template_indexed = template_df_first.set_index(EXAM_COLUMNS)
        combined_indexed = pivot_df_consolidated.set_index(EXAM_COLUMNS)

        # Part 3: Merge
        treatment_cols = [col for col in pivot_df_consolidated.columns if
                          col in template_df.columns and col not in EXAM_COLUMNS]
        if treatment_cols:  # Only update if there are treatment columns to update
            template_indexed.update(combined_indexed[treatment_cols])

        template_df = template_indexed.reset_index()

        # Part 4: Final modifications
        template_df = template_df.replace('', pd.NA)
        final_df = self.rename_and_retype_exam_level_columns(template_df)

        return final_df

    ### ----- Functions For Extracting Sheets From Excel Workbooks ----- ###

    def save_pre_processed_merged_or_concatenated_variable(self, filename=None):
        """
        Right before processing a variable, save the variable to b_analysis_datasets/pre_processed_variable_datasets.
        """
        # Part 1: Generate filename
        if filename is None:
            new_filename = f"pre_processed_{self.variable}.csv"
        else:
            new_filename = filename

        # Part 2: Save
        filepath = pre_processed_variable_datasets_folder
        save_csv_dataset(filepath, self.raw_variable_datasets_merged, new_filename)