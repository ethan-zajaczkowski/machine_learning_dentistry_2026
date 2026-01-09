import re
import pandas as pd

from data_curation.a_raw_variable_processing.raw_dataset_combiner.base_dataset_combiner import BaseDatasetCombiner
from utils.tooth_ordering_logic import generate_tooth_site_surface_column_names, \
    pockets_recession_column_determination, \
    extract_surface_type_from_string, bleeding_suppuration_column_determination
from utils.constants import EXAM_COLUMNS_WITH_CHART_TITLE, BLEEDING_SUPPURATION_GROUP_KEYS, EXAM_COLUMNS


class SiteVarDatasetCombiner(BaseDatasetCombiner):
    """
    Child class of BaseDatasetCombiner for variables with site level data.
    """

    def __init__(self, variable, raw_variable_datasets_list):
        super().__init__(variable, raw_variable_datasets_list)

    ### ----- Functions To Extract Maxillary and Mandibular Worksheets ----- ###

    def extract_maxillary_and_mandibular_sheets(self):
        """
        From self.raw_data_list, extract the maxillary and mandibular sheets and save to self.maxillary_and_mandibular_dict.

        Precondition: the sheets actually have maxillary and mandibular sheets (won't work for Excel sheets that don't have this name).
        """

        df_dict = {"maxillary": [], "mandibular": []}

        for file in self.raw_variable_datasets_list:
            for sheet in file.sheet_names:
                sheet_name = sheet.lower()
                sheet_df = pd.read_excel(file, sheet_name=sheet)
                sheet_df = self.process_dataframe_empty_values(sheet_df)
                sheet_df = self.final_dataframe_modifications(sheet_df, sheet_name)

                if "maxillary" in sheet_name:
                    df_dict["maxillary"].append(sheet_df)
                elif "mandibular" in sheet_name:
                    df_dict["mandibular"].append(sheet_df)
                else:
                    filename = getattr(file, '_io', 'unknown_file')
                    print(f"Sheet '{sheet}' in raw/{self.variable}/{filename} is not a mandibular or maxillary sheet.")

        self.raw_variable_datasets_list_or_dict = df_dict
        return df_dict

    ### ----- Bleeding and Suppuration ----- ##

    def concatenate_maxillary_and_mandibular_sheets(self):
        """
        Concatenate maxillary and mandibular datasets into one dataframe. Mainly for variables "bleeding" and "suppuration".

        Returns:
            One merged dataset ready for further processing by BaseDatasetCombiner class
        """

        # Part 1: Concatenate maxillary and mandibular dataframes into one merged dataframe
        maxillary_data = pd.concat(self.raw_variable_datasets_list_or_dict["maxillary"], axis=0, ignore_index=True)
        mandibular_data = pd.concat(self.raw_variable_datasets_list_or_dict["mandibular"], axis=0, ignore_index=True)
        df_complete = pd.concat([maxillary_data, mandibular_data], axis=0, ignore_index=True)

        # Part 2: Group by TOOTH NBR, AREA, and TOOTH SURFACE, as to identify the exact tooth + site data should be placed in
        df_grouped = df_complete.groupby(EXAM_COLUMNS_WITH_CHART_TITLE).apply(lambda x: x[BLEEDING_SUPPURATION_GROUP_KEYS].apply(tuple, axis=1).tolist())
        df_grouped_flat = df_grouped.reset_index(name="Teeth Data")

        # Part 3: Order by ResearchID, and within each ResearchID, order by CHART DATE
        df_grouped_flat = self.order_by_research_id_and_chart_date(df_grouped_flat)

        self.raw_variable_datasets_merged = df_grouped_flat
        return df_grouped_flat

    def concatenated_maxillary_and_mandibular_df_to_interim_df(self):
        """
        Take the concatenated maxillary and mandibular datasets and do final processing. Mainly for variables "bleeding" and "suppuration".
        Returns a complete interim dataset that combines all the values for this variable (bleeding, suppuration).
        """
        # Part 1: Create a "template" df that is n x p (n is # of tooth columns, p is # of bleeding/sup observations) with all 0s (default)
        template_df = self.generate_template_df("site_level", EXAM_COLUMNS_WITH_CHART_TITLE, 0)

        # Part 2: For each row, organize "Teeth Data" column to locate the exam, tooth and site that this observation belongs to
        for idx, row in self.raw_variable_datasets_merged.iterrows():
            df_info = row["Teeth Data"]
            mapped = self.analyze_row(df_info)
            template_df.loc[idx, mapped] = 1

        # Part 3: Final modifications
        final_df = self.rename_and_retype_exam_level_columns(template_df)

        self.raw_variable_datasets_final = final_df
        return final_df

    def analyze_row(self, df_row):
        """
        Helper function that analyzes bleeding and suppuration variables and determines which sites have bleeding.
        """
        df_variable = pd.DataFrame(df_row, columns=['tooth_id', 'tooth_side', 'tooth_site'])
        df_variable["tooth_side"] = df_variable["tooth_side"].apply(extract_surface_type_from_string)
        df_variable["tooth_col"] = df_variable.apply(lambda row: bleeding_suppuration_column_determination(row["tooth_id"], row["tooth_side"], row["tooth_site"], self.variable), axis=1)
        return df_variable["tooth_col"].unique().tolist()

    ### ----- Pockets and Recessions ----- ###

    def merge_maxillary_and_mandibular_sheets(self):
        """
        Merge maxillary and mandibular datasets into one dataframe. Mainly for variables "pocket" and "recession".
        Returns one merged dataset ready for further processing by BaseDatasetCombiner class
        """
        # Part 1: Concatenate maxillary and mandibular dataframes, then merge into one dataframe
        maxillary_data = pd.concat(self.raw_variable_datasets_list_or_dict["maxillary"], axis=0, ignore_index=True)
        mandibular_data = pd.concat(self.raw_variable_datasets_list_or_dict["mandibular"], axis=0, ignore_index=True)
        merged_data = pd.merge(maxillary_data, mandibular_data, on=EXAM_COLUMNS, how="outer", suffixes=("_maxillary", "_mandibular"))
        merged_data = self.merge_chart_title(merged_data)

        # Part 2: Convert columns contain "Tooth" to string + Unify Na types for easier processing
        tooth_columns = [col for col in merged_data.columns if "Tooth" in col]
        merged_data[tooth_columns] = merged_data[tooth_columns].applymap(lambda x: "Na" if pd.isna(x) else str(x))
        merged_data = self.fix_na_except_date(merged_data)
        final_df = merged_data.drop_duplicates()
        final_df = self.order_by_research_id_and_chart_date(final_df)

        # Part 3 Final modifications
        other_columns = [col for col in final_df.columns if col not in EXAM_COLUMNS_WITH_CHART_TITLE]
        final_df = final_df[EXAM_COLUMNS_WITH_CHART_TITLE + other_columns]

        self.raw_variable_datasets_merged = final_df
        return final_df

    def merged_maxillary_and_mandibular_df_to_interim_df(self):
        """
        Take the concatenated maxillary and mandibular datasets and do final processing. Mainly for variables "pocket" and "recession".

        Returns a complete interim dataset that combines all the values for this variable
        """
        # Part 1: Create a "template" df that is n x p (n is # of tooth columns, p is # of bleeding/sup observations) with all 0s (default)
        template_df = self.generate_template_df("site_level", EXAM_COLUMNS_WITH_CHART_TITLE, pd.NA)

        # Part 2: Determining where each pocket's data has to be mapped to
        for idx, row in self.raw_variable_datasets_merged.iterrows():
            for tooth_id in self.tooth_order:
                frontside_col = f"Tooth {tooth_id} B"
                backside_col = ''
                if tooth_id in self.maxillary_teeth:
                    backside_col += f"Tooth {tooth_id} P"
                elif tooth_id in  self.mandibular_teeth:
                    backside_col += f"Tooth {tooth_id} L"

                tooth_front_data = row[frontside_col]
                tooth_back_data = row[backside_col]

                buccal_values = self.process_tooth_integer_values(tooth_front_data)
                backside_values = self.process_tooth_integer_values(tooth_back_data)

                site_values_dict = pockets_recession_column_determination(tooth_id, buccal_values, backside_values)

                for site, value in site_values_dict.items():
                    tooth_site_column = f"t{tooth_id}_{site}_{self.variable}"
                    if tooth_site_column in template_df.columns:
                        template_df.at[idx, tooth_site_column] = value

        # Part 3: Final modifications
        final_df = self.rename_and_retype_exam_level_columns(template_df)

        self.raw_variable_datasets_final = final_df
        return final_df

    def merge_chart_title(self, merged_data):
        """
        Combine CHART TITLE.
        """
        chart_title_values = merged_data.apply(self.combine_chart_titles, axis=1)
        merged_data.insert(1, 'CHART TITLE', chart_title_values)
        merged_data.drop(columns=['CHART TITLE_mandibular', 'CHART TITLE_maxillary'], inplace=True)

        return merged_data

    @staticmethod
    def combine_chart_titles(row):
        """
        Helper to join Chart Titles in pockets and recession.
        """
        mandibular = row['CHART TITLE_mandibular']
        maxillary = row['CHART TITLE_maxillary']

        # Both are NA
        if pd.isna(mandibular) and pd.isna(maxillary):
            return pd.NA

        # One is NA, return the other
        elif pd.isna(mandibular):
            return maxillary
        elif pd.isna(maxillary):
            return mandibular

        # Both are equal, return maxillary
        elif mandibular == maxillary:
            return maxillary

        # Both are not NA, join them
        else:
            return f"{maxillary} || {mandibular}"

    def process_tooth_integer_values(self, cell):
        """
        Process the cell value, and return three values corresponding to the left, middle, and right sites of a tooth.
        This function exists only to extract the value of the cell without context to the type of exam.

        Handles cases where the cell contains a single value ("1") or a two-character string ("10").

        Five possible cases:
        - Cell does not exist (indicates tooth truly DNE).
        - Cell is empty.
        - Cell has only one value (also in cases where just "1" or "10" is recorded).
        - Cell has two values.
        - Cell has all three values.
        """
        s = str(cell).strip()
        # Check if the cell is missing, empty, equals 'F', or consists entirely of 'F' tokens (e.g., "F  F  F")
        if cell is pd.NA or s == '' or all(token == 'F' for token in s.split()):
            return ["missing"] * 3

        if len(cell) == 1 or (len(s) == 2 and s == cell):
            return ["missing", "missing", s]

        if len(cell) == 8:
            return self.process_tooth_values_eight(cell)
        elif len(cell) == 11:
            return self.process_tooth_values_eleven(cell)

        return ["missing"] * 3

    @staticmethod
    def combine_chart_title(row):
        """
        Helper for merge_df_for_pockets_and_recession.
        """
        title_max = row["CHART TITLE_maxillary"]
        title_man = row["CHART TITLE_mandibular"]
        if pd.isna(title_max) or title_max == "":
            return title_man
        return title_max

    @staticmethod
    def process_tooth_values_eight(cell):
        """
        Process cell value if the sum of characters is 8.
        - Returns three values corresponding to the left, middle and right sites of tooth.
        - Mainly for Pockets but also for Recession
        """
        cell_stripped = cell.strip()

        # Get the list of integers in the cell.
        integers = re.findall(r'-?\d+', cell_stripped)
        integer_count = len(integers)

        # Determine the number of leading, trailing, and in-between spaces in cells.
        matches = list(re.finditer(r'-?\d+', cell))
        leading_spaces = len(cell) - len(cell.lstrip())
        trailing_spaces = len(cell) - len(cell.rstrip())
        in_between_spaces = sum(matches[i + 1].start() - matches[i].end() for i in range(len(matches) - 1))

        if integer_count == 3:
            return [int(x) for x in integers]
        elif integer_count == 2:
            if (leading_spaces == 0) and (in_between_spaces >= 4):  # Left and Right
                return [integers[0], "missing", integers[1]]
            elif (leading_spaces == 0) and (trailing_spaces >= 3):  # Left and Middle
                return [integers[0], integers[1], "missing"]
            elif leading_spaces > 1 and (trailing_spaces <= 1):  # Middle and Right
                return ["missing", integers[0], integers[1]]
        elif integer_count == 1:
            if (leading_spaces <= 1) and (trailing_spaces >= 3):  # Left
                return [integers[0], "missing", "missing"]
            elif (leading_spaces > 1) and (trailing_spaces <= 1):  # Right
                return ["missing", "missing", integers[0]]
            elif (leading_spaces > 1) and (trailing_spaces <= 4):  # Middle
                return ["missing", integers[0], "missing"]
        else:
            return ["missing"] * 3

    @staticmethod
    def process_tooth_values_eleven(cell):
        """
        Process cell value if the sum of characters is 11.
        - Returns three values corresponding to the left, middle, and right sites of a tooth.
        - Handles negative and positive integers.
        - Mainly for Recession Data
        """
        cell_stripped = cell.strip()

        # Extract integers (supports negative numbers)
        integers = re.findall(r'-?\d+', cell_stripped)
        integer_count = len(integers)

        # Determine spaces
        matches = list(re.finditer(r'-?\d+', cell))
        leading_spaces = matches[0].start() if matches else len(cell)  # Spaces before the first number
        trailing_spaces = len(cell) - matches[-1].end() if matches else len(cell)  # Spaces after the last number
        in_between_spaces = sum(matches[i + 1].start() - matches[i].end() for i in range(len(matches) - 1)) if len(
            matches) > 1 else 0

        # Handle cases based on the number of integers
        if integer_count == 3:
            return [int(x) for x in integers]
        elif integer_count == 2:
            if (leading_spaces <= 1) and (in_between_spaces >= 6):  # Left and Right
                return [int(integers[0]), "missing", int(integers[1])]
            elif (leading_spaces <= 1) and (trailing_spaces >= 5):  # Left and Middle
                return [int(integers[0]), int(integers[1]), "missing"]
            elif (leading_spaces >= 4) and (trailing_spaces <= 2):  # Middle and Right
                return ["missing", int(integers[0]), int(integers[1])]
        elif integer_count == 1:
            if (leading_spaces <= 2) and (trailing_spaces > 8):  # Left
                return [int(integers[0]), "missing", "missing"]
            elif (leading_spaces >= 7) and (trailing_spaces <= 2):  # Right
                return ["missing", "missing", int(integers[0])]
            elif (leading_spaces >= 3) and (trailing_spaces <= 7):  # Middle
                return ["missing", int(integers[0]), "missing"]
        else:
            return ["missing"] * 3