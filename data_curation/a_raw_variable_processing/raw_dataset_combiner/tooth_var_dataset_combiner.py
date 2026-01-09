import pandas as pd

from data_curation.a_raw_variable_processing.raw_dataset_combiner.base_dataset_combiner import BaseDatasetCombiner
from utils.tooth_ordering_logic import get_teeth_by_furcation, get_furcation_value, process_mag_value, process_mobility_value, universal_to_fdi
from utils.constants import EXAM_COLUMNS_WITH_CHART_TITLE, EXAM_COLUMNS, EXAM_IDENTIFIERS


class ToothVarDatasetCombiner(BaseDatasetCombiner):
    """
    Child class of BaseDatasetCombiner for variables with tooth level data.
    """

    def __init__(self, variable, raw_variable_datasets_list):
        super().__init__(variable, raw_variable_datasets_list)

    ### ----- Functions To Extract Specific Tooth Named Worksheets ----- ###

    def extract_variable_sheets(self):
        """
        From self.raw_data_list, extract the sheet equal to the variable name and save to self.raw_variable_datasets_list_or_dict.
        """
        df_list = []

        for file in self.raw_variable_datasets_list:
            for sheet in file.sheet_names:
                sheet_name = sheet.lower()

                # Check if this sheet is the variable we are looking for
                if self.variable not in sheet_name:
                    continue

                sheet_df = pd.read_excel(file, sheet_name=sheet)
                sheet_df = self.process_dataframe_empty_values(sheet_df)
                sheet_df = self.final_dataframe_modifications(sheet_df, sheet_name)
                df_list.append(sheet_df)

        self.raw_variable_datasets_list_or_dict = df_list
        return df_list

    ### ----- Functions for Variable Processing ----- ##

    def process_endodontics(self):
        """
        Function to process endodontics from chart_endo.
        """
        # Part 1: Filter on plaque rows only and create template_df
        endo_df = self.generate_template_df('tooth_level', EXAM_COLUMNS_WITH_CHART_TITLE, 0, )
        note_df = self.generate_template_df('tooth_level', EXAM_COLUMNS_WITH_CHART_TITLE, 0, "endodontic_notes")

        # Part 2: Map plaque values and merge to template_df.
        endo_mapped_df = self.process_variable(self.raw_variable_datasets_merged, self.variable, "TOOTH CONDITION")
        endo_pivot_df = endo_mapped_df.pivot_table(index=EXAM_COLUMNS, columns='column_name', values='tooth condition', aggfunc='first').reset_index()
        final_endo_df = self.merge_pivot_table_to_template_df(endo_df, endo_pivot_df)

        # Part 2: Map plaque values and merge to template_df.
        notes_mapped_df = self.process_variable(self.raw_variable_datasets_merged, "endodontic_notes", "TOOTH NOTES")
        notes_pivot_df = notes_mapped_df.pivot_table(index=EXAM_COLUMNS, columns='column_name', values='tooth notes', aggfunc='first').reset_index()
        final_notes_df = self.merge_pivot_table_to_template_df(note_df, notes_pivot_df)

        final_df = pd.merge(final_endo_df, final_notes_df, on=EXAM_IDENTIFIERS, how='outer')

        self.raw_variable_datasets_final = final_df
        return final_df

    def process_furcation(self):
        """
        Transforms raw furcation dataset to a ready interim dataset.
        """
        # Part 1: Generate furcation teeth
        furcation_dict = get_teeth_by_furcation()
        furcation_teeth = furcation_dict["furcation"]
        non_furcation_teeth = furcation_dict["non_furcation"]

        # Part 2: Generate template df for furcation
        template_df = self.generate_template_df('tooth_level', EXAM_COLUMNS_WITH_CHART_TITLE, 0)

        # Part 3: Remove non fucation teeth
        for tooth in non_furcation_teeth:
            tooth_col = str(tooth)
            matching_col = next(col for col in template_df.columns if tooth_col in col)
            template_df.drop(columns=matching_col, inplace=True)

        # Part 4: Process furcation values for furcation teeth
        for idx, row in self.raw_variable_datasets_merged.iterrows():
            for tooth_col in furcation_teeth:
                tooth_col_str = f"t{tooth_col}_{self.variable}"
                furcation_value = get_furcation_value(row[str(tooth_col)])
                template_df.at[idx, tooth_col_str] = furcation_value

        template_df.reset_index(drop=True, inplace=True)
        template_df = self.order_by_research_id_and_chart_date(template_df)
        final_df = self.rename_and_retype_exam_level_columns(template_df)

        self.raw_variable_datasets_final = final_df
        return final_df

    def process_index(self):
        """
        Transforms raw index dataset to a ready interim dataset.
        """
        # Part 1: Merge and transform Index DF
        index_updated = self.check_duplicates_and_merge(self.raw_variable_datasets_merged)
        final_df = self.transform_raw_index_data(index_updated)

        self.raw_variable_datasets_final = final_df
        return final_df

    def process_mag(self):
        """
        Transforms raw mag dataset to a ready interim dataset.
        """
        # Part 1: Generate template df for mag
        template_df = self.generate_template_df('tooth_level', EXAM_COLUMNS_WITH_CHART_TITLE, 0)

        # Part 2: Process mag values for mag teeth
        for idx, row in self.raw_variable_datasets_merged.iterrows():
            for tooth_col in template_df.columns:
                if tooth_col in EXAM_COLUMNS_WITH_CHART_TITLE:
                    continue
                tooth_number = tooth_col.split('_')[0][1:]
                cell_value = row[tooth_number]
                processed_values = process_mag_value(cell_value)
                template_df.at[idx, tooth_col] = processed_values

        # Part 3: Final modifications
        template_df.drop_duplicates(inplace=True)
        template_df.reset_index(drop=True, inplace=True)
        template_df = self.order_by_research_id_and_chart_date(template_df)
        final_df = self.rename_and_retype_exam_level_columns(template_df)

        self.raw_variable_datasets_final = final_df
        return final_df

    def process_mobility(self):
        """
        Transforms raw mobility dataset to a ready interim dataset.
        """
        # Part 1: Generate template df for mobility
        template_df = self.generate_template_df('tooth_level', EXAM_COLUMNS_WITH_CHART_TITLE, 0)

        # Part 2: Process mobility values for mobility teeth
        for idx, row in self.raw_variable_datasets_merged.iterrows():
            for tooth_col in template_df.columns:
                if tooth_col in EXAM_COLUMNS_WITH_CHART_TITLE:
                    continue
                tooth_number = tooth_col.split('_')[0][1:]
                cell_value = row[tooth_number]
                processed_values = process_mobility_value(cell_value)
                template_df.at[idx, tooth_col] = processed_values

        # Part 3: Final modifications
        template_df.drop_duplicates(inplace=True)
        template_df.reset_index(drop=True, inplace=True)
        template_df = self.order_by_research_id_and_chart_date(template_df)
        final_df = self.rename_and_retype_exam_level_columns(template_df)

        self.raw_variable_datasets_final = final_df
        return final_df

    def process_plaque(self):
        """
        Function to process plaque from chart_perio.
        """
        # Part 1: Filter on plaque rows only and create template_df
        self.raw_variable_datasets_merged = self.raw_variable_datasets_merged[self.raw_variable_datasets_merged["TOOTH CONDITION"] == "Plaque"]
        template_df = self.raw_variable_datasets_merged[EXAM_COLUMNS_WITH_CHART_TITLE]
        all_columns = self.get_column_with_variable_name("tooth_level", self.variable)
        template_df[all_columns] = ""

        # Part 2: Convert from Universal Number System to FDI
        self.raw_variable_datasets_merged['TOOTH NBR'] = self.raw_variable_datasets_merged['TOOTH NBR'].map(universal_to_fdi)

        # Part 3: Map plaque values and merge to template_df.
        mapped_df = self.process_variable(self.raw_variable_datasets_merged, self.variable, "TOOTH SURFACE")
        pivot_df = mapped_df.pivot_table(index=EXAM_COLUMNS, columns='column_name', values='tooth surface', aggfunc='first').reset_index()
        final_df = self.merge_pivot_table_to_template_df(template_df, pivot_df)

        self.raw_variable_datasets_final = final_df
        return final_df

    ### ----- Functions for Dataset Quality, Mainly For Index ----- ##

    @staticmethod
    def check_duplicates_and_merge(dataframe):
        """
        Merges rows based on "ResearchID", "CHART TITLE", "CHART ID", "CHART DATE". For the remaining rows, merge.
        Returns a dataframe with merged rows.
        """

        metadata_columns = dataframe.columns[:dataframe.columns.get_loc("CHART DATE") + 1]

        # Identify value columns (after "CHART DATE")
        value_columns = dataframe.columns[dataframe.columns.get_loc("CHART DATE") + 1:]

        # Group by the merge columns and aggregate
        merged_df = (
            dataframe.groupby(EXAM_COLUMNS_WITH_CHART_TITLE, as_index=False)
            .agg({**{col: "first" for col in metadata_columns}, **{col: "max" for col in value_columns}})
        )

        return merged_df

    def transform_raw_index_data(self, index_df):
        """
        Final transformation for raw index data.
        """

        # Step 1: Rename the columns
        rename_map = {
            'BLEEDING_INDEX': 'bleeding_index',
            'SUPPURATION_INDEX': 'suppuration_index',
            'PLAQUE_INDEX': 'plaque_index',
            'NVL(GCOUNT_OF_MISSING_TEETH,0)': 'missing_teeth',
            'NVL(PCNT_OF_BLEEDING_SURFACES,0)': 'pcnt_of_bleeding_surfaces',
            'NVL(PCNT_OF_SUPPURATION_SURFACES,0)': 'pcnt_of_suppuration_surfaces',
            'NVL(PCNT_OF_PLAQUE_SURFACES,0)': 'pcnt_of_plaque_surfaces'
        }
        index_df.rename(columns=rename_map, inplace=True)

        # Step 2: Reorder the columns
        column_order = EXAM_COLUMNS_WITH_CHART_TITLE + ['bleeding_index', 'pcnt_of_bleeding_surfaces', 'suppuration_index', 'pcnt_of_suppuration_surfaces', 'plaque_index', 'pcnt_of_plaque_surfaces', 'missing_teeth']
        index_df = index_df[column_order]

        # Step 3: Final Modifications
        index_df = self.rename_and_retype_exam_level_columns(index_df)
        index_df['exam_date'] = pd.to_datetime(index_df['exam_date'], errors='coerce').dt.strftime('%Y-%m-%d')

        return index_df