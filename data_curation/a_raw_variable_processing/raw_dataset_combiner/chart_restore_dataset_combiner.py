import pandas as pd

from data_curation.a_raw_variable_processing.raw_dataset_combiner.base_dataset_combiner import BaseDatasetCombiner
from utils.constants import EXAM_COLUMNS_WITH_CHART_TITLE, EXAM_COLUMNS, EXAM_IDENTIFIERS
from utils.tooth_ordering_logic import match_surface, generate_teeth_order


class ChartRestoreDatasetCombiner(BaseDatasetCombiner):
    """
    Child class of BaseDatasetCombiner for chart_restore specifically.
    """

    def __init__(self, variable, raw_variable_datasets_list, compress_restore):
        super().__init__(variable, raw_variable_datasets_list)

        ## ----- Settings ----- ##
        self.compress_restore = compress_restore

        ## ----- Variable Mappings ----- ##
        self.variable_mappings = {
            "Fillings / Caries": ["fillings", "fillings"],
            "Veneer": ["veneer", "restorative_work"],
            "Crown Complete": ["complete_crown", "restorative_work"],
            "3/4 Crown": ["3/4_crown", "restorative_work"],
            "Onlay": ["onlay_crown", "restorative_work"],
            "Inlay": ["inlay_crown", "restorative_work"],
            "Bridge Retainer Crown Complete": ["bridged", "restorative_work"],
            "Bridge Retainer Veneer": ["bridged", "restorative_work"],
            "Bridge Retainer Inlay": ["bridged", "restorative_work"],
            "Bridge Retainer 3/4 Crown": ["bridged", "restorative_work"],
            "Denture Retainer Veneer": ["denture_retainer_veneer", "restorative_work"],
            "Implant": ["implant", "restore_sequence"],
            "Implant with Crown": ["implant_with_crown", "restore_sequence"],
            "Bridge Pontic": ["bridge_pontic", "restore_sequence"],
            "Extraction Needed": ["extraction_needed", "restore_sequence"],
            "TOOTH NOTES": ["restore_notes", "restore_notes"],
            "Core Buildup": ["core_buildup", "restorative_work"]
        }

    def process_chart_restore(self):
        """
        Interface function that determines which chart_restore function to execute.
        """
        if self.compress_restore:
            self.process_chart_restore_compressed()
        else:
            self.process_chart_restore_expanded()

    def process_chart_restore_expanded(self):
        """
        Function to process all chart_restore variables.
        """
        # Part 1: Create template df
        exam_df = self.raw_variable_datasets_merged[EXAM_COLUMNS_WITH_CHART_TITLE].drop_duplicates()

        # Part 2: Find all unique tooth conditions
        unique_columns = (self.raw_variable_datasets_merged['TOOTH CONDITION'].unique().tolist()) + ["TOOTH NOTES"]

        # Part 3: Creating Columns
        all_new_columns = []
        for variable in unique_columns:
            if variable in self.variable_mappings.keys():
                variable_key = self.variable_mappings[variable][0]
                if variable_key == "fillings":
                    columns = self.get_column_with_variable_name("surface_level", variable_key)
                else:
                    columns = self.get_column_with_variable_name("tooth_level", variable_key)

                all_new_columns.extend(columns)

        # Part 4: Create all columns at once for new columns
        new_cols_df = pd.DataFrame(all_new_columns, index=exam_df.index)
        exam_df = pd.concat([exam_df, new_cols_df], axis=1)

        # Part 5: Variable filling (Fixed for combined categories)
        all_surface_dfs = []
        for variable in unique_columns:

            # Part 5a: If the variable is not in self.variable_mappings to be mapped, then skip
            if variable not in self.variable_mappings:
                continue

            # Part 5b: Filter data for this variable
            if variable == "TOOTH NOTES":
                variable_df = self.raw_variable_datasets_merged[
                    (self.raw_variable_datasets_merged['TOOTH NOTES'].notna()) &
                    (self.raw_variable_datasets_merged['TOOTH NOTES'].str.strip() != '')
                    ].copy()
                notes_df = self.process_tooth_notes(variable_df)
                all_surface_dfs.append(notes_df)
                continue
            else:
                variable_df = self.raw_variable_datasets_merged[self.raw_variable_datasets_merged['TOOTH CONDITION'] == variable].copy()
            variable_df['variable_key'] = self.variable_mappings[variable][0]

            # Part 5c: Process based on variable type
            if variable == 'Fillings / Caries':
                variable_df = variable_df.dropna(subset=['TOOTH SURFACE'])
                surface_df = self.process_fillings(variable_df)
            else:
                surface_df = self.process_variable(variable_df, self.variable_mappings[variable][0], "MATERIAL")

            all_surface_dfs.append(surface_df)

        # Part 6: Combine all surface data first, then pivot once
        combined_surface_df = pd.concat(all_surface_dfs, ignore_index=True)
        combined_surface_df = combined_surface_df.groupby(EXAM_COLUMNS + ['column_name'])['material'].apply(
            lambda x: ' || '.join([str(val).strip() for val in x.dropna().unique() if str(val).strip()])).reset_index()
        combined_pivoted = combined_surface_df.pivot_table(index=EXAM_COLUMNS, columns='column_name', values='material', aggfunc='first').reset_index()

        # Part 7: Combine both dataframes
        final_df = self.merge_pivot_table_to_template_df(exam_df, combined_pivoted)

        self.raw_variable_datasets_final = final_df
        return final_df

    def process_fillings(self, fillings_df):
        """
        Vectorized processing of fillings dataframe
        """
        # Part 1: Create base columns for merging after
        df = fillings_df.copy()
        df['tooth_nbr'] = df['TOOTH NBR']
        df['material'] = df['MATERIAL']

        results_list = []

        # Part 2: Handle multi-surface teeth
        multi_surface_mask = df['TOOTH SURFACE'].isin(['D-O', 'M-O'])
        surface_map = {'D-O': ['D', 'O'], 'M-O': ['M', 'O']}
        multi_surface_df = df[multi_surface_mask].copy()
        multi_surface_df['surfaces'] = multi_surface_df['TOOTH SURFACE'].map(surface_map)
        exploded_df = multi_surface_df.explode('surfaces')
        exploded_df['column_name'] = 't' + exploded_df['TOOTH NBR'].astype(str) + '_' + exploded_df['surfaces'] + '_fillings'

        results_list.append(exploded_df[EXAM_COLUMNS + ['column_name', 'material', 'tooth_nbr']])

        # Part 3: Process single surfaces
        single_surface_df = df[~multi_surface_mask].copy()

        # Part 3a: L and P Surfaces
        l_mask = single_surface_df['TOOTH SURFACE'] == 'L'
        maxillary_l_mask = l_mask & single_surface_df['TOOTH NBR'].astype(int).isin(self.maxillary_teeth)
        mandibular_l_mask = l_mask & ~single_surface_df['TOOTH NBR'].astype(int).isin(self.maxillary_teeth)
        single_surface_df.loc[maxillary_l_mask, 'mapped_surface'] = 'P'
        single_surface_df.loc[mandibular_l_mask, 'mapped_surface'] = 'L'

        # Part 3b: I and O Surfaces
        oi_mask = single_surface_df['TOOTH SURFACE'].isin(['O', 'I'])
        surface_types = single_surface_df.loc[oi_mask, 'TOOTH NBR'].astype(int).apply(match_surface)
        incisal_mask = oi_mask & (surface_types == 'incisal')
        occlusal_mask = oi_mask & (surface_types == 'occlusal')
        single_surface_df.loc[incisal_mask, 'mapped_surface'] = 'I'
        single_surface_df.loc[occlusal_mask, 'mapped_surface'] = 'O'

        # Part 3c: D, M, B Surfaces
        regular_mask = single_surface_df['TOOTH SURFACE'].isin(['D', 'M', 'B'])
        single_surface_df.loc[regular_mask, 'mapped_surface'] = single_surface_df.loc[regular_mask, 'TOOTH SURFACE']

        # Part 4: Create column names
        single_surface_df['column_name'] = 't' + single_surface_df['TOOTH NBR'].astype(str) + '_' + single_surface_df['mapped_surface'] + '_fillings'
        results_list.append(single_surface_df[EXAM_COLUMNS + ['column_name', 'material', 'tooth_nbr']])

        return pd.concat(results_list, ignore_index=True)

    @staticmethod
    def process_tooth_notes(notes_df):
        """
        Process TOOTH NOTES to map to tXX_restore_notes columns
        """
        # Part 1: Get columns of interest
        df = notes_df.copy()
        df['tooth_nbr'] = df['TOOTH NBR']
        df['notes'] = df['TOOTH NOTES']

        # Part 2: Create column names for restore_notes
        df['column_name'] = 't' + df['TOOTH NBR'].astype(str) + '_restore_notes'

        # Part 3: Wrapper function to group by exam and tooth and combine multiple notes for the same tooth
        def smart_combine(notes_series):

            # Part 3a: Get unique non-empty notes
            clean_notes = [str(note).strip() for note in notes_series.dropna() if str(note).strip()]

            if not clean_notes:
                return ''

            # Part 3b: Remove duplicates while preserving order
            unique_notes = []
            for note in clean_notes:
                if note not in unique_notes:
                    unique_notes.append(note)

            # Part 3c: Check for substring relationships
            filtered_notes = []
            for i, note in enumerate(unique_notes):
                is_substring = False
                for j, other_note in enumerate(unique_notes):
                    if i != j and note in other_note:
                        is_substring = True
                        break
                if not is_substring:
                    filtered_notes.append(note)

            return ' || '.join(filtered_notes)

        # Part 4: Combine and final modifications
        grouped_df = df.groupby(EXAM_COLUMNS + ['tooth_nbr', 'column_name'])['notes'].apply(smart_combine).reset_index()
        grouped_df['material'] = grouped_df['notes']

        return grouped_df[EXAM_COLUMNS + ['column_name', 'material', 'tooth_nbr']]

    def process_chart_restore_compressed(self):
        """
        Function to process all chart_restore variables.
        """
        # Part 1: Create template df
        exam_df = self.raw_variable_datasets_merged[EXAM_COLUMNS_WITH_CHART_TITLE].drop_duplicates()

        sequence_cols = self.get_column_with_variable_name("tooth_level", 'restore_sequence')
        fillings_cols = self.get_column_with_variable_name("tooth_level", 'fillings')
        work_cols = self.get_column_with_variable_name("tooth_level", 'restorative_work')
        note_cols = self.get_column_with_variable_name("tooth_level", 'restore_notes')
        all_new_columns = sequence_cols + fillings_cols + work_cols + note_cols

        cols_df = pd.DataFrame(columns=all_new_columns, index=exam_df.index)
        exam_df = pd.concat([exam_df, cols_df], axis=1)

        # Part 2: Find all unique tooth conditions
        unique_columns = (self.raw_variable_datasets_merged['TOOTH CONDITION'].unique().tolist()) + ["TOOTH NOTES"]

        # Part 3: Variable filling (Fixed for combined categories)
        all_dfs = []
        restorative_work_dfs = []
        sequence_dfs = []

        for variable in unique_columns:
            # Part 5a: If the variable is not in self.variable_mappings to be mapped, then skip
            if variable not in self.variable_mappings.keys():
                continue

            # Part 5b: Filter data for this variable
            if variable == "TOOTH NOTES":
                variable_df = self.raw_variable_datasets_merged[
                    (self.raw_variable_datasets_merged['TOOTH NOTES'].notna()) &
                    (self.raw_variable_datasets_merged['TOOTH NOTES'].str.strip() != '')
                    ].copy()
                notes_df = self.process_tooth_notes(variable_df)

                notes_df = notes_df.groupby(EXAM_COLUMNS + ['column_name'])['material'].apply(lambda x: ' || '.join(
                        [str(val).strip() for val in x.dropna().unique() if str(val).strip()])).reset_index()
                notes_pivoted = notes_df.pivot_table(index=EXAM_COLUMNS, columns='column_name', values='material', aggfunc='first').reset_index()
                all_dfs.append(notes_pivoted)
                continue
            else:
                variable_df = self.raw_variable_datasets_merged[self.raw_variable_datasets_merged['TOOTH CONDITION'] == variable].copy()
            variable_df['variable_key'] = self.variable_mappings[variable][1]

            # Part 5c: Process based on variable type
            if variable == 'Fillings / Caries':
                variable_df = self.process_variable(variable_df, self.variable_mappings[variable][1])

                # Part 5c.1: Sum the values for each tooth, then combine
                variable_df['value'] = pd.to_numeric(variable_df['value'], errors='coerce')
                variable_df = variable_df.groupby(EXAM_COLUMNS + ['column_name'])['value'].sum().reset_index()
                variable_df_pivoted = variable_df.pivot_table(index=EXAM_COLUMNS, columns='column_name', values='value', aggfunc='first').reset_index()

                # Part 5c.2: Cumsum on each tooth column to accumulate fillings per teeth
                tooth_columns = [f't{tooth}_fillings' for tooth in generate_teeth_order()['complete']]
                variable_df_pivoted['CHART DATE'] = pd.to_datetime(variable_df_pivoted['CHART DATE'], 'coerce')
                variable_df_pivoted = variable_df_pivoted.sort_values(['ResearchID', 'CHART DATE'])
                for tooth_col in tooth_columns:
                    variable_df_pivoted[tooth_col] = pd.to_numeric(variable_df_pivoted[tooth_col], errors='coerce').fillna(0)
                    variable_df_pivoted[tooth_col] = variable_df_pivoted.groupby('ResearchID')[tooth_col].cumsum()

                all_dfs.append(variable_df_pivoted)
            else:
                variable_df = self.process_variable(variable_df, self.variable_mappings[variable][1], "self", self.variable_mappings[variable][0])
                if self.variable_mappings[variable][1] == "restorative_work":
                    restorative_work_dfs.append(variable_df)
                elif self.variable_mappings[variable][1] == "restore_sequence":
                    sequence_dfs.append(variable_df)

        # Part 6: Merge restorative and sequences dfs
        all_dfs.append(self.merge_dataframes(restorative_work_dfs))
        all_dfs.append(self.merge_dataframes(sequence_dfs))

        # Part 7: Combine all dataframes and then pivot once
        original_columns = exam_df.columns.tolist()
        for df_new in all_dfs:
            data_columns = [col for col in df_new.columns if col not in EXAM_COLUMNS]
            exam_df = exam_df.drop(columns=[col for col in data_columns if col in exam_df.columns], errors='ignore')
            exam_df = pd.merge(exam_df, df_new, how='left', on=EXAM_COLUMNS)

        # Part 8: Rearrange columns and final modifications
        final_df = exam_df[original_columns]
        final_df = self.rename_and_retype_exam_level_columns(final_df)

        self.raw_variable_datasets_final = final_df
        return final_df

    @staticmethod
    def merge_dataframes(restorative_work_dfs):
        """
        Merge a list of DataFrames, combining overlapping cell values.
        """
        # Part 1: Define a base_df that we will return later
        base_df = None

        # Part 2: Main processing block
        for df in restorative_work_dfs:

            # Part 2a: Combine the strings within the same cell using a || seperator and pivot it
            df_new = df.groupby(EXAM_COLUMNS + ['column_name'])['value'].apply(lambda x: ' || '.join([str(val).strip() for val in x.dropna().unique() if str(val).strip()])).reset_index()
            df_pivoted = df_new.pivot_table(index=EXAM_COLUMNS, columns='column_name', values='value', aggfunc='first').reset_index()

            # Part 2b: If this is the first df in the list, make it the base_df and move on to the next df
            if base_df is None:
                base_df = df_pivoted
                continue
            else:
                base_df = base_df.merge(df_pivoted, on=EXAM_COLUMNS, how='outer', suffixes=('', '_new'))

            # Part 2c: When merging, combine cells into one string with || seperator
            cols_of_analysis = [col for col in df_pivoted.columns if col not in EXAM_COLUMNS]
            for col in cols_of_analysis:
                if col + '_new' in base_df.columns:
                    base_df[col] = base_df.apply(
                        lambda row: ' || '.join(filter(None, [str(row[col]).strip() if pd.notna(row[col]) and str(row[col]).strip() != 'nan' else '',
                            str(row[col + '_new']).strip() if pd.notna(row[col + '_new']) and str(row[col + '_new']).strip() != 'nan' else '' ]))
                        if any([pd.notna(row[col]) and str(row[col]).strip() not in ['', 'nan'], pd.notna(row[col + '_new']) and str(row[col + '_new']).strip() not in ['', 'nan']
                        ]) else None, axis=1)
                    base_df = base_df.drop(columns=[col + '_new'])

        return base_df