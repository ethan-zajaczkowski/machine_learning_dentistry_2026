import numpy as np
import xlsxwriter
import pandas as pd

from utils.paths import missing_state_analysis_folder


def save_with_cluster_borders_xlsxwriter(df, file_name, move_columns=None, column_dict=dict):
    """
    Save DataFrame to Excel with cluster borders.

    Parameters:
    - df: DataFrame to save
    - file_name: Name of the Excel file
    - move_columns: List of column names to move after 'condition' (no highlighting)
                   Example: ['implants', 'bridged_pontic']
    """
    # Part 1: Filepath
    filepath = missing_state_analysis_folder / file_name

    # Part 2: Filter the dataframe
    df_to_use = df.copy()
    available_complete_cols = [col for col in column_dict["complete"] if col in df_to_use.columns]
    df_to_use = df_to_use[available_complete_cols]

    # Part 3: Move specified columns after 'condition'
    if move_columns is not None and 'sum_restore' in df_to_use.columns:
        cols_to_move = [col for col in move_columns if col in df_to_use.columns]
        all_cols = df_to_use.columns.tolist()
        remaining_cols = [col for col in all_cols if col not in cols_to_move]
        condition_idx = remaining_cols.index('sum_restore')
        new_col_order = (remaining_cols[:condition_idx + 1] + cols_to_move + remaining_cols[condition_idx + 1:])
        df_to_use = df_to_use[new_col_order]

    # Part 4: Create workbook with optimizations
    workbook = xlsxwriter.Workbook(filepath, {
        'nan_inf_to_errors': True,
        'use_zip64': True,
        'constant_memory': True,
        'default_date_format': 'yyyy-mm-dd'
    })
    worksheet = workbook.add_worksheet()

    df_clean = df_to_use.replace([float('inf'), float('-inf')], '').fillna('')

    # Part 4: Get column indices for vertical borders
    def get_column_indices(column_list):
        return [df_clean.columns.get_loc(col) for col in column_list if col in df_clean.columns]

    tooth_id_cols = get_column_indices(column_dict['tooth_identifier'])
    status_cols = get_column_indices(column_dict['status'])
    variable_cols = get_column_indices(column_dict['variables'])

    # Create sets of column indices that need left/right borders
    left_border_cols = set()
    right_border_cols = set()

    for col_group in [tooth_id_cols, status_cols, variable_cols]:
        if col_group:
            left_border_cols.add(min(col_group))
            right_border_cols.add(max(col_group))

    # Part 5: Define formats with vertical borders and row highlighting only
    def create_format_with_borders(base_format_dict, col_idx, row_highlight_type='none'):
        format_dict = base_format_dict.copy()
        if col_idx in left_border_cols:
            format_dict['left'] = 5  # Much thicker vertical lines
            format_dict['left_color'] = '#000000'
        if col_idx in right_border_cols:
            format_dict['right'] = 5  # Much thicker vertical lines
            format_dict['right_color'] = '#000000'

        # Only row highlighting - no column highlighting
        if row_highlight_type == 'red':
            format_dict['bg_color'] = '#FF9999'  # Red row highlighting
        elif row_highlight_type == 'yellow':
            format_dict['bg_color'] = '#FFFF99'  # Yellow row highlighting

        return workbook.add_format(format_dict)

    # Base format dictionaries
    header_base = {'bold': True, 'bg_color': '#D7E4BC', 'border': 1}
    normal_base = {'border': 1}
    cluster_border_base = {'border': 1, 'bottom': 5, 'bottom_color': '#000000'}

    # Create standard header formats (no special column highlighting)
    header_formats = []
    for i in range(len(df_clean.columns)):
        header_formats.append(create_format_with_borders(header_base, i))

    # Get column indices for highlighting check
    missing_status_col_idx = None
    fillings_d_col_idx = None

    if 'missing_status' in df_clean.columns:
        missing_status_col_idx = df_clean.columns.get_loc('missing_status')

    if 'fillings_D' in df_clean.columns:
        fillings_d_col_idx = df_clean.columns.get_loc('fillings_D')

    # Helper function to determine row highlighting type
    def get_row_highlight_type(row_data):
        if missing_status_col_idx is None:
            return 'none'

        # Check if missing_status = 'missing'
        missing_status_value = str(row_data[missing_status_col_idx]).lower()
        if missing_status_value != "missing":
            return 'none'

        # Check if sum_variables > 0 for red highlighting
        if fillings_d_col_idx is not None:
            try:
                sum_value = float(row_data[fillings_d_col_idx])
                if sum_value > 0:
                    return 'red'  # Red for missing with sum_variables > 0
            except (ValueError, TypeError):
                pass  # If can't convert to float, continue to yellow

        # If missing but sum_variables <= 0 or doesn't exist, highlight yellow
        return 'yellow'

    # Write headers with vertical borders
    for col_idx, (col_name, format_obj) in enumerate(zip(df_clean.columns, header_formats)):
        worksheet.write(0, col_idx, col_name, format_obj)

    # Part 6: Process rows
    cluster_groups = df_clean.groupby('cluster_id', sort=False)
    current_row = 1

    for cluster_id, group in cluster_groups:
        group_values = group.values
        group_size = len(group_values)

        for i in range(group_size - 1):
            row_data = group_values[i]

            # Determine row highlighting type
            highlight_type = get_row_highlight_type(row_data)

            # Create row-specific formats
            row_formats = []
            for col_idx in range(len(df_clean.columns)):
                format_obj = create_format_with_borders(normal_base, col_idx, highlight_type)
                row_formats.append(format_obj)

            # Write each cell with its specific format
            for col_idx, (cell_value, format_obj) in enumerate(zip(row_data, row_formats)):
                worksheet.write(current_row + i, col_idx, cell_value, format_obj)

        # Write last row with cluster border
        last_row_pos = current_row + group_size - 1
        last_row_data = group_values[-1]

        # Determine highlighting type for last row
        highlight_type = get_row_highlight_type(last_row_data)

        # Create last row formats with cluster border
        last_row_formats = []
        for col_idx in range(len(df_clean.columns)):
            format_obj = create_format_with_borders(cluster_border_base, col_idx, highlight_type)
            last_row_formats.append(format_obj)

        # Write each cell with its specific format
        for col_idx, (cell_value, format_obj) in enumerate(zip(last_row_data, last_row_formats)):
            worksheet.write(last_row_pos, col_idx, cell_value, format_obj)

        current_row += group_size

    # Part 7: Set column widths efficiently
    for col_num, column in enumerate(df_clean.columns):
        try:
            if len(df_clean) > 10000:
                sample_data = df_clean.iloc[::max(1, len(df_clean) // 1000), col_num]
                max_length = min(max(sample_data.astype(str).str.len().max(), len(str(column))) + 2, 50)
            else:
                max_length = min(max(df_clean.iloc[:, col_num].astype(str).str.len().max(), len(str(column))) + 2,
                                 50)

            worksheet.set_column(col_num, col_num, max_length)
        except:
            # Fallback width if calculation fails
            worksheet.set_column(col_num, col_num, 15)

    workbook.close()
    print(f"Excel file saved with cluster borders: {filepath}")


def save_with_borders(df, file_name):
    """
    Save DataFrame to Excel with borders between different research_ids (vectorized version)

    Parameters:
    df: DataFrame to save
    file_name: Output Excel file name
    """
    import numpy as np
    import pandas as pd

    # Clean the dataframe - replace NaN/INF with empty strings or appropriate values
    df_clean = df.copy()
    df_clean = df_clean.replace([np.nan, np.inf, -np.inf], '')

    # Create a Pandas Excel writer using XlsxWriter as the engine
    filepath = missing_state_analysis_folder / file_name
    writer = pd.ExcelWriter(filepath, engine='xlsxwriter')

    # Write the cleaned dataframe to Excel
    df_clean.to_excel(writer, sheet_name='Sheet1', index=False)

    # Get the xlsxwriter workbook and worksheet objects
    workbook = writer.book
    worksheet = writer.sheets['Sheet1']

    # Define formats
    normal_format = workbook.add_format({'border': 1})
    border_format = workbook.add_format({
        'border': 1,
        'bottom': 5,
        'border_color': '#000000'
    })

    # Vectorized approach: find rows where research_id changes
    research_ids = df['research_id'].values

    # Create boolean mask for rows that are the last row of each research_id group
    # (these are the rows that need thick bottom borders)
    id_changes = np.concatenate([[False], research_ids[1:] != research_ids[:-1]])
    border_rows = np.where(id_changes)[0] - 1  # Get indices of rows needing borders
    border_rows = border_rows[border_rows >= 0]  # Remove any negative indices

    # Convert to set for O(1) lookup
    border_row_set = set(border_rows)

    # Apply formatting to all cells at once
    num_rows, num_cols = df_clean.shape

    # Write all data with normal formatting first
    for row_idx in range(num_rows):
        excel_row = row_idx + 1  # Excel rows are 1-indexed, +1 for header
        clean_row = df_clean.iloc[row_idx]

        if row_idx in border_row_set:
            # This row needs thick bottom border
            for col_idx in range(num_cols):
                worksheet.write(excel_row, col_idx, clean_row.iloc[col_idx], border_format)
        else:
            # Normal formatting
            for col_idx in range(num_cols):
                worksheet.write(excel_row, col_idx, clean_row.iloc[col_idx], normal_format)

    # Auto-adjust column widths (vectorized)
    col_widths = []
    for column in df_clean.columns:
        content_width = df_clean[column].astype(str).str.len().max()
        header_width = len(str(column))
        max_width = max(content_width, header_width)
        col_widths.append(min(max_width + 2, 50))

    # Set all column widths at once
    for col_idx, width in enumerate(col_widths):
        worksheet.set_column(col_idx, col_idx, width)

    # Close the writer
    writer.close()

    print(f"Excel file saved: {filepath}")
    print(f"Borders added between different research_ids")
    print(f"Processed {num_rows} rows with {len(border_rows)} border transitions")
