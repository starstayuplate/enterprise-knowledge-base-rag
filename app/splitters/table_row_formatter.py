"""Small Review exercise: label a table row without inventing missing columns."""


def label_table_row(header_text: str, row_text: str) -> str:
    """Pair equal-width header/data rows; keep unmatched note rows verbatim.

    This helper only formats one row. The outer chunker will later attach
    source ID, block ID, heading path, and page/line location.
    """
    headers = [cell.strip() for cell in header_text.split("|")]
    values = [cell.strip() for cell in row_text.split("|")]

    # Review learner exercise:
    # 1. If the number of columns differs, return the original row_text.
    # 2. Otherwise, pair each header with its value in original order.
    # 3. Join the pairs with " | ".
    if len(headers) != len(values):
      return row_text
    labeled = []
    for header, value in zip(headers, values):
        labeled.append(f"{header}：{value}")
    return " | ".join(labeled)