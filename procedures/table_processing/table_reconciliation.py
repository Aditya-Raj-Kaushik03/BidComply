import logging

logger = logging.getLogger(__name__)

def reconcile_table_data(input_payload: dict) -> dict:
    """
    Module 5: Line-Item vs Total Reconciliation
    
    Input Contract:
    {
      "table_id": "<uuid>",
      "normalized_rows": [...]
    }
    
    Output Contract:
    {
      "table_id": "<uuid>",
      "computed_sum": <float>,
      "declared_total": <float | null>,
      "status": "match" | "mismatch" | "undetermined"
    }
    """
    table_id = input_payload.get("table_id")
    normalized_rows = input_payload.get("normalized_rows", [])
    
    if not table_id:
        return {
            "table_id": "unknown",
            "error_code": "INVALID_INPUT",
            "message": "Missing table_id"
        }
        
    if not normalized_rows:
        return {
            "table_id": table_id,
            "error_code": "EMPTY_TABLE",
            "message": "No rows provided for reconciliation"
        }

    computed_sum = 0.0
    declared_total = None
    
    # Very naïve heuristic for Sprint-1:
    # 1. Look for rows that contain the word "Total" in the original column value.
    # 2. Add other rows to computed_sum.
    # 3. If there is no explicit total row, pick the largest value as total and sum the rest? No, just match lines.
    
    # We will search the last few rows for a "total" indicator
    for row in normalized_rows:
        is_total_row = False
        row_amount = 0.0
        
        # Check all cells in the row to see if any cell contains "total"
        for col_key, cell_data in row.items():
            original_val = str(cell_data.get("original_value", "")).lower()
            norm_val = cell_data.get("normalized_value")
            
            if "total" in original_val or "sum" in original_val:
                is_total_row = True
                
            # Assume the number in the row is the amount
            if norm_val is not None:
                # If there are multiple numbers in a row, assume the largest or last is the amount
                # For naive implementation, we just take the first number we see that's not zero
                if row_amount == 0.0:
                    row_amount = norm_val
                    
        if is_total_row:
            declared_total = row_amount
        else:
            computed_sum += row_amount

    # Reconciliation logic
    status = "undetermined"
    if declared_total is not None:
        tolerance = 0.01 # allow minor float inaccuracies
        if abs(computed_sum - declared_total) <= tolerance:
            status = "match"
        else:
            status = "mismatch"

    return {
        "table_id": table_id,
        "computed_sum": round(computed_sum, 2),
        "declared_total": round(declared_total, 2) if declared_total is not None else None,
        "status": status,
        "mismatchFlag": status != "match"
    }
