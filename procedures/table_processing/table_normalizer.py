import logging
from procedures.app_utils.helper import clean_currency_value

logger = logging.getLogger(__name__)

def normalize_table_data(input_payload: dict) -> dict:
    """
    Module 4: Commercial Table Normalization
    
    Applies ONLY if page label = commercial.
    
    Input Contract:
    {
      "table_id": "<uuid>",
      "rows": [ { "column": "raw_value" } ]
    }
    
    Output Contract:
    {
      "table_id": "<uuid>",
      "normalized_rows": [
        {
          "column": "normalized_value",
          "original_value": "<string>"
        }
      ]
    }
    """
    table_id = input_payload.get("table_id")
    rows = input_payload.get("rows", [])
    
    if not table_id:
        return {
            "table_id": "unknown",
            "error_code": "INVALID_INPUT",
            "message": "Missing table_id"
        }
    
    normalized_rows = []
    last_seen_vals = {}
    
    for row in rows:
        norm_row = {}
        for col_key, raw_val in row.items():
            # Merged Cell Fallback: if value is empty/None, inherit from the row above
            raw_str = str(raw_val).strip() if raw_val is not None else ""
            if not raw_str and col_key in last_seen_vals:
                raw_str = last_seen_vals[col_key]
            else:
                last_seen_vals[col_key] = raw_str
                
            norm_val = clean_currency_value(raw_str)
            norm_row[col_key] = {
                "normalized_value": norm_val,
                "original_value": raw_str
            }
        
        normalized_rows.append(norm_row)
        
    return {
        "table_id": table_id,
        "normalized_rows": normalized_rows
    }
