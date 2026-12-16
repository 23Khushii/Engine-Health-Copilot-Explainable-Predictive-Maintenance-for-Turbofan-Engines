import json

def records(frame):
    # Reject missing/nonfinite values rather than silently emit JSON null.
    if frame.isna().any().any(): raise ValueError('Missing report values')
    result = frame.to_dict(orient='records')
    json.dumps(result, allow_nan=False)
    return result
