import json
import math

def score(text, expected):
    try:
        obj=json.loads(text)
        if not isinstance(obj,dict) or set(obj)!={'answer'}: return False,False
        value=obj['answer']
        if isinstance(value,(dict,list)) or value is None or isinstance(value,bool): return False,False
        if isinstance(value,float) and not math.isfinite(value): return False,False
        if isinstance(expected,(int,float)):
            correct=isinstance(value,(int,float)) and abs(value-expected)<=.011
        else:
            correct=isinstance(value,str) and value.strip().casefold()==expected.casefold()
        return True,correct
    except (ValueError,TypeError): return False,False
