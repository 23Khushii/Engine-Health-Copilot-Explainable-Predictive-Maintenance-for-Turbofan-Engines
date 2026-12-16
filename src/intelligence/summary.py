def fleet_summary(fleet):
    if fleet.empty or not fleet.engine_id.is_unique: raise ValueError('Expected one row per engine')
    urgent=fleet.Priority_Tier<=2
    selected=fleet.Selected_For_Review if 'Selected_For_Review' in fleet else None
    return {'engines':len(fleet),'mean_rul':float(fleet.Ensemble_RUL.mean()),'mean_health':float(fleet.Health_Index.mean()),'priority_counts':{str(k):int(v) for k,v in fleet.Maintenance_Priority.value_counts().items()},'persistent_alerts':int(fleet.Persistent_Alert.sum()),'immediate_or_urgent':int(urgent.sum()),'review_capacity':None if selected is None else int(selected.sum()),'urgent_not_selected':None if selected is None else int((urgent & ~selected).sum())}
