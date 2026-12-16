"""Validate frontend data paths against the running local API (not browser UI)."""
import json
from pathlib import Path
from time import perf_counter

from .charts import health_chart, priority_chart
from .client import ApiClient
from .fleet import csv_bytes, filter_fleet, parse_fleet, review_queue, unselected_urgent


def main():
    client = ApiClient()
    client.health()
    results = []
    for capacity in (20, 5, 0, 100):
        start = perf_counter()
        s = parse_fleet(client.fleet(capacity), capacity)
        q = review_queue(s)
        checks = (len(s.frame) == 100, len(q) == capacity,
                  s.frame.engine_id.head(5).tolist() == [81,34,76,82,35],
                  abs(s.summary['mean_rul']-83.02622482538223)<.001,
                  len(unselected_urgent(s)) == s.summary['urgent_not_selected'],
                  len(filter_fleet(s, engine_id=81)) == 1,
                  len(csv_bytes(q)) > 0,
                  len(priority_chart(s).data)==1,
                  sum(len(t.x) for t in health_chart(s).data)==100)
        result = {'capacity':capacity,'passed':all(checks),'checks':len(checks),'seconds':perf_counter()-start,
                  'selected':len(q),'urgent_not_selected':len(unselected_urgent(s))}
        results.append(result)
        print(result)
    output = Path('reports/FD001/dashboard/fleet_smoke.json')
    output.parent.mkdir(parents=True,exist_ok=True)
    report = {'passed':sum(r['passed'] for r in results),'total':len(results),'scenarios':results}
    output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(f"{report['passed']}/{report['total']} passed: {output}")
    return 0 if report['passed']==report['total'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
