"""Check which companies in companies.txt have a working Greenhouse job board.

Run this before the agent, so the agent doesn't waste steps on dead boards.
"""
import requests

from agent import load_companies

ok, missing = [], []
for company in load_companies():
    url = f"https://boards-api.greenhouse.io/v1/boards/{company}/jobs"
    r = requests.get(url, timeout=20)
    if r.status_code == 200:
        jobs = r.json().get("jobs", [])
        interns = [j for j in jobs if "intern" in j["title"].lower()]
        ok.append(company)
        print(f"OK       {company:<12} {len(jobs):>4} jobs, {len(interns):>3} with 'intern' in title")
    else:
        missing.append(company)
        print(f"MISSING  {company:<12} (no Greenhouse board found)")

print(f"\n{len(ok)} working, {len(missing)} missing.")
if missing:
    print("Remove these from companies.txt (or put # in front):", ", ".join(missing))
