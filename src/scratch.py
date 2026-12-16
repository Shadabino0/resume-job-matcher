from clean import strip_boilerplate
from matcher import load_jobs

jobs = strip_boilerplate(load_jobs(), verbose=False)
for n in ["job_02.txt", "job_13.txt", "job_14.txt", "job_110.txt", "job_138.txt", "job_01.txt", "job_135.txt", "job_127.txt"]:
    print("=====", n)
    print("\n".join(jobs[n].splitlines()[:5])[:400])
