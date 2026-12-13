from evaluate_v2 import *

resume, jobs, all_jobs, labels = load_data()
print("مهارت‌های رزومه:", sorted(extract_skills(resume)))
zeros = [n for n, v in score_skill_ratio(
    resume, jobs, all_jobs).items() if v == 0]
print("آگهی با امتیاز صفر:", len(zeros), "از", len(jobs))
for n in ["job_11.txt", "job_13.txt", "job_14.txt"]:
    print(n, labels[n], sorted(extract_skills(jobs[n])))
