import re
import numpy as np
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table

skill_names = [
    "Python",
    "Java",
    "JavaScript",
    "TypeScript",
    "C++",
    "C#",
    "PHP",
    "SQL",
    "MySQL",
    "PostgreSQL",
    "MongoDB",
    "HTML",
    "CSS",
    "React",
    "Angular",
    "Node.js",
    "Django",
    "Laravel",
    ".NET",
    "Linux",
    "Git",
    "Docker",
    "Kubernetes",
    "AWS",
    "Azure",
    "Jenkins",
    "Ansible",
    "Terraform",
    "Hadoop",
    "Spark",
]

# 1. تحديد المهارات الـ 30 كـ Features رقمية (0 أو 1)
skill_vars = []
X_cols = []
for s in skill_names:
  if s in in_data.domain:
    col = np.nan_to_num(np.array(in_data.get_column(s), dtype=float), nan=0.0)
    skill_vars.append(ContinuousVariable(s))
    X_cols.append(col)

X = np.column_stack(X_cols)

# 2. حفظ باقي الأعمدة الوصفية كـ Metadata
all_vars = list(in_data.domain.variables) + list(in_data.domain.metas)
meta_vars = [
    v
    for v in all_vars
    if v.name not in skill_names and v.name != "career_category"
]
if meta_vars:
  M = np.column_stack(
      [np.array(in_data.get_column(v), dtype=object) for v in meta_vars]
  )
else:
  M = None

# 3. استخراج المسمى الوظيفي وتصنيفه إلى المسار المهني (Target)
jobtitle_var = in_data.domain["jobtitle"]
if jobtitle_var.is_discrete:
  titles = [
      jobtitle_var.values[int(v)].lower() if not np.isnan(v) else ""
      for v in in_data.get_column(jobtitle_var)
  ]
else:
  titles = [
      str(v).lower() if v is not None else ""
      for v in in_data.get_column(jobtitle_var)
  ]

categories = [
    "Backend & Enterprise",
    "Frontend & Full-Stack",
    "Cloud & DevOps",
    "Data & Big Data",
    "QA & Test Automation",
]


def classify_title(title):
  if re.search(
      r"\b(qa|quality assurance|test|testing|selenium|automation engineer)\b",
      title,
  ):
    return 4
  if re.search(
      r"\b(devops|cloud|aws|azure|linux|sysadmin|system"
      r" admin|network|infrastructure|kubernetes|docker)\b",
      title,
  ):
    return 2
  if re.search(
      r"\b(data|hadoop|spark|big data|etl|bi\b|business"
      r" intelligence|database|dba|pl/sql|sql developer)\b",
      title,
  ):
    return 3
  if re.search(
      r"\b(front[\s-]?end|ui|ux|angular|react|javascript|html|css|web"
      r" designer|web developer|full[\s-]?stack)\b",
      title,
  ):
    return 1
  if re.search(
      r"\b(back[\s-]?end|java|php|\.net|dotnet|c#|python|node\.?js|django|laravel|spring)\b",
      title,
  ):
    return 0
  return np.nan


Y = np.array([classify_title(t) for t in titles], dtype=float)

target_var = DiscreteVariable("career_category", values=categories)
new_domain = Domain(skill_vars, class_vars=[target_var], metas=meta_vars)
out_data = Table.from_numpy(new_domain, X, Y, M)