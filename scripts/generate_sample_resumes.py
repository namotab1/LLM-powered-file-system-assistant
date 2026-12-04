"""Generate 8 dummy resumes (PDF, DOCX and TXT) into workspace/resumes/.

    python scripts/generate_sample_resumes.py

All people, companies and contact details are fictional. The set is deliberately mixed so
that a query like "find resumes mentioning Python experience" has an interesting answer:
four people with strong Python, two with a light or learning-stage mention, one with none.
"""
from pathlib import Path

from docx import Document
from fpdf import FPDF

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "workspace" / "resumes"

RESUMES = [
    {
        "file": "resume_john_doe.pdf",
        "name": "John Doe",
        "title": "Senior Backend Engineer",
        "contact": "john.doe@example.com | +1-555-0101 | Austin, TX",
        "summary": "Backend engineer with 6 years of professional Python experience building REST APIs "
        "and data pipelines. Strong focus on reliability, testing and clean architecture.",
        "skills": [
            "Languages: Python, SQL, Bash",
            "Frameworks: Django, FastAPI, Celery",
            "Data: PostgreSQL, Redis, Kafka",
            "Cloud and tools: AWS, Docker, GitHub Actions",
        ],
        "experience": [
            ("Senior Backend Engineer", "TechNova Inc.", "2021 - Present", [
                "Designed FastAPI microservices handling 2M requests per day.",
                "Led migration of a Django monolith to services, cutting deploy time by 60 percent.",
                "Mentored 4 junior engineers on Python best practices and code review.",
            ]),
            ("Backend Developer", "DataBridge Ltd.", "2018 - 2021", [
                "Built ETL pipelines in Python and Celery processing 50 GB of data nightly.",
                "Wrote the Python SDK used by 30 partner companies.",
            ]),
        ],
        "education": ["B.Tech in Computer Science, University of Texas, 2018"],
    },
    {
        "file": "resume_priya_sharma.pdf",
        "name": "Priya Sharma",
        "title": "Data Scientist",
        "contact": "priya.sharma@example.com | +91-98100-00102 | Bengaluru, India",
        "summary": "Data scientist with 5 years of experience turning messy data into production machine "
        "learning models. Python is my primary tool for analysis and modelling.",
        "skills": [
            "Languages: Python, SQL, R",
            "Libraries: pandas, NumPy, scikit-learn, PyTorch",
            "Tools: Jupyter, Airflow, MLflow, Tableau",
            "Cloud: GCP BigQuery, Vertex AI",
        ],
        "experience": [
            ("Data Scientist", "InsightWorks", "2022 - Present", [
                "Built a churn prediction model in Python (scikit-learn) that improved retention by 12 percent.",
                "Deployed 3 models to production with MLflow and Airflow.",
            ]),
            ("Junior Data Analyst", "RetailMind", "2020 - 2022", [
                "Automated weekly reporting with Python and pandas, saving 15 hours per week.",
                "Created Tableau dashboards for the merchandising team.",
            ]),
        ],
        "education": ["M.Sc. in Statistics, Indian Institute of Science, 2020"],
    },
    {
        "file": "resume_carlos_garcia.pdf",
        "name": "Carlos Garcia",
        "title": "Full Stack Developer",
        "contact": "carlos.garcia@example.com | +34-600-000-103 | Madrid, Spain",
        "summary": "Full stack developer with 4 years of experience shipping web products with Python and "
        "Django on the backend and React on the frontend.",
        "skills": [
            "Backend: Python, Django, Django REST Framework",
            "Frontend: JavaScript, React, HTML, CSS",
            "Data and tools: PostgreSQL, Docker, Git",
        ],
        "experience": [
            ("Full Stack Developer", "Mercado Digital", "2022 - Present", [
                "Built a Django REST API and React dashboard used by 8,000 merchants.",
                "Introduced pytest and cut production bugs by 35 percent.",
            ]),
            ("Web Developer", "Studio Norte", "2020 - 2022", [
                "Delivered 12 client websites using Python (Flask) and vanilla JavaScript.",
            ]),
        ],
        "education": ["B.Sc. in Software Engineering, Universidad Politecnica de Madrid, 2020"],
    },
    {
        "file": "resume_amit_patel.docx",
        "name": "Amit Patel",
        "title": "Java Developer",
        "contact": "amit.patel@example.com | +91-98200-00104 | Mumbai, India",
        "summary": "Java developer with 7 years of experience building high-throughput enterprise services "
        "in the banking domain.",
        "skills": [
            "Languages: Java, Kotlin, SQL",
            "Frameworks: Spring Boot, Hibernate",
            "Messaging and data: Kafka, MySQL, Oracle",
            "Currently learning Python through an online course (beginner level)",
        ],
        "experience": [
            ("Senior Java Developer", "FinServe Bank", "2019 - Present", [
                "Built payment microservices in Spring Boot processing 500K transactions per day.",
                "Reduced Kafka consumer lag by 70 percent through partition tuning.",
            ]),
            ("Java Developer", "Mumbai Systems", "2016 - 2019", [
                "Maintained core banking modules and wrote JUnit test suites.",
            ]),
        ],
        "education": ["B.E. in Information Technology, University of Mumbai, 2016"],
    },
    {
        "file": "resume_sara_khan.docx",
        "name": "Sara Khan",
        "title": "Frontend Engineer",
        "contact": "sara.khan@example.com | +44-7700-900105 | London, UK",
        "summary": "Frontend engineer with 5 years of experience building accessible, fast user interfaces.",
        "skills_table": [
            ("Languages", "JavaScript, TypeScript, HTML, CSS"),
            ("Frameworks", "React, Next.js, Redux"),
            ("Testing", "Jest, Cypress, Storybook"),
            ("Other", "Basic Python scripting for build automation"),
        ],
        "experience": [
            ("Frontend Engineer", "PixelCraft", "2021 - Present", [
                "Led the rebuild of the customer portal in React and TypeScript.",
                "Improved Lighthouse performance score from 58 to 94.",
            ]),
            ("UI Developer", "BrightApps", "2019 - 2021", [
                "Created a reusable component library adopted by 6 product teams.",
            ]),
        ],
        "education": ["B.A. in Interaction Design, University of the Arts London, 2019"],
    },
    {
        "file": "resume_rahul_verma.txt",
        "name": "Rahul Verma",
        "title": "DevOps Engineer",
        "contact": "rahul.verma@example.com | +91-98300-00106 | Pune, India",
        "summary": "DevOps engineer with 6 years of experience in cloud infrastructure and automation. "
        "I write Python tools to automate deployments, monitoring and incident response.",
        "skills": [
            "Cloud: AWS, Azure",
            "Infrastructure: Terraform, Kubernetes, Docker, Ansible",
            "Automation: Python, Bash, GitHub Actions, Jenkins",
            "Monitoring: Prometheus, Grafana",
        ],
        "experience": [
            ("DevOps Engineer", "CloudNine Systems", "2020 - Present", [
                "Wrote Python automation scripts that removed 20 hours of manual release work per month.",
                "Managed a 40-node Kubernetes platform with 99.95 percent uptime.",
            ]),
            ("Systems Administrator", "InfraWorks", "2018 - 2020", [
                "Automated server provisioning with Ansible and Bash.",
            ]),
        ],
        "education": ["B.Tech in Electronics, Pune Institute of Technology, 2018"],
    },
    {
        "file": "resume_emily_chen.txt",
        "name": "Emily Chen",
        "title": "Senior Product Manager",
        "contact": "emily.chen@example.com | +1-555-0107 | Seattle, WA",
        "summary": "Product manager with 8 years of experience launching B2B SaaS products, from discovery "
        "to scale. Comfortable with data: I write my own SQL and run A/B tests.",
        "skills": [
            "Product: roadmapping, discovery, A/B testing, pricing",
            "Analytics: SQL, Amplitude, Looker",
            "Tools: Jira, Figma, Confluence",
        ],
        "experience": [
            ("Senior Product Manager", "CloudDesk", "2020 - Present", [
                "Owned the self-serve onboarding flow and raised activation from 31 to 47 percent.",
                "Launched a usage-based pricing plan generating 2.1M dollars in new annual revenue.",
            ]),
            ("Product Manager", "Workly", "2016 - 2020", [
                "Shipped the mobile app from zero to 120,000 monthly active users.",
            ]),
        ],
        "education": ["MBA, University of Washington, 2016"],
    },
    {
        "file": "resume_neha_gupta.txt",
        "name": "Neha Gupta",
        "title": "QA Automation Engineer",
        "contact": "neha.gupta@example.com | +91-98400-00108 | Hyderabad, India",
        "summary": "QA automation engineer with 4 years of experience building reliable test suites for web "
        "and API products using Python.",
        "skills": [
            "Test automation: Selenium, Playwright, pytest (Python)",
            "API testing: Postman, REST Assured",
            "CI: Jenkins, GitHub Actions",
            "Practices: BDD, regression planning, exploratory testing",
        ],
        "experience": [
            ("QA Automation Engineer", "ShopSphere", "2022 - Present", [
                "Built a pytest and Selenium framework in Python covering 400 end-to-end scenarios.",
                "Cut regression runtime from 6 hours to 45 minutes with parallel execution.",
            ]),
            ("Manual QA Engineer", "TestBridge", "2020 - 2022", [
                "Executed functional test plans and reported 300+ defects.",
            ]),
        ],
        "education": ["B.Tech in Computer Science, JNTU Hyderabad, 2020"],
    },
]


# ---------------------------------------------------------------------------- renderers
def skill_lines(resume: dict) -> list[str]:
    if "skills" in resume:
        return resume["skills"]
    return [f"{label}: {value}" for label, value in resume["skills_table"]]


def write_txt(resume: dict, path: Path) -> None:
    lines = [resume["name"].upper(), resume["title"], resume["contact"], "", "SUMMARY", resume["summary"], ""]
    lines += ["SKILLS"] + [f"- {s}" for s in skill_lines(resume)] + ["", "EXPERIENCE"]
    for role, company, dates, bullets in resume["experience"]:
        lines += [f"{role}, {company} ({dates})"] + [f"- {b}" for b in bullets] + [""]
    lines += ["EDUCATION"] + [f"- {e}" for e in resume["education"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_pdf(resume: dict, path: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def heading(text: str) -> None:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10.5)

    def paragraph(text: str) -> None:
        pdf.multi_cell(0, 5.5, text, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, resume["name"], new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 6, resume["title"], new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, resume["contact"], new_x="LMARGIN", new_y="NEXT")

    heading("SUMMARY")
    paragraph(resume["summary"])
    heading("SKILLS")
    for skill in skill_lines(resume):
        paragraph(f"- {skill}")
    heading("EXPERIENCE")
    for role, company, dates, bullets in resume["experience"]:
        pdf.set_font("Helvetica", "B", 10.5)
        paragraph(f"{role}, {company} ({dates})")
        pdf.set_font("Helvetica", "", 10.5)
        for bullet in bullets:
            paragraph(f"- {bullet}")
        pdf.ln(1)
    heading("EDUCATION")
    for item in resume["education"]:
        paragraph(f"- {item}")
    pdf.output(str(path))


def write_docx(resume: dict, path: Path) -> None:
    doc = Document()
    doc.add_heading(resume["name"], level=0)
    doc.add_paragraph(resume["title"])
    doc.add_paragraph(resume["contact"])

    doc.add_heading("Summary", level=1)
    doc.add_paragraph(resume["summary"])

    doc.add_heading("Skills", level=1)
    if "skills_table" in resume:  # exercised on purpose: text inside a table
        table = doc.add_table(rows=0, cols=2)
        table.style = "Table Grid"
        for label, value in resume["skills_table"]:
            cells = table.add_row().cells
            cells[0].text, cells[1].text = label, value
    else:
        for skill in resume["skills"]:
            doc.add_paragraph(skill, style="List Bullet")

    doc.add_heading("Experience", level=1)
    for role, company, dates, bullets in resume["experience"]:
        doc.add_paragraph(f"{role}, {company} ({dates})").runs[0].bold = True
        for bullet in bullets:
            doc.add_paragraph(bullet, style="List Bullet")

    doc.add_heading("Education", level=1)
    for item in resume["education"]:
        doc.add_paragraph(item, style="List Bullet")
    doc.save(str(path))


WRITERS = {".txt": write_txt, ".pdf": write_pdf, ".docx": write_docx}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for resume in RESUMES:
        path = OUTPUT_DIR / resume["file"]
        WRITERS[path.suffix](resume, path)
        print(f"created {path.relative_to(OUTPUT_DIR.parent.parent)}")
    print(f"\n{len(RESUMES)} resumes written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
