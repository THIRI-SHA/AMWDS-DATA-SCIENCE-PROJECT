import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

WHO_RULES = {
    "Syringe": "Dispose in puncture-proof sharps container",
    "Mask": "Dispose in yellow biomedical waste bag",
    "Glove": "Dispose in yellow biomedical waste bag",
    "Cotton_Bandage": "Dispose in yellow biomedical waste bag",
    "IV_Bottle": "Cut and dispose in red category waste",
    "Pill_Strip": "Dispose in blue category waste"
}

def generate_report(run_dir):
    run_dir = Path(run_dir)
    csv_path = run_dir / "logs" / "detections.csv"
    report_dir = run_dir / "reports"
    report_dir.mkdir(exist_ok=True)

    if not csv_path.exists():
        return None, None

    df = pd.read_csv(csv_path)

    if df.empty:
        return None, None

    # -------- BAR CHART --------
    counts = df["Class"].value_counts()
    chart_path = report_dir / "summary.png"

    plt.figure(figsize=(8, 4))
    counts.plot(kind="bar")
    plt.title("AMWDS Summary")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close()

    # -------- PDF REPORT --------
    pdf_path = report_dir / "report.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=A4)

    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, 800, "AMWDS Report")

    c.setFont("Helvetica", 12)
    y = 760
    for cls, cnt in counts.items():
        c.drawString(60, y, f"{cls}: {cnt}")
        y -= 18

    y -= 20
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "WHO Disposal Guidelines:")
    y -= 18

    c.setFont("Helvetica", 11)
    for cls, rule in WHO_RULES.items():
        c.drawString(60, y, f"{cls}: {rule}")
        y -= 14

    c.drawImage(str(chart_path), 50, 250, width=400, height=200)
    c.save()

    return chart_path, pdf_path
