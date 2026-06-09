from pathlib import Path
import runpy
from shutil import copyfile


base_dir = Path(__file__).resolve().parents[1]
reports_dir = base_dir / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("customer_intelligence_agents.py")), run_name="__main__")
    source = reports_dir / "customer_intelligence_report.md"
    target = reports_dir / "crewai_gemini_customer_report.md"
    if source.exists():
        copyfile(source, target)