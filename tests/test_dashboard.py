from streamlit.testing.v1 import AppTest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_all_dashboard_pages_render():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    app.run()
    assert not app.exception

    pages = [
        "Executive Overview",
        "Big Data Analytics",
        "Demand Analytics",
        "Stock-Out Risk",
        "Restocking",
        "Model Evaluation",
        "AI Assistant",
        "Dataset & Architecture",
    ]
    for page in pages:
        app.radio[0].set_value(page).run()
        assert not app.exception, f"Exception rendering {page}: {app.exception}"
        if page == "AI Assistant":
            assert any("AI Assistant" in item.value for item in app.markdown)
