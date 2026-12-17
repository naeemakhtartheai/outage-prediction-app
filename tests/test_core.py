"""Run with `pytest -q`."""
import io
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402


@pytest.fixture(scope="module")
def scored():
    with open(core.SAMPLE, "rb") as f:
        return core.score(core.load_data(f.read()))


def test_models_load_and_score(scored):
    assert len(scored) == 2160
    assert scored["Outage risk"].between(0, 1).all()


def test_stressed_site_is_flagged(scored):
    h = core.health(scored, 0.5, "SITE").set_index("Site")
    assert h.loc["SITE_B", "Health"] < 85 <= h.loc["SITE_A", "Health"]
    inc = core.incidents(scored, 0.5, "SITE")
    assert not inc.empty and set(inc["Site"]) == {"SITE_B"}
    assert "drop rate" in inc.loc[0, "Likely cause"]


def test_missing_columns_message():
    buf = io.BytesIO()
    pd.DataFrame({"FRAGMENT_DATE": ["01-Jan-25 01"], "CONGESTION (%)": [1]}).to_excel(buf, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        core.load_data(buf.getvalue())


def test_no_site_column(scored):
    one = scored.drop(columns=["SITE"])
    assert core.site_column(one) is None
    assert len(core.health(one, 0.5)) == 1
    core.incidents(one, 0.5)


def test_app_runs():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(os.path.dirname(core.__file__), "app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    assert any("SITE_B" in m.value for m in at.markdown)
