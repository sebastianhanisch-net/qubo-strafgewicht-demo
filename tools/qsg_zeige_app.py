"""Zeigt die Texte der App (AppTest) für eine Voreinstellung: Metriken, Meldungen, Tabellenüberschriften. Aufruf: <PY> -X utf8 -B tools/qsg_zeige_app.py [Name der Voreinstellung] < /dev/null"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from streamlit.testing.v1 import AppTest  # noqa: E402

import qsg_constants as C  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else C.PRESET_STANDARD
at = AppTest.from_file(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py"), default_timeout=300)
at.run()
if name != C.PRESET_STANDARD:
    at.sidebar.button(key=f"preset_{name}").click().run()
print("EXCEPTIONS:", [str(e) for e in at.exception])
for m in at.metric:
    print("METRIC", m.label, "|", m.value, "|", m.delta)
for art in ("success", "info", "warning", "error"):
    for e in getattr(at, art):
        print(art.upper(), e.value[:400])
print("DATAFRAMES", len(at.dataframe), "CHARTS", len(at.get("plotly_chart")))
