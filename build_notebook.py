"""Make a self-contained notebook from source: reproducible, no repo clone required."""
from pathlib import Path
import json

root=Path(__file__).resolve().parent
def md(s): return {"cell_type":"markdown","metadata":{},"source":s.splitlines(keepends=True)}
def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.splitlines(keepends=True)}
data=(root/"synthetic_data.py").read_text()
trainer=(root/"train.py").read_text()
start=trainer.index("from synthetic_data import")
end=trainer.index("\n\nSEED",start)
trainer=(trainer[:start]+trainer[end:]).split("\ndef main()")[0]
cells=[
    md("# Payment Risk Lab\nA fictional payments ML study • Pestingo Learning Lab\n\nThis standalone notebook runs in Google Colab (CPU) without any API key. All events, activity snapshots and labels are invented. No real fraud detection validity is established."),
    code("# Colab dependencies (normally already included)\nimport importlib.util\nimport subprocess, sys\nmissing=[p for p,m in [('numpy','numpy'),('pandas','pandas'),('scikit-learn','sklearn'),('matplotlib','matplotlib')] if importlib.util.find_spec(m) is None]\nif missing: subprocess.check_call([sys.executable,'-m','pip','install',*missing])\n"),
    md("## 1. Build a reproducible synthetic dataset\nNo event identifiers, timestamps or labels enter the feature matrix. Label probabilities are deliberately stochastic. Earlier events are training data; later events form validation and holdout splits."),
    code(data), code("events=generate_events()\nparts=temporal_split(events)\nprint({k:(len(v),round(v[TARGET].mean(),4)) for k,v in parts.items()})\nevents.head()"),
    md("## 2. Train, select and evaluate\nPreprocessing fits on train only. Select using validation average precision, then minimize an illustrative 5:1 false-negative/false-positive cost on validation. Inspect the holdout only after those choices."),
    code(trainer),
    code("summary,evidence=run_experiment()\nprint(json.dumps(summary['selection'],indent=2))\npd.DataFrame(summary['holdout']).T.round(4)"),
    md("## 3. Visualize evaluation\nCompare the prior-only baseline, precision–recall curves, threshold, and confusion matrix. A low review rate can miss many simulated events; do not hide this tradeoff."),
    code("from IPython.display import Image,display\nsave_reports(summary,evidence,Path('reports'))\ndisplay(Image(filename='reports/evaluation_dashboard.png'))\ndisplay(Image(filename='reports/split_prevalence.png'))\nprint(json.dumps(summary['selected_holdout_threshold'],indent=2))"),
    md("## 4. Interpret the result\nTry different seeds as an exploratory experiment. If you repeatedly tune against a test split, that split is no longer an untouched holdout. Report new evaluation conditions clearly. Real-world modeling needs independent data and extensive controls."),
    code("assert not ({'event_id','event_time_utc',TARGET} & set(FEATURES))\nassert parts['train'].event_time_utc.max() < parts['validation'].event_time_utc.min()\nassert parts['validation'].event_time_utc.max() < parts['test'].event_time_utc.min()\nprint('Leakage and split integrity checks passed.')")
]
notebook={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.12"}},"nbformat":4,"nbformat_minor":4}
(root/"notebooks"/"payment_risk_lab.ipynb").write_text(json.dumps(notebook,indent=1)+"\n")
