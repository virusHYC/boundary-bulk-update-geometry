# Paper Build Notes

The paper is designed to build from this directory with only the files committed
in this repository.

Recommended check sequence:

```powershell
python table_btr.py
python neural_btr.py
python figures\gauss.py
python figures\experiment_suite.py
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The figure scripts intentionally use large canvases and larger font sizes so the
diagnostic labels remain readable in the PDF and on GitHub previews.

