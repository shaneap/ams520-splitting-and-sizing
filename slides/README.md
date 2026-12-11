# Slides

| File | Presentation |
| --- | --- |
| `final_presentation.pdf` | Final presentation: methodology, results, findings and conclusions (16 slides, about 13 minutes; speaker notes are in the online version only, not in the PDF) |
| `phase1_presentation.pdf` | Phase I presentation: literature, data and first baselines |

The final presentation is built from the results of a full run. Every chart is
drawn as vector SVG from the CSVs in `results/phase2/` and `results/phase3/`, and
the prose numbers come from `results/phase*/summary*.txt`. To rebuild it after
rerunning `run_all.py`:

```bash
python slides/build_deck.py            # writes slides/deck/index.html and final_presentation.pdf
python slides/build_deck.py --no-pdf   # HTML only (open slides/deck/index.html in a browser)
```

The PDF is printed with headless Google Chrome. Fonts (Hanken Grotesk, Newsreader,
IBM Plex Mono) and KaTeX load from Google Fonts and cdnjs, so the build needs an
internet connection. The deck's styles are in `slides/deck/`.
