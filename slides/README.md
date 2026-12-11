# Slides

| File | Presentation |
| --- | --- |
| `final_presentation.pdf` | Final presentation: methodology, results, findings and conclusions (16 slides, about 13 minutes) |
| `final_presentation_notes.pdf` | The same slides with speaker notes, one per page, plus the Q&A prep (a printed backup) |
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

## Presenting with notes

Speaker notes live in `slides/notes.md` (one `## N. Title [m:ss]` section per slide, then `## Q&A prep`),
a snapshot of the online notes doc. Edit them there and rebuild. To present:

```bash
python slides/build_deck.py --serve       # builds, then serves the deck on http://localhost:8520
```

1. Open `http://localhost:8520/index.html?mode=presenter` on your laptop screen.
2. Press **Open audience window**, drag that window to the projector and press **F** for full screen.
3. Arrow keys, Page Up and Page Down, or a clicker move both windows. **T** starts or pauses the timer,
   **R** resets it, **Q** shows the Q&A prep. The timer compares your time with the pace in the notes.

Serve the deck rather than opening the file directly: the two windows keep in step only on a served page.

