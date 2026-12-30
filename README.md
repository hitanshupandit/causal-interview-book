# Causal Inference and ML for Economist Interviews

Read it online: https://hitanshupandit.github.io/causal-interview-book/

A ten-day Quarto book for PhD economists preparing for causal-inference and ML interviews, mainly at Amazon. One chapter per day; every chapter has theory, applied Amazon-style examples, "how to say it" lines, practice questions with model answers, a verified coding drill, a quiz, and references.

## Layout

```
_quarto.yml        book configuration (chapters, theme, footer)
index.qmd          About this book: plan, how to run drills, accuracy note, licences
day01.qmd ...      one chapter per day
day10.qmd
styles/eco.scss    theme layer matching the ECO250 book (serif body, dark-red accent)
code/              one standalone script per drill (day04 has two)
requirements.txt   package versions the drills were verified with
LICENSE.md         CC BY-NC-SA 4.0 notice and third-party licences
```

## Build locally

Quarto 1.4 or later is needed. RStudio ships one; on a Mac it is at
`/Applications/RStudio.app/Contents/Resources/app/quarto/bin/quarto`.

```bash
quarto render          # builds the site into _book/
quarto preview         # live preview in a browser
```

The code blocks in the chapters are displayed, not executed, so rendering needs no Python.

## Run the drills

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
for f in code/*.py; do echo "== $f"; .venv/bin/python "$f"; done
```

Each script prints the numbers shown in its chapter's results table.

## Publish on GitHub Pages

1. Create an empty public repository on GitHub (for example `causal-interview-book`).
2. From this folder:

   ```bash
   git init
   git add .
   git commit -m "Initial version of the ten-day book"
   git branch -M main
   git remote add origin https://github.com/<your-user>/<repo>.git
   git push -u origin main
   ```

3. Publish the rendered site to a `gh-pages` branch:

   ```bash
   quarto publish gh-pages
   ```

   Quarto renders the book, pushes `_book/` to `gh-pages`, and prints the URL (`https://<your-user>.github.io/<repo>/`). In the repository's Settings → Pages, check that the source is the `gh-pages` branch.

4. Optional: add `repo-url: https://github.com/<your-user>/<repo>` and `repo-actions: [source, issue]` under `book:` in `_quarto.yml` to get "View source" and "Report an issue" links, then publish again.

## Before making it public

- Day 4 explains an NBER working paper that is all rights reserved; its reproduced tables have been reduced to headline numbers with citations. Keep it that way, and do not add the PDF to the repository.
- Do not commit the `Day*.pdf`, `PG/`, `UG/`, or other source PDFs from the parent folder.
- Some reference details (page numbers, a few years and author lists) came from reference lists; the accuracy note in `index.qmd` says so. Check them against the papers if you have time.

## Licence

© 2026 Hitanshu Pandit. CC BY-NC-SA 4.0; see `LICENSE.md`.
