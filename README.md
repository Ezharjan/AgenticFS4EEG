# Agentic Feature Selection via LLM for Epileptic Seizure Detection

Project page for the paper *Agentic Feature Selection via LLM for Epileptic Seizure
Detection* by Aizierjiang Aiersilan and Xiaodong Qu (The George Washington University).

The page presents an agentic, LLM-guided feature selection framework for binary
epileptic seizure detection on the Epileptic Seizure Recognition dataset. A small
instruction-tuned model (Qwen2.5-1.5B-Instruct) reduces the 178 EEG features to 40 and
is reported as an empirical baseline: its selection overlaps the top-39
mutual-information features on 39 of 40 entries, and a deterministic Top-39 MI filter
matches its downstream metrics.

## Links

- Code: https://github.com/Ezharjan/AgenticFS4EEG/
- Dataset: [Epileptic Seizure Recognition (Kaggle)](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition)
- Poster: `paper_poster.pdf` (shown on the page and downloadable)
- The Paper and arXiv buttons are disabled until a public URL exists. Search
  `config.json` for `REPLACE_ME`, set each `url`, and switch its `enabled` to `true`.

## Editing content

All page content lives in `config.json` and is rendered at runtime by
`static/js/render.js`. To change the title, authors, abstract, tables, figures, or
links, edit `config.json` only; `index.html` and `render.js` stay generic.
`config.schema.json` documents every field. Figures referenced by the page live in
`static/images/`.

## Preview locally

From this folder:

    python3 -m http.server 8000

Then open http://localhost:8000.

## Deploy

Serve the folder as static files on any host; no build step is required. For GitHub
Pages, push the folder to a repository and enable Pages on the branch root.
