# Overleaf Import Instructions

## How to import

1. Go to https://overleaf.com and sign in.
2. Click **New Project → Upload Project**.
3. Drag this entire zip file (or select it from your file picker).
4. Overleaf will extract everything and open the project.
5. Make sure the compiler is set to **pdfLaTeX** (Menu icon → Settings → Compiler).
6. Click **Recompile**.

That's it. The paper builds cleanly out of the box.

## What's inside

```
main.tex             IEEE conference template, ready to compile
references.bib       11 BibTeX entries (Kingma & Welling, Koller, Blei, etc.)
figures/             Five placeholder figures (PNG)
  ├── training_curves.png
  ├── scaling.png
  ├── tsne_latents.png
  ├── reconstructions.png
  └── samples.png
```

## What you still need to do

1. **Top of main.tex**: replace `[University Name]` and `[email]` with your actual
   university and email address.
2. **Experiments section** has placeholders like `\langle V \rangle` and `\langle K \rangle`
   where you'll fill in real numbers after running your training experiments.
3. **Table I** has "TBD" entries for wall-clock times — fill those in after
   `bash scripts/run_scaling.sh` finishes.
4. **Figures**: the included PNGs are illustrative placeholders. Replace them with
   the real outputs from `python -m src.evaluate` (run from `code/`, same filenames,
   same folder).

## Compile order on Overleaf

Overleaf handles this automatically, but for reference:

```
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

## If anything fails

- **"File not found" for IEEEtran**: Overleaf has it built-in; should never happen.
- **Bibliography not showing**: hit Recompile again (BibTeX needs two passes).
- **Anything else**: open the log file via Overleaf's "Logs and output files" panel.
