# Latexmk configuration for ACL paper

# Use pdflatex
$pdf_mode = 1;
$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';

# Output directory (can be overridden by -outdir flag)
$out_dir = 'build';

# Ensure bibtex can find .bib files in parent directory
$bibtex = 'bibtex %O %B';
ensure_path('BIBINPUTS', '.:./:..');
ensure_path('BSTINPUTS', '.:./:..');

# After successful compilation, copy PDF to main directory
$success_cmd = 'cp %D ../%R.pdf 2>/dev/null || cp %D ./%R.pdf';

# Clean up extra files
$clean_ext = 'synctex.gz synctex.gz(busy) run.xml tex.bak bbl bcf fdb_latexmk run tdo %R-blx.bib';
