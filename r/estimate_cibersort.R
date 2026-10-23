# Stromal and immune scores (ESTIMATE) and the CD8+ T cell fraction (CIBERSORT) from the TCGA-OV expression matrix.
# Usage: Rscript r/estimate_cibersort.R configs/paths.yaml outputs/biology/estimate_cibersort.csv
suppressPackageStartupMessages({
  library(yaml)
  library(estimate)
})

args <- commandArgs(trailingOnly = TRUE)
paths <- yaml.load_file(args[1])
out_csv <- args[2]
dir.create(dirname(out_csv), showWarnings = FALSE, recursive = TRUE)

expr_file <- file.path(paths$root, paths$raw$expression)
work <- file.path(dirname(out_csv), "estimate_work")
dir.create(work, showWarnings = FALSE, recursive = TRUE)

# ESTIMATE (Yoshihara et al.): stromal and immune scores
filterCommonGenes(input.f = expr_file, output.f = file.path(work, "common_genes.gct"), id = "GeneSymbol")
estimateScore(file.path(work, "common_genes.gct"), file.path(work, "estimate_scores.gct"), platform = "agilent")
sc <- read.delim(file.path(work, "estimate_scores.gct"), skip = 2, check.names = FALSE, stringsAsFactors = FALSE)
rownames(sc) <- sc$NAME
sc <- sc[, !(colnames(sc) %in% c("NAME", "Description"))]
est <- data.frame(patient_id = colnames(sc),
                  stromal_score = as.numeric(sc["StromalScore", ]),
                  immune_score = as.numeric(sc["ImmuneScore", ]))

# CIBERSORT (Newman et al.): LM22 signature, 100 permutations, quantile normalization for microarray data
source(file.path(paths$root, paths$raw$cibersort_script))
mix <- read.delim(expr_file, check.names = FALSE, stringsAsFactors = FALSE)
mix_file <- file.path(work, "mixture.txt")
write.table(mix, mix_file, sep = "\t", quote = FALSE, row.names = FALSE)
cs <- CIBERSORT(file.path(paths$root, paths$raw$cibersort_signature), mix_file, perm = 100, QN = TRUE)
cs <- as.data.frame(cs)
cd8 <- data.frame(patient_id = rownames(cs), cd8_t_cells = cs[["T cells CD8"]])

write.csv(merge(est, cd8, by = "patient_id"), out_csv, row.names = FALSE)
