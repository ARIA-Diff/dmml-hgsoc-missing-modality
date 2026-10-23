# Differential expression between DMML risk groups (limma) and pre-ranked GSEA of the MSigDB Hallmark collection.
# Genes are ranked by the moderated t statistic. Usage:
#   Rscript r/biology_limma_gsea.R configs/paths.yaml outputs/biology/risk_groups.csv outputs/biology
suppressPackageStartupMessages({
  library(yaml)
  library(limma)
  library(fgsea)
})

args <- commandArgs(trailingOnly = TRUE)
paths <- yaml.load_file(args[1])
groups <- read.csv(args[2], stringsAsFactors = FALSE)   # patient_id, fold, dmml_os_risk, group (high|low)
out_dir <- args[3]
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# Agilent G4502A expression: genes x patients (first column: gene symbol)
expr <- read.delim(file.path(paths$root, paths$raw$expression), check.names = FALSE, stringsAsFactors = FALSE)
rownames(expr) <- expr[[1]]
expr <- as.matrix(expr[, -1])
keep <- intersect(colnames(expr), groups$patient_id)
expr <- expr[, keep]
g <- factor(groups$group[match(keep, groups$patient_id)], levels = c("low", "high"))
cat("Patients with expression:", ncol(expr), " high:", sum(g == "high"), " low:", sum(g == "low"), "\n")

design <- model.matrix(~ g)
fit <- eBayes(lmFit(expr, design))
tab <- topTable(fit, coef = "ghigh", number = Inf, sort.by = "none")
tab$gene <- rownames(tab)
write.csv(tab, file.path(out_dir, "limma_high_vs_low.csv"), row.names = FALSE)

ranks <- setNames(tab$t, tab$gene)
ranks <- ranks[is.finite(ranks)]
hallmark <- gmtPathways(file.path(paths$root, paths$raw$hallmark_gmt))
set.seed(1)
gsea <- fgsea(pathways = hallmark, stats = ranks, minSize = 15, maxSize = 500, nPermSimple = 10000)
gsea <- gsea[order(gsea$padj), ]
gsea$leadingEdge <- vapply(gsea$leadingEdge, paste, character(1), collapse = ";")
write.csv(as.data.frame(gsea), file.path(out_dir, "gsea_hallmark.csv"), row.names = FALSE)
