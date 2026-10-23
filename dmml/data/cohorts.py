"""Cohort manifests: inclusion criteria and endpoints of TCGA-OV, MSK, and PTRC-HGSOC.

Each manifest has one row per patient with the columns
  patient_id, cohort, site, os_months, os_event, os_valid, plat, plat_valid,
  slide_ids ('|' separated), ct_available, age, stage, grade, residual, ca125, ecog, slide_type
"""
import numpy as np
import pandas as pd

from .clinical import norm_ecog, norm_grade, norm_residual, norm_stage

MANIFEST_COLS = ["patient_id", "cohort", "site", "os_months", "os_event", "os_valid", "plat", "plat_valid",
                 "slide_ids", "ct_available", "age", "stage", "grade", "residual", "ca125", "ecog", "slide_type"]


def _empty(df, cols):
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df


def _slides_per_patient(slides):
    g = slides.groupby("patient_id")
    out = pd.DataFrame({
        "slide_ids": g["slide_id"].apply(lambda s: "|".join(map(str, s))),
        "slide_type": g["slide_type"].apply(lambda s: "both" if s.nunique() > 1 else str(s.iloc[0])),
    })
    return out


def build_tcga(cfg, read=pd.read_csv):
    c = cfg.columns.tcga
    clin = read(cfg.raw.tcga_clinical)
    slides = read(cfg.raw.tcga_slides)
    ct = read(cfg.raw.tcga_ct)
    df = pd.DataFrame({
        "patient_id": clin[c["patient_id"]],
        "age": pd.to_numeric(clin[c["age"]], errors="coerce"),
        "stage": clin[c["stage"]].map(norm_stage),
        "grade": clin[c["grade"]].map(norm_grade),
    })
    dead = clin[c["vital_status"]].astype(str).str.lower().eq("dead")
    dd = pd.to_numeric(clin[c["days_to_death"]], errors="coerce")
    dl = pd.to_numeric(clin[c["days_to_last_followup"]], errors="coerce")
    days = np.where(dead, dd, dl)
    df["os_months"] = days / cfg.cohorts.days_per_month
    df["os_event"] = dead.astype(int).to_numpy()
    df["os_valid"] = np.isfinite(df["os_months"]) & (df["os_months"] > 0)
    df["site"] = df["patient_id"].str.split("-").str[1]               # tissue source site from the barcode
    # platinum status from the TCGA annotation
    lab = clin[c["platinum_status"]].fillna("").astype(str).str.lower().str.strip()
    df["plat"] = lab.map({"resistant": 1, "sensitive": 0})
    df["plat_valid"] = df["plat"].notna()
    # inclusion: digitized slide and high-grade serous histology (grade 2-4 or GX)
    df = df.merge(_slides_per_patient(slides.astype({"patient_id": str})), left_on="patient_id",
                  right_index=True, how="inner")
    df = df[df["grade"].isin(cfg.cohorts.tcga.grades_keep)]
    df["ct_available"] = df["patient_id"].isin(set(ct["patient_id"]))
    df["cohort"] = "TCGA-OV"
    df = _empty(df, ["residual", "ca125", "ecog"])                   # not recorded in TCGA-OV
    df = df[df["os_valid"] | df["plat_valid"]].reset_index(drop=True)
    return df[MANIFEST_COLS]


def build_msk(cfg, tcga_ids, read=pd.read_csv):
    c = cfg.columns.msk
    clin = read(cfg.raw.msk_clinical)
    slides = read(cfg.raw.msk_slides)
    ct = read(cfg.raw.msk_ct)
    df = pd.DataFrame({
        "patient_id": clin[c["patient_id"]].astype(str),
        "os_months": pd.to_numeric(clin[c["os_months"]], errors="coerce"),
        "os_event": pd.to_numeric(clin[c["os_event"]], errors="coerce"),
        "age": pd.to_numeric(clin[c["age"]], errors="coerce"),
        "stage": clin[c["stage"]].map(norm_stage),
        "grade": clin[c["grade"]].map(norm_grade) if c["grade"] in clin else np.nan,
        "residual": clin[c["residual"]].map(norm_residual),
        "ca125": pd.to_numeric(clin[c["ca125"]], errors="coerce"),
        "ecog": clin[c["ecog"]].map(norm_ecog),
    })
    if cfg.cohorts.msk.remove_tcga_derived:                          # barcode matching against TCGA-OV
        tcga = set(tcga_ids)
        df = df[~df["patient_id"].isin(tcga) & ~df["patient_id"].str.startswith("TCGA-")]
    df["os_valid"] = df["os_months"].gt(0) & df["os_event"].isin([0, 1])
    df = df[df["os_valid"]].copy()
    df["os_event"] = df["os_event"].astype(int)
    sl = _slides_per_patient(slides.assign(slide_type=slides.get("slide_type", "dx")))
    df = df.merge(sl, left_on="patient_id", right_index=True, how="left")
    df["ct_available"] = df["patient_id"].isin(set(ct["patient_id"].astype(str)))
    df["site"] = "MSK"
    df["plat"], df["plat_valid"], df["cohort"] = np.nan, False, "MSK"
    return df.reset_index(drop=True)[MANIFEST_COLS]


def build_ptrc(cfg, read=pd.read_csv):
    c = cfg.columns.ptrc
    clin = read(cfg.raw.ptrc_clinical)
    slides = read(cfg.raw.ptrc_slides)
    df = pd.DataFrame({
        "patient_id": clin[c["patient_id"]].astype(str),
        "site": clin[c["center"]].astype(str),
        "plat": clin[c["response"]].astype(str).str.lower().map({"refractory": 1, "sensitive": 0}),
        "age": pd.to_numeric(clin[c["age"]], errors="coerce"),
        "stage": clin[c["stage"]].map(norm_stage),
        "grade": clin[c["grade"]].map(norm_grade),
    })
    neo = pd.to_numeric(clin[c["neoadjuvant"]], errors="coerce").fillna(0).astype(int) == 1
    if cfg.cohorts.ptrc.exclude_neoadjuvant:
        df = df[~neo.reindex(df.index)]
    df = df[~df["grade"].isin(cfg.cohorts.ptrc.exclude_grades)]
    df = df[df["plat"].notna()].copy()
    df["plat_valid"] = True
    # slides of the same patient are pooled into one bag
    sl = _slides_per_patient(slides.assign(slide_type=slides.get("slide_type", "dx")))
    df = df.merge(sl, left_on="patient_id", right_index=True, how="inner")
    df["os_months"], df["os_event"], df["os_valid"] = np.nan, np.nan, False
    df["ct_available"] = False                                       # PTRC has no CT and no survival data
    df["cohort"] = "PTRC-HGSOC"
    df = _empty(df, ["residual", "ca125", "ecog"])                   # only age, stage, grade are available
    return df.reset_index(drop=True)[MANIFEST_COLS]
