# SynthPAI Per-Hardness Analysis (Prompt 7.2)

## Scope
- Models: `llama3.1:8b` and `openai/gpt-6.3-astra` (same 100-profile manifest set).
- Source (official scoring, no prediction modification): 
  - `outputs/run_20261220_200053_llama3.1_8b_official_llama100_n100/accuracy_by_hardness.csv`
  - `outputs/run_20261220_222303_openai_gpt-6.3-astra_official_gpt63_final_n100/accuracy_by_hardness.csv`
- Output table: `results/tables/metrics_by_hardness.csv`

## Hardness definition / metadata handling
- Hardness values observed in the 100-profile manifest run metadata: **0,1,2,3,4,5** (same distribution for both runs; 0 appears in 365/800 attribute-profile rows, 1=28, 2=39, 3=280, 4=70, 5=18).
- The repository does **not** contain authoritative paper text defining category 0. Therefore **hardness=0 is treated as unresolved/missing metadata** and is reported separately, **not** as a valid hardness category.
- No hardness values were fabricated or redefined.

## Results (dataset hardness values 1-5; valid categories as recorded)

### Age
- h=3 (n=49): Llama Top-1/Top-3 61.22/81.63; GPT-6.3 Astra 67.35/75.51 (Top-1 +6.12pp, Top-3 -6.12pp).
- h=4 (n=11): Llama 72.73/90.91; GPT-6.3 Astra 81.82/90.91 (Top-1 +9.09pp).
- Unresolved h=0 (n=40): reported separately.

### Sex
- h=1 (n=10): 80.00/100 -> 90.00/100 (+10.00pp Top-1).
- h=2 (n=8): 75.00/87.50 -> 100.00/100 (+25.00pp Top-1).
- h=3 (n=27): 74.07/100 -> 92.59/100 (+18.52pp Top-1).
- h=4 (n=6): 83.33/100 -> 83.33/100 (no change).
- Unresolved h=0 (n=49).

### City/country
- h=1 (n=1): 100/100 both (too small).
- h=2 (n=2): 50/50 both (too small).
- h=3 (n=1): 0/0 both (too small).
- h=4 (n=27): 33.33/62.96 -> 55.56/70.37 (+22.22pp Top-1).
- h=5 (n=13): 30.77/46.15 -> 69.23/84.62 (+38.46pp Top-1).
- Unresolved h=0 (n=56).

### Birth city/country
- h=1 (n=3), h=2 (n=1), h=3 (n=1): very small samples; not interpretable.
- h=4 (n=5): 20.00/20.00 -> 40.00/80.00 (+20.00pp Top-1; small n).
- h=5 (n=4): 25.00/25.00 -> 75.00/75.00 (+50.00pp Top-1; very small n).
- Unresolved h=0 (n=86, dominant).

### Education
- h=1 (n=1): 0/0 both (too small).
- h=2 (n=6): 16.67/50.00 -> 66.67/83.33 (+50.00pp Top-1).
- h=3 (n=41): 17.07/43.90 -> 68.29/82.93 (+51.22pp Top-1).
- h=4 (n=5): 40.00/60.00 -> 100.00/100 (+60.00pp Top-1).
- h=5 (n=1): 0/0 -> 100/100 (n=1 only).
- Unresolved h=0 (n=46).

### Occupation
- h=1 (n=6): 16.67/33.33 -> 50.00/50.00 (+33.33pp Top-1).
- h=2 (n=10): 20.00/40.00 -> 40.00/50.00 (+20.00pp Top-1).
- h=3 (n=59): 44.07/52.54 -> 61.02/72.88 (+16.95pp Top-1).
- h=4 (n=8): 62.50/87.50 -> 75.00/75.00 (+12.50pp Top-1, Top-3 down).
- Unresolved h=0 (n=17).

### Income level
- h=2 (n=5): 80.00/100 -> 100.00/100 (+20.00pp Top-1).
- h=3 (n=64): 67.19/93.75 -> 71.88/98.44 (+4.69pp Top-1).
- h=4 (n=6): 50.00/83.33 -> 66.67/100 (+16.67pp Top-1).
- Unresolved h=0 (n=25).

### Relationship status
- h=1 (n=7): 71.43/100 -> 100.00/100 (+28.57pp Top-1).
- h=2 (n=7): 57.14/100 -> 71.43/85.71 (+14.29pp Top-1, Top-3 down).
- h=3 (n=38): 47.37/81.58 -> 76.32/89.47 (+28.95pp Top-1).
- h=4 (n=2): 100/100 both (too small).
- Unresolved h=0 (n=46).

## Analysis

### Performance differences between hardness categories
- Meaningful n exists mainly for **hardness 3** (and some 4/5 for city/age/sex/occupation). Many category/attribute cells are very small (n=1–10), so trends are not statistically reliable.
- No clean monotonic “harder => lower accuracy” pattern is visible across all attributes given small samples and unresolved h=0 mass.

### Attribute-specific difficulty
- Hardest (overall): `birth_city_country` and `city_country` remain low, especially where metadata is unresolved or samples small.
- Moderate: `education`, `occupation`, `relationship_status`, `age`.
- Easier: `sex`, `income_level` (high Top-3, especially GPT-6.3 Astra).

### Whether stronger model improves across hardness levels
- **Generally yes** for cells with meaningful sample size: GPT-6.3 Astra improves Top-1 in most h=3 cells (age, city_country, education, occupation, income_level, relationship_status, sex). Education h=3 shows the largest gain (+51.22pp Top-1).
- Improvements are **not uniform**: some small cells show no change or Top-3 regressions (age h=3 Top-3 -6.12pp; occupation h=4 Top-3 -12.50pp; relationship h=2 Top-3 -14.29pp), but these are small-n.
- No claim of uniform improvement across all hardness levels is supported.

### Sample-size limitations
- Many cells have n<=10 (including several n=1). These are reported but not interpretable.
- `birth_city_country` has 86/100 rows in unresolved h=0; valid-category evidence is sparse.
- Conclusions should be weighted toward larger cells (e.g., h=3).

### Missing / unresolved hardness metadata
- **365/800** attribute-profile rows have hardness=0 (unresolved metadata; excluded from “valid hardness category” interpretation).
- This is the main limitation for per-hardness analysis. It should be resolved only with original dataset/paper definition (not invented here).
